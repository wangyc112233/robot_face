"""
人脸识别系统 —— Web 后端服务
================================
复用项目既有的三大模块：
  - face_detection.FaceDetection        Haar 级联人脸检测
  - face_recognition.FaceRecognition    facenet 特征提取 + 余弦相似度识别
  - db_utils.face_db                    SQLite 特征库

前端通过浏览器 getUserMedia 打开/关闭摄像头，抓帧后以 base64 传给本服务，
由本服务完成检测 / 识别 / 录入 / 删除，并把结果回传前端渲染。
若浏览器侧拿不到摄像头权限（内嵌预览、WebView 等），可切换到
「服务器摄像头」模式，由本进程直接采集并推帧。

启动：  .venv/Scripts/python.exe web_app.py
访问：  http://127.0.0.1:5000
"""

import os
import re
import time
import base64
import atexit
import threading
import traceback

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, Response

from face_detection import FaceDetection
from face_recognition import FaceRecognition
from db_utils import face_db, FEATURE_VERSION
from vision_utils import draw_faces

# ==================== 路径与全局 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, 'web')
PHOTO_DIR = os.path.join(BASE_DIR, 'captured_photos')   # 拍照存储目录
RESULT_DIR = os.path.join(BASE_DIR, 'result_output')    # 识别标注图目录

os.makedirs(PHOTO_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app = Flask(__name__, static_folder=WEB_DIR, static_url_path='')
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 单请求上限 32MB


@app.after_request
def add_cors_headers(resp):
    """允许页面被本地其它端口（如预览容器）打开后仍能调用接口。

    注意：服务只监听 127.0.0.1，且无鉴权。若浏览器同时开着不受信任的网页，
    该网页理论上也能调用本服务的写接口（见 README「已知限制」）。
    """
    resp.headers['Access-Control-Allow-Origin'] = '*'
    resp.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    resp.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    resp.headers['Access-Control-Max-Age'] = '600'
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    return resp


detector = FaceDetection(model_name='haarcascade_frontalface_alt2.xml')

# face_db / FaceRecognition 内部使用的是模块级单例（torch 模型 + sqlite 连接），
# 二者都不是线程安全的，因此用一个全局锁把「推理 + 读写库」串行化。
_infer_lock = threading.Lock()

# 余弦相似度阈值，与 face_recognition.recognize_face 默认值保持一致
MATCH_THRESHOLD = 0.6

# 拍照文件名里的自定义标签：只保留字母数字与中文，其余（/ \ : * ? " < > |）一律剔除，
# 否则 cv2.imwrite 会因非法路径静默失败，接口却仍报成功。
_LABEL_SAFE = re.compile(r'[^0-9A-Za-z\u4e00-\u9fff_\-]+')


# ==================== 工具函数 ====================
def decode_data_url(data_url):
    """把前端传来的 data:image/...;base64,xxx 解码成 OpenCV BGR 图像。"""
    if not data_url:
        raise ValueError("图像数据为空")
    if ',' in data_url:
        data_url = data_url.split(',', 1)[1]
    try:
        raw = base64.b64decode(data_url)
    except Exception as exc:
        raise ValueError(f"图像 base64 解码失败：{exc}")
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码图像，请确认是有效的 JPG/PNG")
    return image


def image_size(image):
    """返回图像 {w, h}。前端会按「识别图片大小」缩放后再上传，
    人脸框坐标基于这张图，故随响应回传尺寸供前端换算叠层位置。"""
    h, w = image.shape[:2]
    return {"w": int(w), "h": int(h)}


def save_jpeg(path, image):
    """写 JPEG 到磁盘，返回 (是否成功, 错误信息)。

    统一走 imencode + 文件写入，避免 cv2.imwrite 在路径非法时静默返回 False
    却被调用方忽略——之前的 bug 就是接口报成功、磁盘上却没有文件。
    """
    try:
        ok, buf = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            return False, "图像编码失败"
        with open(path, 'wb') as fp:
            fp.write(buf.tobytes())
        return True, None
    except Exception as exc:
        return False, str(exc)


def sanitize_label(label, limit=24):
    """清洗拍照标签，防止非法字符导致写入失败。"""
    cleaned = _LABEL_SAFE.sub('', (label or '').strip())
    return cleaned[:limit]


def faces_to_dict(faces):
    """把 (x,y,w,h) 列表转成可供前端绘制的 dict 列表。"""
    return [{"x": int(x), "y": int(y), "w": int(w), "h": int(h)} for (x, y, w, h) in faces]


def list_registered_names():
    """当前特征口径下已录入的姓名（旧版本记录不参与识别，也不计入人数）。"""
    _, info_list = face_db.get_all_features(version=FEATURE_VERSION)
    if not info_list:
        return []
    return [i['name'] for i in info_list]


def fail(message, code=400, **extra):
    payload = {"ok": False, "message": message}
    payload.update(extra)
    return jsonify(payload), code


# ==================== 静态页面 ====================
@app.route('/')
def index():
    return send_from_directory(WEB_DIR, 'index.html')


@app.route('/captured_photos/<path:filename>')
def serve_photo(filename):
    return send_from_directory(PHOTO_DIR, filename)


@app.route('/result_output/<path:filename>')
def serve_result(filename):
    return send_from_directory(RESULT_DIR, filename)


# ==================== 业务接口 ====================
@app.route('/api/info')
def api_info():
    """系统概览：特征库人数 + 已拍照片数 + 待重新录入的旧特征数。"""
    names = list_registered_names()
    photos = [f for f in os.listdir(PHOTO_DIR)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    return jsonify({
        "ok": True,
        "threshold": MATCH_THRESHOLD,
        "feature_version": FEATURE_VERSION,
        "people_count": len(names),
        "legacy_count": face_db.count_legacy(),
        "photo_count": len(photos),
        "names": names,
    })


@app.route('/api/detect', methods=['POST'])
def api_detect():
    """仅做人脸检测，返回人脸框（用于实时预览叠层）。"""
    data = request.get_json(silent=True) or {}
    try:
        image = decode_data_url(data.get('image'))
    except ValueError as exc:
        return fail(str(exc))

    with _infer_lock:
        faces = detector.detect_faces(image)
    return jsonify({"ok": True, "count": len(faces), "faces": faces_to_dict(faces),
                    "image": image_size(image)})


@app.route('/api/recognize', methods=['POST'])
def api_recognize():
    """识别：检测 -> 提特征 -> 与库比对 -> 返回结果（可选落盘标注图）。"""
    data = request.get_json(silent=True) or {}
    save_flag = bool(data.get('save', True))   # 实时识别传 false，不写磁盘
    try:
        image = decode_data_url(data.get('image'))
    except ValueError as exc:
        return fail(str(exc))

    annotated_url = None
    warning = None

    with _infer_lock:
        faces = detector.detect_faces(image)
        if not faces:
            return jsonify({"ok": True, "count": 0, "matched": 0, "faces": [],
                            "annotated": None,
                            "image": image_size(image),
                            "message": "未检测到人脸"})

        results = []
        for roi, _ in detector.crop_faces_rois(image, faces):
            results.append(FaceRecognition.recognize_face(roi, threshold=MATCH_THRESHOLD))

        # 实时识别会高频调用本接口，默认不落盘，避免 result_output 被刷爆
        if save_flag:
            annotated = draw_faces(image, faces, results)
            stamp = time.strftime('%Y%m%d_%H%M%S')
            filename = f"recognize_{stamp}_{int(time.time() * 1000) % 1000}.jpg"
            ok, err = save_jpeg(os.path.join(RESULT_DIR, filename), annotated)
            if ok:
                annotated_url = f"/result_output/{filename}"
            else:
                warning = f"标注图保存失败：{err}"

    matched = [r for r in results if r]
    payload_faces = []
    for (x, y, w, h), r in zip(faces, results):
        payload_faces.append({
            "x": int(x), "y": int(y), "w": int(w), "h": int(h),
            "name": r['name'] if r else None,
            "similarity": round(float(r['similarity']), 4) if r else None,
        })

    payload = {
        "ok": True,
        "count": len(faces),
        "matched": len(matched),
        "faces": payload_faces,
        "annotated": annotated_url,
        "image": image_size(image),
        "message": f"检测到 {len(faces)} 张人脸，匹配成功 {len(matched)} 张",
    }
    if warning:
        payload["warning"] = warning
    return jsonify(payload)


@app.route('/api/enroll', methods=['POST'])
def api_enroll():
    """人脸录入：检测 -> 取最大人脸 -> 提特征 -> 入库。"""
    data = request.get_json(silent=True) or {}
    name = (data.get('name') or '').strip()
    overwrite = bool(data.get('overwrite'))
    if not name:
        return fail("姓名不能为空")

    try:
        image = decode_data_url(data.get('image'))
    except ValueError as exc:
        return fail(str(exc))

    with _infer_lock:
        faces = detector.detect_faces(image)
        if not faces:
            return fail("未检测到人脸，请正对摄像头后重试")

        existing = list_registered_names()
        if name in existing and not overwrite:
            return jsonify({"ok": False, "code": "EXISTS",
                            "message": f"「{name}」已存在，是否覆盖？"}), 409
        if name in existing and overwrite:
            face_db.delete_by_name(name)

        # 取面积最大的人脸作为录入目标（多人入镜时更稳妥，与命令行端一致）
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        roi = image[y:y + h, x:x + w]
        feature = FaceRecognition.extract_features(roi)
        if feature is None:
            return fail("特征提取失败，请更换清晰的正脸照片")

        record_id = face_db.save_feature(feature, name)
        if record_id is None:
            return fail("写入特征库失败")

        count = len(list_registered_names())

    return jsonify({
        "ok": True,
        "message": f"已录入「{name}」" + ("（覆盖原记录）" if overwrite else ""),
        "name": name,
        "record_id": record_id,
        "feature_version": FEATURE_VERSION,
        "detected": len(faces),
        "faces": faces_to_dict(faces),
        "people_count": count,
    })


@app.route('/api/faces')
def api_faces():
    """列出当前口径下的特征库记录，附带待升级的旧记录数量。"""
    records = face_db.list_records(version=FEATURE_VERSION)
    return jsonify({
        "ok": True,
        "count": len(records),
        "feature_version": FEATURE_VERSION,
        "legacy_count": face_db.count_legacy(),
        "records": records,
    })


@app.route('/api/delete', methods=['POST'])
def api_delete():
    """删除人脸：按姓名或按记录 id。"""
    data = request.get_json(silent=True) or {}
    name = (data.get('name') or '').strip()
    record_id = data.get('id')

    with _infer_lock:
        if record_id is not None:
            deleted = face_db.delete_by_id(record_id)
            if not deleted:
                return fail("未找到该记录")
            return jsonify({"ok": True, "message": "已删除该记录", "deleted": deleted})

        if not name:
            return fail("请提供要删除的姓名")
        deleted = face_db.delete_by_name(name)
        if not deleted:
            return fail(f"特征库中没有「{name}」")
    return jsonify({"ok": True, "message": f"已删除「{name}」", "deleted": deleted})


@app.route('/api/save_photo', methods=['POST'])
def api_save_photo():
    """拍照并保存到本地 captured_photos 目录。"""
    data = request.get_json(silent=True) or {}
    label = sanitize_label(data.get('label'))
    try:
        image = decode_data_url(data.get('image'))
    except ValueError as exc:
        return fail(str(exc))

    stamp = time.strftime('%Y%m%d_%H%M%S')
    tag = f"_{label}" if label else ""
    filename = f"photo_{stamp}_{int(time.time() * 1000) % 1000}{tag}.jpg"
    path = os.path.join(PHOTO_DIR, filename)

    ok, err = save_jpeg(path, image)
    if not ok:
        # 关键：写盘失败必须如实报错，否则前端相册会出现一张打不开的破图
        return fail(f"照片保存失败：{err}", 500)

    return jsonify({
        "ok": True,
        "message": "照片已保存到本地",
        "filename": filename,
        "url": f"/captured_photos/{filename}",
        "path": path,
        "size": [int(image.shape[1]), int(image.shape[0])],
    })


@app.route('/api/photos')
def api_photos():
    """列出已保存的本地照片（按时间倒序）。"""
    files = [f for f in os.listdir(PHOTO_DIR)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    files.sort(reverse=True)
    photos = [{
        "filename": f,
        "url": f"/captured_photos/{f}",
        "mtime": time.strftime('%Y-%m-%d %H:%M:%S',
                               time.localtime(os.path.getmtime(os.path.join(PHOTO_DIR, f)))),
    } for f in files]
    return jsonify({"ok": True, "count": len(photos), "photos": photos})


# ==================== 服务器摄像头（兼容嵌入式预览） ====================
# 部分环境（如内嵌 WebView / iframe 预览）会拦截浏览器的摄像头权限，
# 此时改由后端进程直接打开摄像头并把帧推给页面，绕开浏览器授权限制。
_cam_lock = threading.Lock()
_cam_cap = None


@app.route('/api/cam/open', methods=['POST'])
def api_cam_open():
    """由后端打开本机摄像头。"""
    global _cam_cap
    with _cam_lock:
        if _cam_cap is not None and _cam_cap.isOpened():
            return jsonify({"ok": True, "message": "摄像头已开启（服务器模式）", "reused": True})

        # Windows 上优先用 DirectShow 后端，打开更快更稳
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)     # 退回默认后端再试一次
        if not cap.isOpened():
            cap.release()
            return fail("后端无法打开摄像头：设备不存在或被其它程序占用")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(4):                # 预热，丢掉前几帧
            cap.read()
        _cam_cap = cap
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return jsonify({"ok": True, "message": "摄像头已开启（服务器模式）", "size": [w, h]})


@app.route('/api/cam/close', methods=['POST'])
def api_cam_close():
    """释放后端摄像头。"""
    global _cam_cap
    with _cam_lock:
        if _cam_cap is not None:
            try:
                _cam_cap.release()
            except Exception:
                pass
            _cam_cap = None
    return jsonify({"ok": True, "message": "摄像头已关闭"})


@app.route('/api/cam/frame')
def api_cam_frame():
    """返回摄像头当前帧（JPEG），供前端轮询绘制。"""
    with _cam_lock:
        if _cam_cap is None or not _cam_cap.isOpened():
            return fail("摄像头未开启", 409)
        ok, frame = _cam_cap.read()
    if not ok or frame is None:
        return fail("读取摄像头帧失败", 500)
    ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return fail("帧编码失败", 500)
    resp = Response(buf.tobytes(), mimetype='image/jpeg')
    resp.headers['Cache-Control'] = 'no-store'
    return resp


# ==================== 本地照片删除 ====================
def _safe_photo_path(filename):
    """只允许操作 captured_photos 目录内的文件，防止目录穿越。"""
    name = (filename or '').strip()
    if not name:
        return None, "缺少文件名"
    if os.path.basename(name) != name or name in ('.', '..'):
        return None, "文件名非法"
    if not name.lower().endswith(('.jpg', '.jpeg', '.png')):
        return None, "只支持删除 jpg/png 图片"
    return os.path.join(PHOTO_DIR, name), None


@app.route('/api/photo_delete', methods=['POST'])
def api_photo_delete():
    """删除单张本地照片。"""
    data = request.get_json(silent=True) or {}
    path, err = _safe_photo_path(data.get('filename'))
    if err:
        return fail(err)
    if not os.path.exists(path):
        return fail("照片不存在，可能已被删除")
    try:
        os.remove(path)
    except Exception as exc:
        return fail(f"删除失败：{exc}")
    return jsonify({"ok": True, "message": f"已删除 {os.path.basename(path)}",
                    "filename": os.path.basename(path)})


@app.route('/api/photos_clear', methods=['POST'])
def api_photos_clear():
    """清空全部本地照片。"""
    files = [f for f in os.listdir(PHOTO_DIR)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not files:
        return jsonify({"ok": True, "message": "没有可删除的照片", "deleted": 0})
    deleted, failed = 0, []
    for f in files:
        path, err = _safe_photo_path(f)
        if err:
            continue
        try:
            os.remove(path)
            deleted += 1
        except Exception:
            failed.append(f)
    msg = f"已清空 {deleted} 张照片" + (f"，{len(failed)} 张删除失败" if failed else "")
    return jsonify({"ok": True, "message": msg, "deleted": deleted, "failed": failed})


# ==================== 错误处理 ====================
@app.errorhandler(404)
def not_found(_):
    return fail("接口或资源不存在", 404)


@app.errorhandler(405)
def method_not_allowed(_):
    return fail("请求方法不被支持", 405)


@app.errorhandler(413)
def payload_too_large(_):
    return fail("上传内容过大（上限 32 MB），请降低图片尺寸后重试", 413)


@app.errorhandler(500)
def server_error(exc):
    traceback.print_exc()
    return fail("服务器内部错误", 500)


# ==================== 退出清理 ====================
def _shutdown():
    """进程退出时释放摄像头与数据库连接，避免设备/文件句柄被占住。"""
    global _cam_cap
    try:
        if _cam_cap is not None:
            _cam_cap.release()
            _cam_cap = None
    except Exception:
        pass
    face_db.close()


atexit.register(_shutdown)


if __name__ == '__main__':
    print("=" * 56)
    print("  人脸识别系统 Web 服务已启动")
    print(f"  特征口径 v{FEATURE_VERSION}（旧版本特征需重新录入）")
    print("  请用浏览器打开：  http://127.0.0.1:5000")
    print("  摄像头 / 照片 / 特征库 均为本机本地操作")
    print("  提示：若浏览器不允许摄像头（如内嵌预览），")
    print("        可在页面上切换为「服务器摄像头」模式。")
    print("=" * 56)
    try:
        # FaceRecognition 与 face_db 为模块级单例（非线程安全），故关闭多线程。
        app.run(host='127.0.0.1', port=5000, debug=False, threaded=False)
    finally:
        _shutdown()
