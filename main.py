"""
人脸检测识别系统（命令行版）
==============================
菜单式入口，读取本地图片或直接调用摄像头，完成录入 / 识别 / 查询 / 删除。

注意：本文件与 web_app.py 是并列的两套入口，共用下面的算法与数据模块：
  - face_detection.FaceDetection        人脸检测
  - face_recognition.FaceRecognition    特征提取与比对
  - db_utils.face_db                    特征库
  - vision_utils                        中文标注绘制

启动：  .venv/Scripts/python.exe main.py
"""

import os
import cv2
import numpy as np

from face_detection import FaceDetection
from face_recognition import FaceRecognition
from db_utils import face_db, FEATURE_VERSION
from vision_utils import draw_faces

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, 'result_output')
face_detector = FaceDetection(model_name='haarcascade_frontalface_alt2.xml')


# ==================== 通用工具 ====================
def read_image(image_path):
    """步骤1：读取本地图片 + 合法性校验"""
    if not os.path.exists(image_path):
        print(f"图片文件不存在：{image_path}")
        return None
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        print(f"无法读取图片：{image_path}（可能格式不支持或文件损坏）")
    return image


def save_result(image, prefix='result'):
    """步骤5：保存标注后的结果图"""
    os.makedirs(RESULT_DIR, exist_ok=True)
    save_path = os.path.join(RESULT_DIR, f"{prefix}_{int(cv2.getTickCount() % 1e9)}.jpg")
    try:
        success, buffer = cv2.imencode('.jpg', image)
        if not success:
            raise IOError("图像编码失败")
        with open(save_path, 'wb') as f:
            f.write(buffer)
        print(f"结果图已保存：{save_path}")
    except Exception as e:
        print(f"结果图保存失败：{e}")


def pick_target_face(faces):
    """多人入镜时取面积最大的人脸作为录入目标（与 Web 端保持一致）。"""
    return max(faces, key=lambda f: f[2] * f[3])


def save_face_feature(image, face_box, name):
    """截取指定人脸 -> 提特征 -> 入库，返回是否成功。"""
    x, y, w, h = face_box
    roi = image[y:y + h, x:x + w]
    feature = FaceRecognition.extract_features(roi)
    if feature is None:
        print("特征提取失败，请更换清晰的正脸照片")
        return False
    if face_db.save_feature(feature, name) is None:
        print(f"写入特征库失败：{name} 可能已存在")
        return False
    print(f"已录入「{name}」")
    return True


# ==================== 业务功能 ====================
def register_face_from_image():
    """录入人脸：读图 -> 检测 -> 取最大人脸 -> 提特征 -> 入库"""
    image_path = input("请输入人脸图像路径：").strip()
    image = read_image(image_path)
    if image is None:
        return

    face_id = input("请输入该人的姓名（身份标签）：").strip()
    if not face_id:
        print("姓名不能为空")
        return

    faces = face_detector.detect_faces(image)
    if not faces:
        print("未检测到人脸")
        return
    print(f"检测到 {len(faces)} 张人脸" +
          ("，将取其中面积最大的一张录入" if len(faces) > 1 else ""))
    save_face_feature(image, pick_target_face(faces), face_id)


def recognize_from_image():
    """图片识别：读图 -> 检测 -> 逐张比对 -> 画框标注 -> 保存结果图"""
    image_path = input("请输入要识别的图像路径：").strip()
    image = read_image(image_path)
    if image is None:
        return

    faces = face_detector.detect_faces(image)
    if not faces:
        print("未检测到人脸")
        return
    print(f"检测到 {len(faces)} 张人脸")

    results = []
    for roi, _ in face_detector.crop_faces_rois(image, faces):
        results.append(FaceRecognition.recognize_face(roi))

    drawn = draw_faces(image, faces, results)
    cv2.imshow("识别结果（按任意键关闭）", drawn)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    save_result(drawn, prefix='recognize')

    recognized = [r['name'] for r in results if r]
    print(f"识别完成：{len(recognized)}/{len(results)} 人匹配成功" +
          (f"，结果：{recognized}" if recognized else ""))


def recognize_from_camera():
    """摄像头实时识别：循环 读帧 -> 检测 -> 截取 -> 比对 -> 标注 -> 刷新显示"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 摄像头打开失败")
        return

    print("实时识别启动，按 'q' 或 ESC 退出")

    FRAME_INTERVAL = 5
    frame_count = 0
    last_faces = []
    last_results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取摄像头帧")
            break

        if frame_count % FRAME_INTERVAL == 0:
            faces = face_detector.detect_faces(frame)
            results = []
            for roi, _ in face_detector.crop_faces_rois(frame, faces):
                results.append(FaceRecognition.recognize_face(roi))
            last_faces = faces
            last_results = results
        frame_count += 1

        drawn = draw_faces(frame, last_faces, last_results)
        cv2.putText(drawn, "Press 'q' or ESC to quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Real-time Face Recognition", drawn)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


def register_face_from_camera():
    """摄像头录入人脸：按 's' 保存当前帧最大人脸特征入库，按 'q' 退出"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("摄像头打开失败")
        return

    print("=" * 45)
    print("摄像头人脸采集：按 's' 录入，按 'q' 退出")
    print("=" * 45)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取摄像头帧")
            break

        faces = face_detector.detect_faces(frame)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, "Press 's' to save, 'q' to quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Face Register", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            if not faces:
                print("未检测到人脸，请调整姿势")
                continue
            face_id = input("请输入人脸ID（姓名）：").strip()
            if not face_id:
                print("人脸ID不能为空")
                continue
            save_face_feature(frame, pick_target_face(faces), face_id)
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def show_all_features():
    """查看特征库：共几人、每条记录信息"""
    records = face_db.list_records(version=FEATURE_VERSION)
    legacy = face_db.count_legacy()

    if not records:
        print("特征库为空，请先录入人脸")
    else:
        print(f"特征口径 v{FEATURE_VERSION}，共 {len(records)} 条记录")
        for r in records:
            print(f"  记录ID={r['id']}，姓名={r['name']}，维度={r['dim']}，入库={r['timestamp']}")

    if legacy:
        print(f"另有 {legacy} 条旧口径（v1）记录不参与识别，需重新录入后才会生效。")


def delete_face():
    """删除某人的特征"""
    face_id = input("请输入要删除的姓名：").strip()
    if not face_id:
        return
    deleted = face_db.delete_by_name(face_id)
    if deleted:
        print(f"已删除「{face_id}」的 {deleted} 条记录")
    else:
        print(f"特征库中没有「{face_id}」")


# ==================== 主菜单 ====================
if __name__ == '__main__':
    while True:
        print("#" * 20 + " 人脸检测识别系统（实训版） " + "#" * 20)
        print("1. 通过图片录入人脸")
        print("2. 通过摄像头录入人脸")
        print("3. 查看特征库")
        print("4. 从图片识别人脸")
        print("5. 摄像头实时识别人脸")
        print("6. 删除已录入人脸")
        print("0. 退出系统")
        choice = input("请输入选项：").strip()

        if choice == "1":
            register_face_from_image()
        elif choice == "2":
            register_face_from_camera()
        elif choice == "3":
            show_all_features()
        elif choice == "4":
            recognize_from_image()
        elif choice == "5":
            recognize_from_camera()
        elif choice == "6":
            delete_face()
        elif choice == "0":
            face_db.close()
            print("系统已退出")
            break
        else:
            print("选项不存在，请重新输入")
