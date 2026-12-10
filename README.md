# 人脸识别系统（Web + 命令行双端）

基于 OpenCV + facenet 的人脸识别与特征库管理。提供网页版与命令行版两套入口，
共用同一套检测、特征提取、比对与存储模块。

- **Web 端**：`web_app.py` + `web/index.html`，浏览器取流或后端直采推流，支持拍照、录入、识别、删除
- **命令行端**：`main.py`，菜单式操作，适合离线批量处理本地图片

## 功能

| 功能 | Web | 命令行 |
|---|---|---|
| 打开 / 关闭摄像头 | ✅ 浏览器 + 服务器双通道 | ✅ 直接调用 |
| 拍照并保存到本地 | ✅ `captured_photos/` | — |
| 人脸录入（建库） | ✅ 摄像头 / 图片文件 | ✅ 图片 / 摄像头 |
| 人脸识别（1:N） | ✅ 单次 / 实时 | ✅ 图片 / 实时 |
| 查看特征库 | ✅ | ✅ |
| 删除人脸 | ✅ 按姓名 / 按 ID | ✅ 按姓名 |
| 删除已拍照片 | ✅ 单张 / 清空 | — |

## 目录结构

```
robot_face/
├── web_app.py           Flask 后端：16 个 REST 接口 + 静态页托管 + 服务器摄像头推流
├── web/index.html       单文件前端（内联 CSS/JS），无构建步骤
├── main.py              命令行入口（菜单 1~6）
├── face_detection.py    Haar 级联检测，输出人脸框并裁 ROI
├── face_recognition.py  InceptionResnetV1 提 512 维特征 + 余弦相似度比对
├── db_utils.py          SQLite 特征库（含特征版本隔离与旧库迁移）
├── vision_utils.py      中文标注绘制、字体路径探测（两端共用）
├── face_database.db     特征库（运行时生成）
├── captured_photos/     拍照存档（运行时生成）
└── result_output/       识别标注图（运行时生成）
```

两个入口是**并列**关系，共用下面 4 个模块，互不调用。

## 快速开始

```bash
# 1. 建虚拟环境（已存在可跳过）
python -m venv .venv

# 2. 安装依赖
.venv/Scripts/python.exe -m pip install -r requirements.txt

# 3A. 启动网页版，浏览器打开 http://127.0.0.1:5000
.venv/Scripts/python.exe web_app.py

# 3B. 或启动命令行版
.venv/Scripts/python.exe main.py
```

> 首次启动会下载 facenet 预训练权重（约 100 MB），之后走本地缓存。

## 算法链路

```
图像 → Haar 级联检测人脸框 → 裁 ROI → resize 160×160 → (pixel-127.5)/128
     → InceptionResnetV1 → 512 维向量 → L2 归一化 → 余弦相似度 → 阈值判定
```

| 环节 | 参数 |
|---|---|
| 检测器 | `haarcascade_frontalface_alt2.xml`，`scaleFactor=1.1`，`minNeighbors=5`，最小 `50×50` |
| 特征维度 | 512（float32，2048 B） |
| 匹配阈值 | 余弦相似度 `0.6`（`web_app.MATCH_THRESHOLD` / `recognize_face(threshold=)`） |
| 多人入镜 | 录入时取**面积最大**的人脸（两端一致） |
| 识别图尺寸 | 前端默认缩放到长边 640 px、JPEG 质量 0.90，可在页面调节 |

## 接口一览（`web_app.py`）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/info` | 阈值、人数、照片数、待重录旧特征数 |
| POST | `/api/detect` | 仅检测，返回人脸框 + 实际处理尺寸 |
| POST | `/api/recognize` | 检测 + 识别；`save=false` 时不落盘标注图 |
| POST | `/api/enroll` | 录入；同名返回 `409 EXISTS`，带 `overwrite` 则覆盖 |
| GET | `/api/faces` | 特征库列表（当前口径） |
| POST | `/api/delete` | 按 `name` 或 `id` 删除 |
| POST | `/api/save_photo` | 拍照存本地 |
| GET | `/api/photos` | 照片列表 |
| POST | `/api/photo_delete` | 删除单张照片（含路径穿越校验） |
| POST | `/api/photos_clear` | 清空照片 |
| POST | `/api/cam/open` | 后端打开摄像头 |
| POST | `/api/cam/close` | 释放摄像头 |
| GET | `/api/cam/frame` | 取当前帧（JPEG） |

统一响应：成功 `{"ok": true, ...}`，失败 `{"ok": false, "message": "..."}` + 对应 HTTP 状态码。

## 特征版本（重要）

`db_utils.FEATURE_VERSION` 标记特征计算口径：

- **v1**：早期实现直接把 0~255 原始像素送进模型（缺少标准归一化）
- **v2**：当前实现，按 facenet 要求归一化到 [-1, 1]

两种口径的向量不在同一特征空间，混比没有意义。因此：

- 识别**只与当前版本**的记录比对，旧记录原样保留不删
- 旧记录需**重新录入一次**才会升级生效；`/api/info` 的 `legacy_count` 会提示还有几条待重录
- 旧库结构升级走 `ALTER TABLE ADD COLUMN`，不再 `DROP TABLE` 重建

## 已知限制

1. **仅监听 127.0.0.1，无鉴权**。CORS 为 `*` 以便预览容器访问，若浏览器同时开着不受信任的网页，
   该网页理论上可调用写接口（删人脸、删照片）。个人本机使用可接受，多用户部署需自行加鉴权。
2. **Haar 级联对侧脸、遮挡、强逆光不敏感**。要提升精度可换 MTCNN / RetinaFace，代价是延迟与算力。
3. **SQLite 连接与 torch 模型为模块级单例，非线程安全**，故 Flask 以 `threaded=False` 运行，
   并用全局锁串行化推理与写库。如需并发，应改为连接池 + 每请求独立会话。
4. **同名视为同一人**，一个姓名只保留一条特征，不支持一人多张样本。

## 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| 浏览器打开摄像头报 `NotAllowedError` | 页面在内嵌 WebView / iframe 中，浏览器拦截权限。切到「服务器摄像头」模式，或在新标签页打开 |
| `curl http://127.0.0.1:5000` 不通 | 环境变量里配了 http 代理，加 `--noproxy '*'`；浏览器不受影响 |
| 识别一直「未知人脸」 | 特征库为空，或记录是 v1 旧特征，重新录入一次即可 |
| 中文标注显示为方块 | 未找到中文字体，可用环境变量 `ROBOT_FACE_FONT` 指定字体文件路径 |
