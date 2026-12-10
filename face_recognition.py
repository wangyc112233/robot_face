"""
人脸特征提取与比对
====================
- 特征提取：InceptionResnetV1（facenet，vgface2 预训练），输出 512 维向量并做 L2 归一化
- 比对方式：余弦相似度（向量已归一化，等价于点积），阈值默认 0.6

预处理口径（v2）
----------------
facenet 要求输入按 (pixel - 127.5) / 128.0 归一到 [-1, 1]。
早期版本直接把 0~255 的像素送进模型，同一个人同一张图仍能比对成功，
但跨光照 / 跨姿态时相似度会明显偏低，因此改为标准预处理。
口径变更会改变特征空间，旧特征由 db_utils.FEATURE_VERSION 隔离，需重新录入。
"""

import os
import cv2
import torch
import numpy as np
from facenet_pytorch import InceptionResnetV1
from db_utils import face_db, FEATURE_VERSION

# facenet 标准预处理参数
PIXEL_MEAN = 127.5
PIXEL_STD = 128.0
INPUT_SIZE = (160, 160)


class FaceRecognition:
    _model = None
    _device = None

    @classmethod
    def _get_model(cls):
        if cls._model is None:
            cls._device = 'cuda' if torch.cuda.is_available() else 'cpu'
            cls._model = InceptionResnetV1(pretrained='vggface2').eval().to(cls._device)
        return cls._model

    @classmethod
    def preprocess(cls, face_image):
        """BGR 人脸 ROI -> 归一化后的 (1, 3, 160, 160) tensor。"""
        img_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1)
        tensor = tensor.unsqueeze(0).float()
        # 关键：(0~255) -> (-1~1)
        tensor = (tensor - PIXEL_MEAN) / PIXEL_STD
        return tensor.to(cls._device)

    @classmethod
    def extract_features(cls, face_image):
        """提取 L2 归一化后的特征向量，形状 (1, 512)。

        face_image 可以是 numpy 数组（BGR ROI）或图像文件路径（str）。
        """
        model = cls._get_model()

        if isinstance(face_image, str):
            if not os.path.exists(face_image):
                print(f"Image path does not exist: {face_image}")
                return None
            face_image = cv2.imdecode(np.fromfile(face_image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if face_image is None:
                print(f"Failed to read image: {face_image}")
                return None

        try:
            face_tensor = cls.preprocess(face_image)
            with torch.no_grad():
                embedding = model(face_tensor)
                l2_norm = torch.norm(embedding, p=2, dim=1, keepdim=True)
                normalized = (embedding / l2_norm).cpu().numpy()
            return normalized
        except Exception as exc:
            print(f"Error extracting features: {exc}")
            return None

    @classmethod
    def recognize_face(cls, face_image, threshold=0.6):
        """1:N 比对。命中返回 {'name', 'similarity'}，未命中返回 None。"""
        target_feature = cls.extract_features(face_image)
        if target_feature is None:
            return None

        # 只与「当前特征口径」的记录比对，旧版本特征不参与
        registered_features, info_list = face_db.get_all_features(version=FEATURE_VERSION)
        if registered_features is None or len(registered_features) == 0:
            legacy = face_db.count_legacy()
            if legacy:
                print(f"No features of version v{FEATURE_VERSION}; "
                      f"{legacy} legacy record(s) need re-enrollment.")
            else:
                print("No registered faces found.")
            return None

        # 双方均已 L2 归一化，点积即余弦相似度
        similarities = registered_features @ target_feature.reshape(-1)
        max_idx = int(np.argmax(similarities))
        max_similarity = float(similarities[max_idx])

        if max_similarity >= threshold:
            return {'name': info_list[max_idx]['name'], 'similarity': max_similarity}
        print(f"No matching face found. Max similarity: {max_similarity:.4f}")
        return None
