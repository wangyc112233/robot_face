import os
import re
import tempfile
import shutil
import cv2
import numpy as np


class FaceDetection:
    def __init__(self, model_name='haarcascade_frontalface_default.xml'):
        if not hasattr(cv2, 'CascadeClassifier'):
            raise RuntimeError("OpenCV is not installed or does not have the required modules.")

        # 定位模型文件：优先用 opencv 自带目录，其次用项目目录
        model_path = cv2.data.haarcascades + model_name
        if not os.path.exists(model_path):
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), model_name)

        # OpenCV 底层无法读取中文路径下的文件，若路径含非 ASCII 字符，
        # 则把模型复制到英文临时目录后再加载（Windows 中文路径兼容处理）
        load_path = model_path
        if re.search(r'[^\x00-\x7f]', model_path):
            try:
                tmp_dir = tempfile.mkdtemp(prefix='opencv_models_')
                load_path = os.path.join(tmp_dir, os.path.basename(model_path))
                shutil.copy(model_path, load_path)
            except Exception:
                load_path = model_path

        self.face_engine = cv2.CascadeClassifier(load_path)
        if self.face_engine.empty():
            raise ValueError(
                f"Failed to load the face detection model: {model_name}. "
                f"Please ensure the model file exists in the OpenCV haarcascades directory."
            )

    @staticmethod
    def preprocess(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return gray

    def detect_faces(self, image, scale_factor=1.1, min_neighbors=5, min_size=(50, 50)):
        if not isinstance(image, (np.ndarray)):
            raise ValueError("Input image must be a numpy array.")
        gray = self.preprocess(image)
        faces = self.face_engine.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )
        height, width = image.shape[:2]
        valid_faces = []
        for (x, y, w, h) in faces:
            if w < 10 or h < 10:
                continue
            x2, y2 = x + w, y + h
            if x < 0 or y < 0 or x2 > width or y2 > height:
                continue
            valid_faces.append((x, y, w, h))
        return valid_faces

    @staticmethod
    def crop_faces_rois(images, faces):
        rois = []
        for (x, y, w, h) in faces:
            rois.append((images[y:y + h, x:x + w], (x, y, w, h)))
        return rois
