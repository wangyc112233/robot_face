"""
图像绘制公共工具
=================
OpenCV 不支持绘制中文，需要借 PIL 中转；同时各平台自带中文字体路径不同。
原先 main.py 与 web_app.py 各自复制了一份实现，且字体路径硬编码为
C:/Windows/Fonts/simhei.ttf（非 Windows 环境必然加载失败），现统一收到这里。

对外提供：
  - load_cjk_font(size)                 加载中文字体（带缓存与多路径回退）
  - put_chinese_text(img, ...)          在 BGR 图上绘制中文
  - draw_faces(img, faces, results)     画人脸框 + 身份/相似度标注
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 识别成功 / 未匹配 的框线颜色（BGR），两端共用同一套配色
COLOR_MATCHED = (0, 200, 83)
COLOR_UNKNOWN = (60, 60, 235)

# 中文字体候选：环境变量 > Windows > macOS > Linux 常见路径
_FONT_CANDIDATES = [
    os.environ.get('ROBOT_FACE_FONT', ''),
    'C:/Windows/Fonts/simhei.ttf',
    'C:/Windows/Fonts/msyh.ttc',
    'C:/Windows/Fonts/msyhbd.ttc',
    'C:/Windows/Fonts/simsun.ttc',
    '/System/Library/Fonts/PingFang.ttc',
    '/System/Library/Fonts/STHeiti Medium.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
]

_font_cache = {}
_font_path_cache = {'resolved': False, 'path': None}


def _resolve_font_path():
    """按候选顺序找到第一个存在的中文字体文件；都找不到返回 None。"""
    if _font_path_cache['resolved']:
        return _font_path_cache['path']
    found = None
    for path in _FONT_CANDIDATES:
        if path and os.path.exists(path):
            found = path
            break
    _font_path_cache['resolved'] = True
    _font_path_cache['path'] = found
    return found


def load_cjk_font(size):
    """加载指定字号的中文字体，失败时退回 PIL 默认字体（中文会显示为方块）。"""
    if size in _font_cache:
        return _font_cache[size]

    path = _resolve_font_path()
    font = None
    if path:
        try:
            font = ImageFont.truetype(path, size)
        except Exception as exc:
            print(f"[vision_utils] 字体加载失败 {path}: {exc}")
    if font is None:
        font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def put_chinese_text(img, text, position, font_size=22, color=(0, 255, 0)):
    """在 BGR 图像上绘制中文，返回绘制后的新图（不修改入参）。"""
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = load_cjk_font(font_size)
    # PIL 的 fill 是 RGB，入参沿用 BGR 习惯时需反转
    draw.text(position, text, font=font, fill=tuple(reversed(color)))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def draw_faces(image, faces, results, font_size=20):
    """画人脸框并标注身份。

    :param faces:   [(x, y, w, h), ...] 人脸框
    :param results: 与 faces 等长的识别结果，未匹配处为 None
    :return: 标注后的新图
    """
    canvas = image.copy()
    for (x, y, w, h), result in zip(faces, results):
        if result is not None:
            text = f"{result['name']} ({result['similarity']:.2f})"
            color = COLOR_MATCHED
        else:
            text = "Unknown"
            color = COLOR_UNKNOWN
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        canvas = put_chinese_text(canvas, text, (x, max(y - 30, 0)),
                                  font_size=font_size, color=color)
    return canvas
