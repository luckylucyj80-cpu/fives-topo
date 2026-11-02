"""
图像和文件 I/O 统一接口
使用 cv2.imdecode/imencode 处理 Windows 中文路径问题
"""
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def read_gray(path: Path | str) -> np.ndarray:
    """
    读取灰度图像

    Args:
        path: 图像文件路径

    Returns:
        np.ndarray: uint8 [H, W]，彩色图会自动转换为灰度
    """
    path = Path(path)
    # 使用 np.fromfile + cv2.imdecode 绕过中文路径问题
    img_bytes = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"无法读取图像: {path}")
    return img


def read_rgb(path: Path | str) -> np.ndarray:
    """
    读取 RGB 图像

    Args:
        path: 图像文件路径

    Returns:
        np.ndarray: uint8 [H, W, 3]，BGR 转为 RGB 顺序
    """
    path = Path(path)
    img_bytes = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"无法读取图像: {path}")
    # OpenCV 读入为 BGR，转为 RGB
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: Path | str) -> np.ndarray:
    """
    读取二值掩码

    Args:
        path: 掩码文件路径

    Returns:
        np.ndarray: bool [H, W]，像素值 > 127 为 True
    """
    img = read_gray(path)
    return img > 127


def read_prob(path: Path | str) -> np.ndarray:
    """
    读取概率图

    Args:
        path: 概率图文件路径（uint8 PNG）

    Returns:
        np.ndarray: float32 [H, W]，取值 [0, 1]
    """
    img = read_gray(path)
    return img.astype(np.float32) / 255.0


def write_gray(path: Path | str, arr: np.ndarray) -> None:
    """
    写入灰度图像

    Args:
        path: 输出路径
        arr: uint8 [H, W]
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 确保是 uint8
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)

    # 使用 cv2.imencode + tofile 绕过中文路径
    success, encoded = cv2.imencode('.png', arr)
    if not success:
        raise IOError(f"编码图像失败: {path}")
    encoded.tofile(str(path))


def write_mask(path: Path | str, mask: np.ndarray) -> None:
    """
    写入二值掩码

    Args:
        path: 输出路径
        mask: bool [H, W]，True 存为 255，False 存为 0
    """
    arr = np.where(mask, 255, 0).astype(np.uint8)
    write_gray(path, arr)


def write_prob(path: Path | str, prob: np.ndarray) -> None:
    """
    写入概率图

    Args:
        path: 输出路径
        prob: float32 [H, W]，取值 [0, 1]
    """
    # clip 到 [0, 1] 后转为 uint8
    prob = np.clip(prob, 0, 1)
    arr = np.round(prob * 255).astype(np.uint8)
    write_gray(path, arr)


def read_json(path: Path | str) -> dict | list:
    """读取 JSON 文件"""
    path = Path(path)
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_json(path: Path | str, obj: Any) -> None:
    """写入 JSON 文件"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_yaml(path: Path | str) -> dict:
    """读取 YAML 文件"""
    path = Path(path)
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)