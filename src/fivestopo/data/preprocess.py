"""
预处理与多分辨率版本（任务 A4，SPEC 3.5）
绿通道 → CLAHE(clip 2.0, 8×8) → FOV 外置 0；标注与 FOV 求交；缩放到 1024、512
"""
import cv2
import numpy as np

CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
SIZES = {"r2048": 2048, "r1024": 1024, "r512": 512}


def preprocess_image(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """
    绿通道 + CLAHE，FOV 外置 0

    Args:
        rgb: uint8 [H, W, 3]，RGB 顺序
        fov: bool [H, W]

    Returns:
        np.ndarray: uint8 [H, W]
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"需要 RGB 图像 [H,W,3]，实际形状 {rgb.shape}")
    green = np.ascontiguousarray(rgb[..., 1])
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    out = clahe.apply(green)
    out[~fov] = 0
    return out


def clean_label(label: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """标注与 FOV 求交，去掉 FOV 外的标注瑕疵（SPEC 3.5）"""
    return label.astype(bool) & fov.astype(bool)


def resize_image(img: np.ndarray, size: int) -> np.ndarray:
    """
    缩放灰度图（面积插值）

    Args:
        img: uint8 [H, W]
        size: 目标边长

    Returns:
        np.ndarray: uint8 [size, size]
    """
    if img.shape == (size, size):
        return img.copy()
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """
    缩放二值掩码：先转 float 用面积插值，再以 >= 0.5 二值化

    不用最近邻：最近邻的结果取决于像素恰好落在哪一行/列，例如位于奇数行的 1 像素细线缩小一半后会整条消失。
    但要注意：任何方法缩小 2 倍后，1 像素宽的斜向血管都会断成多段，这是降低分辨率本身的代价。

    Args:
        mask: bool [H, W]
        size: 目标边长

    Returns:
        np.ndarray: bool [size, size]
    """
    if mask.shape == (size, size):
        return mask.astype(bool).copy()
    return cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) >= 0.5
