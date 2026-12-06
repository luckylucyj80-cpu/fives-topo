"""
失败案例的可视化叠加（任务 C6，TASKS_C C6 第 3 条）

规格（任务书原文）：
    每张图每类取最长的 3 个，以其中心裁 160×160：
    原图、GT、预测叠加（GT 绿、预测红、重叠黄）拼成一张。

本模块只负责「裁剪 + 上色 + 拼图」，不判断案例类型（那是 c_failure_cases.py 的事）。
颜色约定与全项目一致：GT 绿、预测红、重叠黄。
"""
from __future__ import annotations

import numpy as np

# 任务书规定的裁剪尺寸
PATCH_SIZE = 160
# 叠加图的颜色（RGB）
COLOR_GT = np.array([0, 220, 0], dtype=np.uint8)
COLOR_PRED = np.array([220, 0, 0], dtype=np.uint8)
COLOR_OVERLAP = np.array([230, 210, 0], dtype=np.uint8)


def clamp_center(y: int, x: int, size: int, shape: tuple[int, int]) -> tuple[int, int]:
    """
    把裁剪窗口整体平移到图内（不缩小窗口，靠平移解决贴边）

    Args:
        y, x: 案例中心点（像素坐标）
        size: 窗口边长
        shape: (H, W)

    Returns:
        tuple[int, int]: 窗口左上角 (y0, x0)
    """
    h, w = shape
    y0 = int(min(max(y - size // 2, 0), max(h - size, 0)))
    x0 = int(min(max(x - size // 2, 0), max(w - size, 0)))
    return y0, x0


def crop_patch(arr: np.ndarray, y: int, x: int, size: int = PATCH_SIZE) -> np.ndarray:
    """按中心点裁 size×size；贴边时整体平移。arr 可为 [H,W] 或 [H,W,3]"""
    y0, x0 = clamp_center(y, x, size, arr.shape[:2])
    patch = arr[y0:y0 + size, x0:x0 + size]
    if patch.shape[0] != size or patch.shape[1] != size:
        # 图像本身小于窗口时补零（合成测试用）
        out = np.zeros((size, size, *arr.shape[2:]), dtype=arr.dtype)
        out[:patch.shape[0], :patch.shape[1]] = patch
        return out
    return patch


def overlay_rgb(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """
    GT / 预测叠加成 RGB：GT 绿、预测红、重叠黄

    Args:
        gt, pred: bool [H, W]

    Returns:
        np.ndarray: uint8 [H, W, 3]
    """
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    out = np.zeros((*gt.shape, 3), dtype=np.uint8)
    both = gt & pred
    out[gt & ~both] = COLOR_GT
    out[pred & ~both] = COLOR_PRED
    out[both] = COLOR_OVERLAP
    return out


def to_rgb_gray(img: np.ndarray) -> np.ndarray:
    """uint8 灰度 [H,W] → RGB [H,W,3]（用于原图面板）"""
    if img.ndim == 2:
        return np.repeat(img[:, :, None], 3, axis=2)
    return img


def _label_bar(height: int, width: int, rgb: tuple[int, int, int]) -> np.ndarray:
    """每块面板顶部的色条，用来区分「原图 / GT / 预测叠加」"""
    bar = np.zeros((8, width, 3), dtype=np.uint8)
    bar[:, :] = rgb
    return bar


def compose_case(image: np.ndarray, gt: np.ndarray, pred: np.ndarray,
                 y: int, x: int, size: int = PATCH_SIZE) -> np.ndarray:
    """
    拼成一张三面板对照图：原图 | GT | GT+预测叠加（每个面板上方 8 像素色条）

    Args:
        image: uint8 [H, W]，预处理后的灰度图
        gt, pred: bool [H, W]
        y, x: 案例中心
        size: 面板边长

    Returns:
        np.ndarray: uint8 [size+8, size*3, 3]，三块面板横向拼接
    """
    img_p = to_rgb_gray(crop_patch(image, y, x, size))
    gt_p = overlay_rgb(*_both(crop_patch(gt, y, x, size)))
    ov_p = overlay_rgb(crop_patch(gt, y, x, size), crop_patch(pred, y, x, size))

    img_p = np.vstack([_label_bar(size, size, (90, 90, 90)), img_p])
    gt_p = np.vstack([_label_bar(size, size, (0, 120, 0)), gt_p])
    ov_p = np.vstack([_label_bar(size, size, (120, 60, 0)), ov_p])
    return np.hstack([img_p, gt_p, ov_p])


def _both(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """overlay_rgb 的 GT 面板：只有 GT 时把预测当作空"""
    return mask, np.zeros_like(mask, dtype=bool)
