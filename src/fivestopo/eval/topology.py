"""
拓扑基础函数（任务 A8 的一部分，SPEC 5.1）
骨架、骨架上的血管半径、Betti-0（连通域数）、Betti-1（环数）、骨架端点数
约定：前景（血管）用 8 邻域，背景用 4 邻域
"""
import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

_NEIGHBOR_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)


def skeleton(mask: np.ndarray) -> np.ndarray:
    """
    二值掩码的骨架

    Args:
        mask: bool [H, W]

    Returns:
        np.ndarray: bool [H, W]
    """
    return skeletonize(mask.astype(bool))


def skeleton_radius(gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    骨架及骨架上的血管半径（GT 的欧氏距离变换在骨架像素上的取值）

    Args:
        gt: bool [H, W]

    Returns:
        tuple[np.ndarray, np.ndarray]: (skel bool [H, W], radius float32 [H, W]，非骨架处为 0)
    """
    gt = gt.astype(bool)
    skel = skeleton(gt)
    dist = ndimage.distance_transform_edt(gt).astype(np.float32)
    return skel, np.where(skel, dist, 0).astype(np.float32)


def betti0(mask: np.ndarray) -> int:
    """前景 8 邻域连通域个数"""
    n, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return int(n - 1)


def betti1(mask: np.ndarray) -> int:
    """
    环的个数：对整张图的背景（~mask）求 4 邻域连通域个数再减 1
    （外部背景算一个，其余每个被前景围住的背景区域对应一个环）
    """
    n, _ = cv2.connectedComponents((~mask.astype(bool)).astype(np.uint8), connectivity=4)
    return int(max(n - 1 - 1, 0))


def endpoints(skel: np.ndarray) -> int:
    """
    骨架端点数：骨架像素中 8 邻域恰有 1 个骨架邻居的点

    Args:
        skel: bool [H, W] 骨架

    Returns:
        int
    """
    s = skel.astype(np.uint8)
    neighbors = cv2.filter2D(s, -1, _NEIGHBOR_KERNEL, borderType=cv2.BORDER_CONSTANT)
    return int(((s == 1) & (neighbors == 1)).sum())
