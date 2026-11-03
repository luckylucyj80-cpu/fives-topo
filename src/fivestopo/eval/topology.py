"""
拓扑基础函数（任务 A8，SPEC 5.1）
骨架、骨架上的血管半径、Betti-0（连通域数）、Betti-1（环数）、骨架端点数、填小孔、Betti matching 误差
约定：前景（血管）用 8 邻域，背景用 4 邻域
"""
import importlib.util
import logging
import math

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

HOLE_FILL_PX = 10   # SPEC 5.1：计算 b1、bm_err 前填掉面积小于该值的孔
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



def fill_small_holes(mask: np.ndarray, max_area: int = HOLE_FILL_PX) -> np.ndarray:
    """
    填上面积 < max_area 的孔（孔 = 不与图像外部相连的 4 邻域背景连通域）。SPEC 5.1 计算 b1、bm_err 前使用

    Args:
        mask: bool [H, W]
        max_area: 面积上限（不含）

    Returns:
        np.ndarray: bool [H, W]
    """
    mask = mask.astype(bool)
    padded = np.pad(~mask, 1, constant_values=True).astype(np.uint8)  # 补一圈背景，外部背景连成一块
    n, labels, stats, _ = cv2.connectedComponentsWithStats(padded, connectivity=4)
    outer = labels[0, 0]
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < max_area)
    small = small[(small != 0) & (small != outer)]
    if small.size == 0:
        return mask
    return mask | np.isin(labels[1:-1, 1:-1], small)


_log = logging.getLogger(__name__)


def betti_matching_available() -> bool:
    """是否装了 nstucki/Betti-Matching-3D 编译出的 Python 模块 betti_matching"""
    return importlib.util.find_spec("betti_matching") is not None


def betti_matching_error(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Betti matching 误差（0 维 + 1 维，Stucki et al.）：两张图中没有空间对应特征的连通域和环的总数。
    二值图上匹配上的特征代价为 0，每个未匹配特征代价为 1

    实现（2026-11-03 用合成图核对过，见 tests/test_eval_metrics.py）：
    - 直接传入前景 = 1、背景 = 0 的 float64 数组，四周补一圈 0。库按下水平集过滤、像素为顶点（背景先出现，
      背景 4 邻域），于是 0 维特征对应前景的环、1 维特征对应前景的连通域（前景 8 邻域），与 betti0、betti1 一致
    - 补边保证碰到图像边缘的血管也算一个封闭的"洞"；外部背景是本质类，不计入
    - 调用方应先对 pred、gt 做 fill_small_holes（compute_all 里已做）

    Args:
        pred, gt: bool [H, W]

    Returns:
        float：未安装库或出错时为 nan
    """
    if not betti_matching_available():
        return math.nan
    try:
        import betti_matching  # noqa: PLC0415

        a = np.ascontiguousarray(np.pad(pred.astype(bool), 1), dtype=np.float64)
        b = np.ascontiguousarray(np.pad(gt.astype(bool), 1), dtype=np.float64)
        res = betti_matching.compute_matching(a, b)
        return float(np.sum(res.num_unmatched_input1) + np.sum(res.num_unmatched_input2))
    except Exception as e:  # noqa: BLE001  第三方库任何错误都不能中断整个评估
        _log.warning("Betti matching 计算失败，返回 nan：%s", e)
        return math.nan
