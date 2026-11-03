"""
拓扑基础函数（任务 A8，SPEC 5.1）
骨架、骨架上的血管半径、Betti-0（连通域数）、Betti-1（环数）、骨架端点数、Betti matching 误差
约定：前景（血管）用 8 邻域，背景用 4 邻域
"""
import importlib.util
import logging
import math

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


_log = logging.getLogger(__name__)


def betti_matching_available() -> bool:
    """是否装了 nstucki/Betti-Matching-3D 的 Python 包 betti_matching"""
    return importlib.util.find_spec("betti_matching") is not None


def betti_matching_error(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Betti matching 误差（0 维 + 1 维）：二值图上，匹配上的特征代价为 0，
    误差 = 两张图中未匹配的特征个数之和（Stucki et al. 2023）

    依赖 github.com/nstucki/Betti-Matching-3D 的 betti_matching 包。
    Windows 上通常装不上，此时返回 nan，不影响其他指标；在 Linux 服务器上计算。
    注意：下面的调用方式（函数名、结果字段名、输入是否要取反）是占位写法，尚未对照该库的文档和
    装好库的机器验证。第一次在服务器上使用前，必须先读库的 README，并用 tests/test_eval_metrics.py
    里的合成图核对（完整横线与自身比较为 0，切断一处为 2，圆环与横线比较为 1）

    Args:
        pred, gt: bool [H, W]

    Returns:
        float：失败时为 nan
    """
    if not betti_matching_available():
        return math.nan
    try:
        import betti_matching  # noqa: PLC0415

        a = np.ascontiguousarray(pred.astype(np.float64))
        b = np.ascontiguousarray(gt.astype(np.float64))
        res = betti_matching.compute_matching(a, b)
        res = res[0] if isinstance(res, (list, tuple)) else res
        n1 = sum(len(x) for x in res.input1_unmatched_birth_coordinates)
        n2 = sum(len(x) for x in res.input2_unmatched_birth_coordinates)
        return float(n1 + n2)
    except Exception as e:  # noqa: BLE001  第三方库任何错误都不能中断整个评估
        _log.warning("Betti matching 计算失败，返回 nan：%s", e)
        return math.nan
