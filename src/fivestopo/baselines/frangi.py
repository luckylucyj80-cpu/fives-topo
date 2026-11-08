"""
Frangi 传统基线（任务 C4，SPEC 4.3 / TASKS_C C4）

输入为 A 预处理好的 r2048 灰度图（绿通道 + CLAHE，血管是暗的），
输出符合 SPEC 4.3 的「概率图」：响应除以 FOV 内 99.5 分位数，裁剪到 [0,1]，FOV 外置 0。
"""
from __future__ import annotations

import numpy as np
from skimage.filters import frangi

DEFAULT_SIGMAS = tuple(range(1, 9))
# SPEC 4.3：阈值网格 0.05–0.95、步长 0.05
THRESHOLD_GRID = tuple(round(0.05 * i, 6) for i in range(1, 20))


def frangi_response(image: np.ndarray, fov: np.ndarray,
                    sigmas=DEFAULT_SIGMAS) -> np.ndarray:
    """
    单张图的 Frangi 概率图。

    Args:
        image: uint8 [H, W]，A 预处理后的 r2048 灰度图（血管为暗）
        fov: bool [H, W]，视野掩码
        sigmas: Frangi 尺度序列

    Returns:
        np.ndarray: float32 [H, W]，取值 [0, 1]，FOV 外为 0；
                    FOV 内 99.5 分位数 ≤ 0 时返回全 0
    """
    fov = fov.astype(bool)
    resp = frangi(image.astype(np.float32), sigmas=sigmas, black_ridges=True)
    inside = resp[fov]
    denom = float(np.percentile(inside, 99.5)) if inside.size else 0.0
    if not np.isfinite(denom) or denom <= 0:
        return np.zeros(resp.shape, dtype=np.float32)
    prob = np.clip(resp / denom, 0.0, 1.0).astype(np.float32)
    prob[~fov] = 0.0
    return prob


def dice_curve(prob: np.ndarray, gt: np.ndarray, fov: np.ndarray,
               grid=THRESHOLD_GRID) -> list[float]:
    """
    一张概率图在阈值网格上的 Dice 曲线（用于验证集选阈值）。

    Args:
        prob: float32 [H, W]，取值 [0, 1]
        gt: bool [H, W] 标注
        fov: bool [H, W]
        grid: 阈值网格

    Returns:
        list[float]：与 grid 等长的 Dice 值
    """
    from fivestopo.eval import metrics  # 局部导入：避免模块导入时的循环依赖

    f = fov.astype(bool)
    g = gt.astype(bool) & f
    return [metrics.dice(metrics.binarize(prob, float(t), f), g) for t in grid]
