"""
血管参数（任务 C3，SPEC 6.1）

从二值血管掩码计算分形维数、血管密度、分支点数、端点数、弯曲度。
骨架和端点一律复用 A 的 fivestopo.eval.topology，不重写。
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from fivestopo.eval import topology as topo

DEFAULT_SIZES = (2, 4, 8, 16, 32, 64, 128, 256)
VASCULAR_COLUMNS = ("fd", "density", "n_branch", "n_end", "tortuosity")


def fractal_dimension(mask: np.ndarray, fov: np.ndarray,
                      sizes: tuple[int, ...] = DEFAULT_SIZES) -> float:
    """
    盒计数分形维数：对 FOV 内的前景用边长 s 的方格计数非空方格数 N(s)，
    对 log N 与 log(1/s) 做线性拟合，斜率即 fd。

    Args:
        mask: bool [H, W]，血管前景
        fov: bool [H, W]，视野（只统计 FOV 内）
        sizes: 方格边长序列

    Returns:
        float：拟合斜率；有效点数 < 2 或前景为空时返回 nan
    """
    m = mask.astype(bool) & fov.astype(bool)
    if not m.any() or len(sizes) < 2:
        return math.nan
    xs, ys = [], []
    for s in sizes:
        if s < 1:
            continue
        # 用最大值池化数出每个 s×s 块内是否有前景；末尾不足一块的补零
        h, w = m.shape
        ph = ((h + s - 1) // s) * s
        pw = ((w + s - 1) // s) * s
        padded = np.zeros((ph, pw), dtype=bool)
        padded[:h, :w] = m
        blocks = padded.reshape(ph // s, s, pw // s, s).any(axis=(1, 3))
        n = int(blocks.sum())
        if n > 0:
            xs.append(math.log(1.0 / s))
            ys.append(math.log(n))
    if len(xs) < 2:
        return math.nan
    # 闭式最小二乘斜率：只需斜率，避免走 np.polyfit 的 LAPACK 路径
    # （与 skimage.filters.frangi 等原生扩展同进程时更稳健，数学上与一次拟合等价）
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    a0, b0 = a.mean(), b.mean()
    denom = float(np.dot(a - a0, a - a0))
    if denom == 0:
        return math.nan
    return float(np.dot(a - a0, b - b0) / denom)


def vessel_density(mask: np.ndarray, fov: np.ndarray) -> float:
    """
    血管密度 = |P ∩ F| / |F|

    Args:
        mask: bool [H, W]
        fov: bool [H, W]

    Returns:
        float；FOV 为空时返回 nan
    """
    f = fov.astype(bool)
    den = int(f.sum())
    if den == 0:
        return math.nan
    return float(int((mask.astype(bool) & f).sum()) / den)


def branch_points(skel: np.ndarray) -> int:
    """
    分支点数：骨架中 8 邻域邻居数 ≥ 3 的像素，按 8 邻域合并成团后的团数

    Args:
        skel: bool [H, W]

    Returns:
        int：团数；没有分支点时 0
    """
    s = skel.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbors = ndimage.convolve(s, kernel, mode="constant", cval=0) - s
    hot = (s == 1) & (neighbors >= 3)
    if not hot.any():
        return 0
    _, n = ndimage.label(hot, structure=np.ones((3, 3), dtype=np.uint8))
    return int(n)


def tortuosity(skel: np.ndarray, min_len: int = 20, use_skan: bool = False) -> float:
    """
    弯曲度（SPEC 6.1 标为「可选」，没做时返回 nan）。

    Args:
        skel: bool [H, W]
        min_len: 最短分支长度（像素）
        use_skan: 是否用 skan 计算。默认 False —— skan 依赖的原生扩展在本项目
                  的 pytest 环境中与 torch/MKL 冲突，SPEC 6.1 允许不做此项（填空）。
                  需要弯曲度时，在独立进程里设 use_skan=True。

    Returns:
        float：平均弯曲度；未启用 skan、库不可用或没有合格分支时返回 nan
    """
    if not use_skan:
        return math.nan
    try:
        from skan import Skeleton, summarize  # noqa: PLC0415
    except ImportError:
        return math.nan
    if not skel.astype(bool).any():
        return math.nan
    try:
        skeleton = Skeleton(skel.astype(bool))
        # separator="_" 固定为下划线列名，避免 0.12 的弃用警告并兼容 0.13+
        table = summarize(skeleton, separator="_")
        path = table["branch_distance"].to_numpy()
        straight = table["euclidean_distance"].to_numpy()
        keep = (path > min_len) & (straight > 0)
        if not keep.any():
            return math.nan
        return float(np.mean(path[keep] / straight[keep]))
    except Exception:  # noqa: BLE001  第三方库数据异常不应中断整个参数计算
        return math.nan


def vascular_params(mask: np.ndarray, fov: np.ndarray) -> dict:
    """
    一张图的全部血管参数（SPEC 6.1）

    Args:
        mask: bool [H, W]，二值血管掩码（预测须已用阈值二值化）
        fov: bool [H, W]

    Returns:
        dict：键 fd, density, n_branch, n_end, tortuosity；键顺序与 VASCULAR_COLUMNS 一致
    """
    m = mask.astype(bool) & fov.astype(bool)
    skel = topo.skeleton(m)
    return {
        "fd": fractal_dimension(m, fov),
        "density": vessel_density(m, fov),
        "n_branch": branch_points(skel),
        "n_end": topo.endpoints(skel),
        "tortuosity": tortuosity(skel),
    }
