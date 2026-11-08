"""
统计推断基础（任务 C2）

提供：按图像有放回 bootstrap 的置信区间、Wilcoxon 符号秩检验、Holm 校正、
以及「两个效应绝对值之差」的 bootstrap CI（H1 检验用）。
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

DEFAULT_N_BOOT = 1000
DEFAULT_SEED = 2024
DEFAULT_ALPHA = 0.05


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = DEFAULT_N_BOOT,
                      seed: int = DEFAULT_SEED, alpha: float = DEFAULT_ALPHA) -> tuple[float, float, float]:
    """
    对一维样本按图像有放回重抽样，返回 (均值, CI 下限, CI 上限)。

    Args:
        values: 一维数组（通常是逐图配对差值）
        n_boot: 重抽样次数
        seed: 随机种子
        alpha: 双侧 CI 的显著性水平（0.05 → 2.5%/97.5% 分位）

    Returns:
        tuple[float, float, float]：(mean, ci_low, ci_high)；样本为空时全为 nan
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def wilcoxon_p(diffs: np.ndarray) -> float:
    """
    配对差值的 Wilcoxon 符号秩检验（双侧）。

    Args:
        diffs: 一维配对差值

    Returns:
        float：p 值；差值全为 0 或样本不足时返回 nan
    """
    x = np.asarray(diffs, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 2 or not np.any(x != 0):
        return math.nan
    try:
        return float(stats.wilcoxon(x, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return math.nan


def holm_adjust(pvals: list[float]) -> list[float]:
    """
    Holm 校正。nan 原样保留，其余 p 值统一校正。

    Args:
        pvals: 原始 p 值列表

    Returns:
        list[float]：校正后的 p 值（与输入等长、顺序一致）
    """
    arr = np.asarray(pvals, dtype=np.float64)
    valid = np.isfinite(arr)
    out = np.full(arr.shape, math.nan)
    if valid.any():
        out[valid] = multipletests(arr[valid], method="holm")[1]
    return [float(v) for v in out]


def diff_of_abs_effects_ci(effect_a: np.ndarray, effect_b: np.ndarray,
                           n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                           alpha: float = DEFAULT_ALPHA) -> tuple[float, float, float]:
    """
    H1 检验：对 |效应A| − |效应B| 做 bootstrap CI。

    两组效应按同一批图像配对（数组等长、同顺序），重抽样时同步取相同的索引，
    保持配对关系。

    Args:
        effect_a: 效应 A 的逐图值（如损失效应）
        effect_b: 效应 B 的逐图值（如结构效应）
        n_boot, seed, alpha: 与 bootstrap_mean_ci 相同

    Returns:
        tuple[float, float, float]：(点估计, CI 下限, CI 上限)
    """
    a = np.asarray(effect_a, dtype=np.float64)
    b = np.asarray(effect_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size == 0:
        return math.nan, math.nan, math.nan
    point = float(np.mean(np.abs(a)) - np.mean(np.abs(b)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    stat = np.abs(a[idx]).mean(axis=1) - np.abs(b[idx]).mean(axis=1)
    lo, hi = np.quantile(stat, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)
