"""
后处理对照基线（任务 C5，SPEC 4.2 / 4.3 / TASKS_C C5）

研究问题：**不改损失、只做形态学闭运算，能否达到 clDice 的连通性收益？**

做法
----
对主实验 `unet + dice` 每个种子的概率图，用该 run 自己的阈值二值化后，
做半径 r 的圆盘闭运算（先膨胀后腐蚀，填补细血管上的断口），
再把结果存成新的 run 目录 `close_r{r}_from_<源run_id>`，交给 A 的评估脚本。

两条口径（与 AGENTS.md 第 3 条「测试集只用于最终评估」一致）
------------------------------------------------------------
1. 半径 r 只在**验证集**上选：判据为 val clDice 最高，并列取较小的 r。
2. 概率图按 SPEC 4.3 存 0/255，`threshold.json` 记为 0.5 + `criterion="fixed"`，
   因为闭运算的输出本身就是二值图，不再有可调阈值。
"""
from __future__ import annotations

import numpy as np
from skimage.morphology import binary_closing, disk

# TASKS_C C5 规定的候选半径
RADIUS_CANDIDATES = (1, 2, 3, 4, 5)
# 存盘时二值图 → 0/255 概率图用的固定阈值（见模块说明第 2 条）
FIXED_THRESHOLD = 0.5


def closing_radius(mask: np.ndarray, radius: int, fov: np.ndarray) -> np.ndarray:
    """
    圆盘闭运算：先膨胀 radius 像素再腐蚀同样距离，断口小于约 2×radius 的地方会被连上。

    Args:
        mask: bool [H, W]，已二值化的预测
        radius: 圆盘半径（像素）；0 表示不做任何操作
        fov: bool [H, W]，视野；闭运算后 FOV 外一律置 False

    Returns:
        np.ndarray: bool [H, W]
    """
    m = mask.astype(bool)
    if radius <= 0:
        return m & fov.astype(bool)
    # binary_closing 默认把图像外部当作「前景外」，边界处理方式与血管贴边情形相符
    out = binary_closing(m, disk(radius))
    return out & fov.astype(bool)


def close_prob(prob: np.ndarray, threshold: float, radius: int, fov: np.ndarray) -> np.ndarray:
    """
    概率图 → 二值化 → 闭运算 → 回到 0/1 概率图（供 io.write_prob 存成 0/255）

    Args:
        prob: float32 [H, W]，取值 [0, 1]
        threshold: 源 run 在验证集上选出的阈值
        radius: 闭运算半径
        fov: bool [H, W]

    Returns:
        np.ndarray: float32 [H, W]，取值只有 0.0 和 1.0
    """
    from fivestopo.eval import metrics  # 局部导入：与 frangi.py 保持一致的写法

    binary = metrics.binarize(prob, threshold, fov)
    closed = closing_radius(binary, radius, fov)
    return closed.astype(np.float32)


def postproc_run_id(radius: int, source_run_id: str) -> str:
    """SPEC 4.2：基线和假数据的 run_id 为 `close_r{radius}_from_<源run_id>`"""
    return f"close_r{radius}_from_{source_run_id}"


def select_radius(scores: dict[int, float]) -> int:
    """
    按验证集 clDice 选半径：最大者，并列取较小的 r（TASKS_C C5 第 2 条）

    Args:
        scores: {radius: val 平均 clDice}；非有限值（nan）不参与比较

    Returns:
        int: 选中的半径；全部为 nan 时返回最小的候选半径
    """
    valid = {r: s for r, s in scores.items() if np.isfinite(s)}
    if not valid:
        return min(scores) if scores else min(RADIUS_CANDIDATES)
    best = max(valid.values())
    # 并列时取较小半径
    return min(r for r, s in valid.items() if s == best)
