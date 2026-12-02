"""
分辨率对照实验汇总表（任务 A12 / T15）

从 results/all_metrics.csv 提取 unet 在 r512 整图与高分辨率 patch 下的四组实验
（{r512 whole, RES_MAIN patch} × {dice, dice_cldice}），计算每个指标的跨种子均值 ± 标准差，
并结合 results/qc/downsample_topology.csv 给出 GT 降采样断裂参考。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fivestopo.common import paths

SUMMARY_METRICS = ("dice", "cldice", "thin_sens", "b0_err", "b1_err", "bm_err", "ep_diff")
PCT_METRICS = frozenset({"dice", "cldice", "thin_sens"})


def resolution_table_path() -> Path:
    """results/qc/resolution_comparison.csv"""
    return paths.results_root() / "qc" / "resolution_comparison.csv"


def downsample_topology_path() -> Path:
    """results/qc/downsample_topology.csv（A4 生成）"""
    return paths.results_root() / "qc" / "downsample_topology.csv"


def build_resolution_table(df: pd.DataFrame, res_main: str = "r2048") -> pd.DataFrame:
    """
    从 all_metrics DataFrame 汇总 unet 的分辨率 × 损失对比表。

    Args:
        df: all_metrics.csv 读入的表（SPEC 5.3 列名）
        res_main: 主实验高分辨率名称，默认 "r2048"

    Returns:
        pd.DataFrame: 每行对应一个 (res, mode, loss) 组合，含 n_seeds 及各指标的 _mean / _sd 列
    """
    if df.empty:
        return pd.DataFrame()
    sub = df[
        (df["kind"] == "model")
        & (df["model"] == "unet")
        & (df["loss"].isin(["dice", "dice_cldice"]))
    ].copy()
    cond_low = (sub["res"] == "r512") & (sub["mode"] == "whole")
    cond_high = (sub["res"] == res_main) & (sub["mode"] == "patch")
    sub = sub[cond_low | cond_high].copy()
    if sub.empty:
        return pd.DataFrame()

    avail_metrics = [m for m in SUMMARY_METRICS if m in sub.columns]
    # 先对每个 run（种子）内部求全部测试图像的平均
    per_run = (
        sub.groupby(["res", "mode", "loss", "alpha", "k", "seed", "run_id"], as_index=False, dropna=False)[avail_metrics]
        .mean()
    )

    order = [("r512", "whole", "dice"), ("r512", "whole", "dice_cldice"),
             (res_main, "patch", "dice"), (res_main, "patch", "dice_cldice")]
    rows: list[dict] = []
    for res, mode, loss in order:
        grp = per_run[(per_run["res"] == res) & (per_run["mode"] == mode) & (per_run["loss"] == loss)]
        if grp.empty:
            continue
        row: dict = {
            "res": res,
            "mode": mode,
            "model": "unet",
            "loss": loss,
            "alpha": float(grp["alpha"].iloc[0]),
            "k": int(grp["k"].iloc[0]),
            "n_seeds": int(len(grp)),
        }
        for m in avail_metrics:
            vals = grp[m].dropna().to_numpy(dtype=float)
            row[f"{m}_mean"] = float(np.mean(vals)) if vals.size else float("nan")
            row[f"{m}_sd"] = float(np.std(vals, ddof=1)) if vals.size > 1 else (0.0 if vals.size == 1 else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_gt_downsample(df_ds: pd.DataFrame) -> pd.DataFrame:
    """
    汇总 downsample_topology.csv 中各分辨率下 GT 的连通域数 b0 与骨架端点数 ep。

    Args:
        df_ds: downsample_topology.csv 读入的表（列：image_id, res, b0, ep）

    Returns:
        pd.DataFrame: 列为 res, n_images, b0_mean, b0_median, ep_mean, ep_median
    """
    if df_ds.empty:
        return pd.DataFrame()
    rows = []
    for res in ("r2048", "r1024", "r512"):
        g = df_ds[df_ds["res"] == res]
        if g.empty:
            continue
        rows.append({
            "res": res,
            "n_images": int(len(g)),
            "b0_mean": float(g["b0"].mean()),
            "b0_median": float(g["b0"].median()),
            "ep_mean": float(g["ep"].mean()),
            "ep_median": float(g["ep"].median()),
        })
    return pd.DataFrame(rows)


def _fmt_ms(mean: float, sd: float, as_pct: bool) -> str:
    if np.isnan(mean):
        return "缺失"
    scale = 100.0 if as_pct else 1.0
    if np.isnan(sd):
        return f"{mean * scale:.2f}"
    return f"{mean * scale:.2f} ± {sd * scale:.3f}"


def format_report(table: pd.DataFrame, gt_summary: pd.DataFrame | None = None) -> str:
    """生成可直接打印和发到群里的分辨率 × 损失对比文本"""
    if table.empty:
        return "当前 all_metrics.csv 中还没有可对比的 unet 分辨率实验结果。"
    lines = ["=== U-Net 分辨率 × 损失对照表（测试集 200 张，均值 ± 种子间标准差） ==="]
    header = (f"{'设置':22s} | {'种子':4s} | {'clDice (%)':15s} | {'thin_sens (%)':15s} | "
              f"{'ep_diff':15s} | {'Dice (%)':15s} | {'b0_err':15s} | {'bm_err':15s}")
    lines.append(header)
    lines.append("-" * len(header))
    for _, r in table.iterrows():
        label = f"{r['res']} {r['mode']} + {r['loss']}"
        lines.append(
            f"{label:22s} | {int(r['n_seeds']):4d} | "
            f"{_fmt_ms(r.get('cldice_mean', np.nan), r.get('cldice_sd', np.nan), True):15s} | "
            f"{_fmt_ms(r.get('thin_sens_mean', np.nan), r.get('thin_sens_sd', np.nan), True):15s} | "
            f"{_fmt_ms(r.get('ep_diff_mean', np.nan), r.get('ep_diff_sd', np.nan), False):15s} | "
            f"{_fmt_ms(r.get('dice_mean', np.nan), r.get('dice_sd', np.nan), True):15s} | "
            f"{_fmt_ms(r.get('b0_err_mean', np.nan), r.get('b0_err_sd', np.nan), False):15s} | "
            f"{_fmt_ms(r.get('bm_err_mean', np.nan), r.get('bm_err_sd', np.nan), False):15s}"
        )

    # 计算同一分辨率下的 (dice_cldice - dice) 差值
    lines.append("")
    lines.append("--- 各分辨率下拓扑损失收益（dice_cldice − dice） ---")
    for res in table["res"].unique():
        sub = table[table["res"] == res].set_index("loss")
        if {"dice", "dice_cldice"} <= set(sub.index):
            d_cl = (sub.loc["dice_cldice", "cldice_mean"] - sub.loc["dice", "cldice_mean"]) * 100.0
            d_th = (sub.loc["dice_cldice", "thin_sens_mean"] - sub.loc["dice", "thin_sens_mean"]) * 100.0
            d_ep = sub.loc["dice_cldice", "ep_diff_mean"] - sub.loc["dice", "ep_diff_mean"]
            d_di = (sub.loc["dice_cldice", "dice_mean"] - sub.loc["dice", "dice_mean"]) * 100.0
            lines.append(
                f"  {res:6s}: ΔclDice = {d_cl:+.2f}pp, Δthin_sens = {d_th:+.2f}pp, "
                f"Δep_diff = {d_ep:+.2f}, ΔDice = {d_di:+.2f}pp"
            )

    if gt_summary is not None and not gt_summary.empty:
        lines.append("")
        lines.append("--- 对照参考：GT 自身降采样拓扑变化（A4 downsample_topology.csv） ---")
        for _, r in gt_summary.iterrows():
            lines.append(
                f"  {r['res']:6s} ({int(r['n_images'])} 张): GT 连通域 b0 均值 {r['b0_mean']:.2f} / 中位数 {r['b0_median']:.1f}；"
                f"骨架端点 ep 均值 {r['ep_mean']:.1f} / 中位数 {r['ep_median']:.1f}"
            )
    return "\n".join(lines)
