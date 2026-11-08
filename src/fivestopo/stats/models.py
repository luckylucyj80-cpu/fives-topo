"""
统计分析主逻辑（任务 C2，SPEC 6.2）

读 results/all_metrics.csv，产出混合效应模型、主对比、结构对比、H1 检验、
成功标准判定、分辨率分析等表格。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from fivestopo.stats.bootstrap import (
    DEFAULT_N_BOOT,
    DEFAULT_SEED,
    bootstrap_mean_ci,
    diff_of_abs_effects_ci,
    holm_adjust,
    wilcoxon_p,
)


# 参与 Holm 校正的指标族（C2 第 4 步：主对比的指标族）
CONTRAST_METRICS = ("cldice", "dice", "b0_err", "b1_err", "bm_err", "ep_diff", "thin_sens")
# 误差类指标：数值越小越好，做「改善方向」时取负号
ERROR_METRICS = frozenset({"b0_err", "b1_err", "bm_err", "ep_diff"})

# 成功标准的默认阈值；必须与 docs/PREREGISTRATION.md 第 5 节保持一致。
# 改预注册时请同时通过 StatsConfig 覆盖这两项，或改这里的默认值。
CLDICE_GAIN_MIN = 0.02
DICE_DROP_MAX = 0.005

# Holm 校正的范围（见 C2 任务书第 4 步）：
#   "global"        —— 指标族 × 全部模型统一校正（任务书默认：7 指标 × 2 模型 = 14 个检验）
#   "within_model"  —— 每个模型内部单独校正（7 个检验）
#   "none"          —— 不校正，只报原始 p
HOLM_SCOPES = ("global", "within_model", "none")

MIXEDLM_FORMULA = (
    "{metric} ~ C(model, Treatment('unet')) * C(loss, Treatment('dice'))"
    " + C(disease, Treatment('N')) + q_illum + q_blur + q_contrast"
)
DISEASE_FORMULA_NO_Q = "{metric} ~ C(disease, Treatment('N')) + C(model, Treatment('unet')) * C(loss, Treatment('dice'))"
DISEASE_FORMULA_Q = DISEASE_FORMULA_NO_Q + " + q_illum + q_blur + q_contrast"


@dataclass
class StatsConfig:
    """主实验筛选条件与统计参数；α/k/RES_MAIN 未定时用 None 表示「不按该字段筛选」"""

    res_main: str | None = None
    alpha: float | None = None
    k: int | None = None
    n_boot: int = DEFAULT_N_BOOT
    seed: int = DEFAULT_SEED
    # 成功标准阈值（与预注册第 5 节对应）
    cldice_gain_min: float = CLDICE_GAIN_MIN
    dice_drop_max: float = DICE_DROP_MAX
    # Holm 校正范围
    holm_scope: str = "global"

    def describe(self) -> str:
        return (f"res_main={self.res_main or '未定(不筛选)'}，alpha={self.alpha if self.alpha is not None else '未定(不筛选)'}，"
                f"k={self.k if self.k is not None else '未定(不筛选)'}，n_boot={self.n_boot}，seed={self.seed}，"
                f"holm={self.holm_scope}，成功标准 clDice≥{self.cldice_gain_min} 且 Dice 下降≤{self.dice_drop_max}")


def load_all_metrics(path) -> pd.DataFrame:
    """读 all_metrics.csv；文件不存在时抛出带说明的异常"""
    import os

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} 不存在。先运行：python scripts/a_collect.py [--include-fake]")
    return pd.read_csv(path)


# 混合效应模型的协变量：在同一 (model, loss, image_id) 内恒定，groupby 时取 first
COVARIATE_COLUMNS = ("disease", "q_illum", "q_blur", "q_contrast", "q_sum")


def aggregate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """按 (model, loss, image_id) 对指标取平均，同时保留协变量（取 first）"""
    metric_cols = [c for c in CONTRAST_METRICS if c in df.columns]
    cov_cols = [c for c in COVARIATE_COLUMNS if c in df.columns]
    agg = {**{c: "mean" for c in metric_cols}, **{c: "first" for c in cov_cols}}
    return df.groupby(["model", "loss", "image_id"], as_index=False).agg(agg)


def select_main(df: pd.DataFrame, cfg: StatsConfig | None = None) -> pd.DataFrame:
    """
    筛选主实验数据：kind=="model"、mode=="patch"，并按 res / alpha / k 过滤（若已定）。
    假数据（is_fake / kind=="fake"）默认排除。

    返回按 (model, loss, image_id) 对 3 个种子取平均后的 df_img，
    并保留 disease / q_* 协变量（混合效应模型需要）。
    """
    cfg = cfg or StatsConfig()
    out = df[df["kind"] == "model"].copy()
    out = out[out["mode"] == "patch"]
    if cfg.res_main is not None:
        out = out[out["res"] == cfg.res_main]
    if cfg.alpha is not None and "alpha" in out.columns:
        out = out[np.isclose(out["alpha"], cfg.alpha)]
    if cfg.k is not None and "k" in out.columns:
        out = out[out["k"] == cfg.k]
    if out.empty:
        return out
    return aggregate_metrics(out)


def seed_variability(df: pd.DataFrame, metrics: tuple[str, ...] | None = None) -> pd.DataFrame:
    """
    每个 run 先对图像求平均，再按 (model, loss) 汇总种子间的均值 ± 标准差。
    用于 C9 的 table1_main.csv；缺列时自动跳过该指标。

    Args:
        df: 只应传真 run（kind=="model"）的表；假 run 混入会污染结果
        metrics: 要统计的指标，默认 CONTRAST_METRICS 中存在的全部

    Returns:
        DataFrame：model, loss, n_seeds, <metric>_mean, <metric>_std ...
    """
    use = tuple(metrics) if metrics is not None else CONTRAST_METRICS
    need = {"model", "loss", "seed"}
    use = tuple(m for m in use if m in df.columns)
    if df.empty or not need.issubset(df.columns) or not use:
        return pd.DataFrame()
    per_run = df.groupby(["model", "loss", "seed"], as_index=False)[list(use)].mean()
    grouped = per_run.groupby(["model", "loss"])
    out = grouped.size().reset_index(name="n_seeds")
    for m in use:
        agg = grouped[m].agg(mean="mean", std="std").reset_index()
        agg = agg.rename(columns={"mean": f"{m}_mean", "std": f"{m}_std"})
        out = out.merge(agg, on=["model", "loss"], how="left")
    return out


def _improvement_sign(metric: str) -> float:
    """误差类指标取负号，使「越大越好」统一"""
    return -1.0 if metric in ERROR_METRICS else 1.0


def fit_mixed(df_img: pd.DataFrame, metric: str, formula: str = MIXEDLM_FORMULA) -> pd.DataFrame:
    """
    拟合一个混合效应模型，返回 term, coef, ci_low, ci_high, p。
    拟合失败（样本不足 / 奇异）时返回空表，不中断整条流水线。
    """
    if df_img.empty or metric not in df_img.columns:
        return pd.DataFrame(columns=["term", "coef", "ci_low", "ci_high", "p"])
    data = df_img.dropna(subset=[metric]).copy()
    if data.empty or data["image_id"].nunique() < 2 or data[metric].nunique() < 2:
        return pd.DataFrame(columns=["term", "coef", "ci_low", "ci_high", "p"])
    try:
        model = smf.mixedlm(formula.format(metric=metric), data=data,
                            groups=data["image_id"]).fit(reml=True)
    except Exception:  # noqa: BLE001  单个指标拟合失败不应中断全部统计
        return pd.DataFrame(columns=["term", "coef", "ci_low", "ci_high", "p"])
    conf = model.conf_int()
    rows = []
    for term in model.params.index:
        lo, hi = conf.loc[term]
        rows.append({"term": term, "coef": float(model.params[term]),
                     "ci_low": float(lo), "ci_high": float(hi),
                     "p": float(model.pvalues[term])})
    return pd.DataFrame(rows)


def paired_diff(df_img: pd.DataFrame, metric: str, model: str,
                loss_a: str = "dice_cldice", loss_b: str = "dice") -> np.ndarray:
    """
    逐图配对差值 loss_a − loss_b（限定某个模型）。按 image_id 对齐，缺一侧的图丢弃。
    """
    a = df_img[(df_img["model"] == model) & (df_img["loss"] == loss_a)].set_index("image_id")[metric]
    b = df_img[(df_img["model"] == model) & (df_img["loss"] == loss_b)].set_index("image_id")[metric]
    common = a.index.intersection(b.index)
    return (a.loc[common] - b.loc[common]).to_numpy(dtype=np.float64)


def structural_diff(df_img: pd.DataFrame, metric: str, loss: str) -> np.ndarray:
    """结构对比：frunet − unet，限定某个损失"""
    a = df_img[(df_img["model"] == "frunet") & (df_img["loss"] == loss)].set_index("image_id")[metric]
    b = df_img[(df_img["model"] == "unet") & (df_img["loss"] == loss)].set_index("image_id")[metric]
    common = a.index.intersection(b.index)
    return (a.loc[common] - b.loc[common]).to_numpy(dtype=np.float64)


def _apply_holm(out: pd.DataFrame, cfg: StatsConfig, group_col: str | None) -> pd.DataFrame:
    """
    按 cfg.holm_scope 对 wilcoxon_p 做 Holm 校正，结果写入 holm_p 列。

    group_col 为 None 时全局校正；否则按该列分组（如按 model 分组）。
    """
    if out.empty:
        out["holm_p"] = []
        return out
    scope = cfg.holm_scope
    if scope not in HOLM_SCOPES:
        raise ValueError(f"holm_scope 应为 {HOLM_SCOPES} 之一，实际为 {scope!r}")
    if scope == "none":
        out["holm_p"] = out["wilcoxon_p"]
        return out
    if scope == "global" or group_col is None:
        out["holm_p"] = holm_adjust(out["wilcoxon_p"].tolist())
        return out
    # within_<group>：每组单独校正，NaN 原样保留
    parts = []
    for _, g in out.groupby(group_col, sort=False):
        g = g.copy()
        g["holm_p"] = holm_adjust(g["wilcoxon_p"].tolist())
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def build_contrasts(df_img: pd.DataFrame, cfg: StatsConfig | None = None) -> pd.DataFrame:
    """
    主对比（每个模型 × 每个指标）：逐图配对差值 dice_cldice − dice，
    bootstrap CI、Wilcoxon p，再按 cfg.holm_scope 做 Holm 校正。

    任务书 C2 第 4 步默认是 global：对 [7 个指标] × [2 个模型] = 14 个检验统一校正。
    也可选 within_model（每模型内 7 个检验）或 none。

    返回列：model, metric, mean_diff, ci_low, ci_high, wilcoxon_p, n, holm_p
    """
    cfg = cfg or StatsConfig()
    rows = []
    for model in sorted(df_img["model"].unique()):
        for metric in CONTRAST_METRICS:
            if metric not in df_img.columns:
                continue
            d = paired_diff(df_img, metric, model)
            mean, lo, hi = bootstrap_mean_ci(d, cfg.n_boot, cfg.seed)
            rows.append({"model": model, "metric": metric, "mean_diff": mean,
                         "ci_low": lo, "ci_high": hi,
                         "wilcoxon_p": wilcoxon_p(d), "n": int(np.isfinite(d).sum())})
    return _apply_holm(pd.DataFrame(rows), cfg, "model")


def build_structural_contrasts(df_img: pd.DataFrame, cfg: StatsConfig | None = None) -> pd.DataFrame:
    """结构对比：frunet − unet，在两种损失下分别做"""
    cfg = cfg or StatsConfig()
    rows = []
    for loss in ("dice", "dice_cldice"):
        for metric in CONTRAST_METRICS:
            if metric not in df_img.columns:
                continue
            d = structural_diff(df_img, metric, loss)
            mean, lo, hi = bootstrap_mean_ci(d, cfg.n_boot, cfg.seed)
            rows.append({"loss": loss, "metric": metric, "mean_diff": mean,
                         "ci_low": lo, "ci_high": hi, "wilcoxon_p": wilcoxon_p(d)})
    # 结构对比在任务书里没有指定指标族范围，默认跟主对比一致：
    # global 时对 2 损失 × 7 指标统一校正；within_model 等价于按 loss 分组校正
    return _apply_holm(pd.DataFrame(rows), cfg, "loss")


def h1_test(df_img: pd.DataFrame, cfg: StatsConfig | None = None) -> dict:
    """
    H1 检验：统一改善方向后，比较「损失效应」与「结构效应」的绝对值。

    按 image_id 透视成 4 个配置列，逐图计算：
      损失效应 = 两个模型上 (dicecl − dice) 的平均；
      结构效应 = 两种损失上 (frunet − unet) 的平均；
    对 |损失效应| − |结构效应| 按图像做 bootstrap CI。
    """
    cfg = cfg or StatsConfig()
    results = {}
    for metric in CONTRAST_METRICS:
        if metric not in df_img.columns:
            continue
        sign = _improvement_sign(metric)
        # 每个 (model, loss, image_id) 取均值后透视
        cell = (df_img.groupby(["model", "loss", "image_id"], as_index=False)[metric]
                .mean())
        pivot = cell.pivot(index="image_id", columns=["model", "loss"], values=metric)

        def col(model: str, loss: str):
            try:
                return pivot[(model, loss)].to_numpy(dtype=np.float64)
            except KeyError:
                return None

        ud, uc = col("unet", "dice"), col("unet", "dice_cldice")
        fd, fc = col("frunet", "dice"), col("frunet", "dice_cldice")
        needed = [ud, uc, fd, fc]
        if any(x is None for x in needed):
            results[metric] = {"loss_effect": math.nan, "struct_effect": math.nan,
                               "diff": math.nan, "ci_low": math.nan, "ci_high": math.nan}
            continue
        # 对齐：透视后各列同索引，直接逐图运算
        loss_eff = sign * 0.5 * ((uc - ud) + (fc - fd))
        struct_eff = sign * 0.5 * ((fd - ud) + (fc - uc))
        mask = np.isfinite(loss_eff) & np.isfinite(struct_eff)
        a, b = loss_eff[mask], struct_eff[mask]
        if a.size == 0:
            results[metric] = {"loss_effect": math.nan, "struct_effect": math.nan,
                               "diff": math.nan, "ci_low": math.nan, "ci_high": math.nan}
            continue
        point, lo, hi = diff_of_abs_effects_ci(a, b, cfg.n_boot, cfg.seed)
        results[metric] = {"loss_effect": float(np.mean(np.abs(a))),
                           "struct_effect": float(np.mean(np.abs(b))),
                           "diff": point, "ci_low": lo, "ci_high": hi, "n": int(a.size)}
    return results


def success_check(contrasts: pd.DataFrame, cfg: StatsConfig | None = None) -> list[dict]:
    """
    按 C1 成功标准逐条判定（每个模型一条）：
      clDice 平均提升 ≥ cldice_gain_min 且 95% CI 下限 > 0，同时 Dice 平均下降 ≤ dice_drop_max。

    阈值默认取预注册第 5 节的 0.02 / 0.005，可通过 StatsConfig 覆盖。
    返回的每一行额外带 thresholds 字段，便于在 success_check.md 里显示实际用的判据。
    """
    cfg = cfg or StatsConfig()
    rows = []
    for model in sorted(contrasts["model"].unique()):
        sub = contrasts[contrasts["model"] == model].set_index("metric")
        cl = sub.loc["cldice"] if "cldice" in sub.index else None
        dice = sub.loc["dice"] if "dice" in sub.index else None
        gain = float(cl["mean_diff"]) if cl is not None else math.nan
        cl_lo = float(cl["ci_low"]) if cl is not None else math.nan
        drop = -float(dice["mean_diff"]) if dice is not None else math.nan  # dice 差值为负表示下降
        ok_gain = bool(np.isfinite(gain) and gain >= cfg.cldice_gain_min and cl_lo > 0)
        ok_dice = bool(np.isfinite(drop) and drop <= cfg.dice_drop_max)
        rows.append({"model": model, "cldice_gain": gain, "cldice_ci_low": cl_lo,
                     "dice_drop": drop, "gain_ok": ok_gain, "dice_ok": ok_dice,
                     "success": ok_gain and ok_dice,
                     "thresholds": f"clDice≥{cfg.cldice_gain_min} 且 Dice下降≤{cfg.dice_drop_max}"})
    return rows


def resolution_analysis(df: pd.DataFrame, cfg: StatsConfig | None = None) -> pd.DataFrame:
    """
    分辨率分析：取 unet × {dice, dice_cldice} × {r512 whole, RES_MAIN patch}。
    用混合模型看 res × loss 交互项；无 res 列或数据不足时返回空表。
    """
    cfg = cfg or StatsConfig()
    if "res" not in df.columns or "mode" not in df.columns:
        return pd.DataFrame()
    sub = df[(df["model"] == "unet") & (df["loss"].isin(["dice", "dice_cldice"]))].copy()
    if sub.empty:
        return pd.DataFrame()
    keep = sub[(sub["res"] == "r512") & (sub["mode"] == "whole")]
    if cfg.res_main is not None:
        keep = pd.concat([keep, sub[(sub["res"] == cfg.res_main) & (sub["mode"] == "patch")]])
    else:
        keep = pd.concat([keep, sub[(sub["res"] != "r512") & (sub["mode"] == "patch")]])
    if keep.empty:
        return pd.DataFrame()
    rows = []
    for metric in ("cldice", "ep_diff", "thin_sens"):
        if metric not in keep.columns:
            continue
        d = keep.dropna(subset=[metric]).copy()
        if d.empty:
            continue
        d["hi_res"] = (d["res"] != "r512").astype(int)
        try:
            m = smf.mixedlm(f"{metric} ~ C(loss, Treatment('dice')) * hi_res",
                            data=d, groups=d["image_id"]).fit(reml=True)
        except Exception:  # noqa: BLE001
            continue
        for term in m.params.index:
            lo, hi = m.conf_int().loc[term]
            rows.append({"metric": metric, "term": term, "coef": float(m.params[term]),
                         "ci_low": float(lo), "ci_high": float(hi), "p": float(m.pvalues[term])})
    return pd.DataFrame(rows)


def disease_quality(df_img: pd.DataFrame, metric: str = "cldice") -> pd.DataFrame:
    """
    C7 疾病/质量拆分：对比加入质量项前后的疾病系数。

    df_img 是 (model, loss, image_id) 粒度，同一张图有 4 行（2 模型 × 2 损失），
    属于重复测量。用混合效应模型以 image_id 为组，避免把同一张图当独立样本
    （OLS 会低估标准误、使 p 值偏小）。分组失败时退回 OLS 并在 model 列标注。
    """
    rows = []
    for label, formula in (("no_quality", DISEASE_FORMULA_NO_Q), ("with_quality", DISEASE_FORMULA_Q)):
        d = df_img.dropna(subset=[metric]).copy()
        if d.empty or metric not in d.columns:
            continue
        fit_kind = label
        try:
            if d["image_id"].nunique() > 1:
                m = smf.mixedlm(formula.format(metric=metric), data=d,
                                groups=d["image_id"]).fit(reml=True)
                fit_kind = f"{label}_mixed"
            else:
                m = smf.ols(formula.format(metric=metric), data=d).fit()
                fit_kind = f"{label}_ols"
        except Exception:  # noqa: BLE001  拟合失败不应中断整条流水线
            continue
        for term in m.params.index:
            if not term.startswith("C(disease"):
                continue
            lo, hi = m.conf_int().loc[term]
            rows.append({"model": fit_kind, "term": term, "coef": float(m.params[term]),
                         "ci_low": float(lo), "ci_high": float(hi), "p": float(m.pvalues[term])})
    return pd.DataFrame(rows)
