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
    """主实验筛选条件与统计参数；α/k/RES_MAIN 未定时用 None 表示「不按该字段筛选」

    k / alpha 支持三种写法（B8 选定的值可以是两个模型各不同，见 2026-11-27 SPEC 变更）：
        None            —— 不按该字段筛选
        13              —— 标量，所有模型都用这个值
        {13, 11}        —— 集合/可迭代，任一命中即保留（unet k=11、frunet k=13）
        {"unet": 11}    —— 按模型映射；未列出的模型不限制该字段
    """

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
# 分组键里没有、但下游分析（如 resolution_analysis）要用的列：同一 (model, loss, image_id) 内恒定
PASSTHROUGH_COLUMNS = ("res", "mode", "alpha", "k", "seed")


def aggregate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    按 (model, loss, image_id) 对指标取平均，同时保留协变量与 res/mode（取 first）

    分组键必须包含 res 和 mode：r512_whole 与 r2048_patch 用的是**同一个 model/loss
    名称和同一批 image_id**，只按 (model, loss, image_id) 分组会把两组压成一组
    （取 first 时保留先出现的那个），分辨率对比就只剩一半数据——
    resolution_analysis() 因此静默返回空表，resolution.csv 一直是空文件。

    res/mode 在同一个 (model, loss, image_id) 内恒定，加进分组键不会拆散主实验的种子聚合。
    """
    metric_cols = [c for c in CONTRAST_METRICS if c in df.columns]
    passthrough = [c for c in COVARIATE_COLUMNS + PASSTHROUGH_COLUMNS if c in df.columns]
    # 分组键：model/loss/image_id 加上 res、mode（若存在）
    keys = ["model", "loss", "image_id"]
    keys += [c for c in ("res", "mode") if c in df.columns]
    agg = {**{c: "mean" for c in metric_cols},
           **{c: "first" for c in passthrough if c not in keys}}
    return df.groupby(keys, as_index=False).agg(agg)


ALPHA_K_FREE_LOSSES = frozenset({"dice"})   # 这些损失不吃 α/k，筛选时必须保留（配对对比的基线臂）


def _filter_by_spec(out: pd.DataFrame, column: str, spec) -> pd.DataFrame:
    """
    按一个字段筛选，支持标量 / 集合 / 按模型映射三种写法。

    B8 在 2026-11-27 定下的 α 与 k 是**按模型不同**的（unet α=0.3 k=11，frunet α=0.3 k=13），
    旧的标量比较 (`out["k"] == cfg.k`) 只能留下一个模型，会把另一半主实验悄悄丢掉。

    只作用于 loss 不是 dice 的行（见 select_main）：α、k 是 clDice 损失的超参数，
    Dice 基线臂的 α=0、k=0，不该被 α/k 条件筛掉。

    Args:
        out: 待筛选的表
        column: "k" 或 "alpha"
        spec: None 不筛选；标量；可迭代集合；或 {model: value} 映射

    Returns:
        DataFrame: 筛选后的表
    """
    if spec is None or column not in out.columns:
        return out
    if isinstance(spec, dict):
        # 按模型映射：每个模型用各自的取值，未列出的模型不做限制
        keep = pd.Series(False, index=out.index)
        blocked = pd.Series(False, index=out.index)
        for model, value in spec.items():
            if value is None:
                continue
            sel = out["model"] == model
            blocked |= sel
            keep |= sel & np.isclose(out[column].astype(float), float(value))
        if not keep.any():
            return out
        return out[keep | ~blocked]
    if isinstance(spec, (set, frozenset, list, tuple)):
        if not len(spec):
            return out
        return out[np.isclose(out[column].astype(float).to_numpy()[:, None],
                              np.asarray(sorted(spec), dtype=float)[None, :]).any(axis=1)]
    return out[np.isclose(out[column].astype(float), float(spec))]


def select_main(df: pd.DataFrame, cfg: StatsConfig | None = None) -> pd.DataFrame:
    """
    筛选主实验数据：kind=="model"、mode=="patch"，并按 res / alpha / k 过滤（若已定）。
    假数据（is_fake / kind=="fake"）默认排除。

    α 和 k 支持按模型给不同值（见 StatsConfig 的说明）：B8 定的是 unet α=0.3/k=11、
    frunet α=0.3/k=13，用标量会把其中一个模型筛掉。

    **α / k 只作用于 clDice 臂**：Dice 基线臂的 α=0、k=0，是配对对比 `dice_cldice − dice`
    的参照，必须始终保留。否则 C7 的主对比会因为缺少基线而全变 NaN。

    返回按 (model, loss, image_id) 对 3 个种子取平均后的 df_img，
    并保留 disease / q_* 协变量（混合效应模型需要）。
    """
    cfg = cfg or StatsConfig()
    out = df[df["kind"] == "model"].copy()
    out = out[out["mode"] == "patch"]
    if cfg.res_main is not None:
        out = out[out["res"] == cfg.res_main]
    if out.empty:
        return out
    # 把「吃 α/k 的臂」和「不吃的基线臂」分开筛，最后拼回去
    if "loss" in out.columns:
        free = out["loss"].isin(ALPHA_K_FREE_LOSSES)
    else:
        free = pd.Series(False, index=out.index)
    tuned = _filter_by_spec(out[~free], "alpha", cfg.alpha)
    tuned = _filter_by_spec(tuned, "k", cfg.k)
    out = pd.concat([out[free], tuned]).sort_index()
    if out.empty:
        return out
    return aggregate_metrics(out)


def seed_variability(df: pd.DataFrame, metrics: tuple[str, ...] | None = None) -> pd.DataFrame:
    """
    每个 run 先对图像求平均，再按 (model, loss[, res, mode]) 汇总种子间的均值 ± 标准差。
    用于 C9 的 table1_main.csv；缺列时自动跳过该指标。

    **分组键必须带上 res 和 mode**：r512_whole 与 r2048_patch 的 (model, loss, seed)
    完全相同，只按这三列分组会把两组压成一组求平均，导致 table1 里 U-Net + Dice
    的 Dice 从 0.8955 变成 0.8898（混入了 r512 的低分）。

    Args:
        df: 只应传真 run（kind=="model"）的表；假 run 混入会污染结果
        metrics: 要统计的指标，默认 CONTRAST_METRICS 中存在的全部

    Returns:
        DataFrame：model, loss[, res, mode], n_seeds, <metric>_mean, <metric>_std ...
    """
    use = tuple(metrics) if metrics is not None else CONTRAST_METRICS
    need = {"model", "loss", "seed"}
    use = tuple(m for m in use if m in df.columns)
    if df.empty or not need.issubset(df.columns) or not use:
        return pd.DataFrame()
    # 分组键：model/loss/seed 加上 res、mode（若存在）
    run_keys = ["model", "loss", "seed"]
    extra = [c for c in ("res", "mode") if c in df.columns]
    per_run = df.groupby(run_keys + extra, as_index=False)[list(use)].mean()
    group_keys = ["model", "loss"] + extra
    grouped = per_run.groupby(group_keys)
    out = grouped.size().reset_index(name="n_seeds")
    for m in use:
        agg = grouped[m].agg(mean="mean", std="std").reset_index()
        agg = agg.rename(columns={"mean": f"{m}_mean", "std": f"{m}_std"})
        out = out.merge(agg, on=group_keys, how="left")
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
    # 指标清单：原先只写死 cldice/ep_diff/thin_sens，漏了 b0_err。
    # b0_err（碎片数误差）恰恰是分辨率对照里变化最大的指标——
    # 512+clDice 的 b0_err 是四组里最低的（13.7 vs 2048+普通 30.9），
    # 漏掉它会让"clDice 补不回降采样损失"这个结论只对 cldice 成立、对拓扑碎片数完全不成立。
    for metric in ("cldice", "ep_diff", "thin_sens", "b0_err", "b1_err", "dice"):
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


def cldice_gain_by_group(df_img: pd.DataFrame, cfg: StatsConfig | None = None,
                         metric: str = "cldice", group_by: str = "disease") -> pd.DataFrame:
    """
    C7 第 3/4 步：按某个分组变量分别算 clDice 收益（dice_cldice − dice）的均值与 bootstrap CI。

    逐图算配对差值，再按分组取子集做 bootstrap。每类只有约 50 张，任务书要求
    「只描述趋势」，因此 CI 用按图像重抽样、并与主对比相同的 n_boot / seed。

    Args:
        df_img: select_main 的输出（(model, loss, image_id) 粒度）
        cfg: 统计参数
        metric: 要算收益的指标，默认 cldice
        group_by: "disease" 或 "q_sum"（质量分层用 q_sum）；也可传 "q_sum3"
                  表示按「q_sum==3 为 good、否则 poor」二分层

    Returns:
        DataFrame：model, <group_by>, n_images, mean_diff, ci_low, ci_high, wilcoxon_p
    """
    cfg = cfg or StatsConfig()
    if df_img.empty or metric not in df_img.columns:
        return pd.DataFrame()
    work = df_img
    gcol = group_by
    if group_by == "q_sum3":
        if "q_sum" not in df_img.columns:
            return pd.DataFrame()
        work = df_img.copy()
        work["q_sum3"] = np.where(work["q_sum"] == 3, "good", "poor")
        gcol = "q_sum3"
    if gcol not in work.columns:
        return pd.DataFrame()

    rows = []
    for model in sorted(work["model"].unique()):
        sub = work[work["model"] == model]
        # 逐图差值：(model, image_id) 粒度，需要先把 loss 两臂对齐
        a = sub[sub["loss"] == "dice_cldice"].set_index("image_id")
        b = sub[sub["loss"] == "dice"].set_index("image_id")
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        diff = (a.loc[common, metric] - b.loc[common, metric])
        groups = a.loc[common, gcol]
        for g in sorted(groups.dropna().unique()):
            vals = diff[groups == g].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            mean, lo, hi = bootstrap_mean_ci(vals, cfg.n_boot, cfg.seed)
            rows.append({
                "model": model, "group": g, "n_images": int(vals.size),
                "mean_diff": mean, "ci_low": lo, "ci_high": hi,
                "wilcoxon_p": wilcoxon_p(vals),
            })
    return pd.DataFrame(rows)


def gain_vs_gt_fragmentation(df_img: pd.DataFrame, gt_topo: pd.DataFrame,
                             metric: str = "cldice", model: str = "unet") -> pd.DataFrame:
    """
    C7 第 5 步：GT 碎片数越多，clDice 收益是否越小（Spearman 相关）。

    「碎片多」用 gt_topology.csv 的 b0_gt（GT 连通域数）与 n_small_frag（面积 <50 像素碎片数）
    两个口径。只取测试集图像，与 df_img 按 image_id 对齐。

    Args:
        df_img: select_main 的输出
        gt_topo: results/metrics/gt_topology.csv
        metric: 收益指标，默认 cldice
        model: 限定模型（碎片数与模型无关，取一个模型即可避免重复计数）

    Returns:
        DataFrame：x_var, rho, p, n；数据不足时为空表
    """
    if df_img.empty or gt_topo.empty or metric not in df_img.columns:
        return pd.DataFrame()
    sub = df_img[df_img["model"] == model]
    a = sub[sub["loss"] == "dice_cldice"].set_index("image_id")[metric]
    b = sub[sub["loss"] == "dice"].set_index("image_id")[metric]
    common = a.index.intersection(b.index)
    if len(common) < 3:
        return pd.DataFrame()
    diff = (a.loc[common] - b.loc[common]).rename("gain")

    topo = gt_topo.set_index("image_id")
    rows = []
    for col in ("b0_gt", "n_small_frag"):
        if col not in topo.columns:
            continue
        joined = pd.concat([diff, topo[col].reindex(diff.index)], axis=1).dropna()
        if len(joined) < 3:
            continue
        from scipy import stats as _st  # 局部导入，保持模块轻量

        rho, p = _st.spearmanr(joined[col].to_numpy(), joined["gain"].to_numpy())
        rows.append({"x_var": col, "rho": float(rho), "p": float(p), "n": int(len(joined))})
    return pd.DataFrame(rows)
