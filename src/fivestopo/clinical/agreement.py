"""
血管参数一致性分析（任务 C8，SPEC 6.1 / TASKS_C C8）

对 GT 和主实验各配置的血管参数，计算：
1. ICC(2,1)：`pingouin.intraclass_corr` 取 ICC2 一行
2. Bland-Altman：平均差（bias）与 95% 一致性界限（LoA = bias ± 1.96 SD）
3. 配对比较：|参数_dicecl − GT| 与 |参数_dice − GT| 的 Wilcoxon 检验

输出：
    results/stats/vascular_icc.csv            run_group, param, icc, ci_low, ci_high
    results/stats/vascular_ba.csv             每个配置 × 参数一行（Bland-Altman 明细）
    results/stats/vascular_error_contrast.csv 配对比较

设计要点
--------
- 每个配置先对 3 个种子取平均，再与 GT 比较（降低种子噪声，与 C2 的种子平均口径一致）
- 参数里 tortuosity 默认全 nan（SPEC 6.1 标为可选），分析时自动跳过
- ICC 需要至少两个"评分者"（这里是 GT 与预测），且样本量 >= 2；不足时返回 nan 不报错
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from fivestopo.clinical.vascular import VASCULAR_COLUMNS

# 参与一致性分析的参数（去掉默认全 nan 的 tortuosity）
ANALYSIS_PARAMS = tuple(p for p in VASCULAR_COLUMNS if p != "tortuosity")

# pingouin 0.6.x 里 ICC(2,1) 对应的 Type 名称（双向随机 + 绝对一致性 = A = absolute）
ICC21_TYPE = "ICC(A,1)"


def load_vascular(name: str, root=None) -> pd.DataFrame | None:
    """读 results/vascular/<name>.csv；不存在或为空时返回 None"""
    from fivestopo.common import paths

    base = (root or paths.results_root()) / "vascular"
    p = base / f"{name}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return df if not df.empty else None


def seed_average(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """
    多个种子（或多次重复）的参数先按 image_id 取平均

    Args:
        frames: 每个种子一个 DataFrame（含 image_id + 参数列）

    Returns:
        DataFrame: image_id + 各参数的平均值
    """
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    use = [c for c in ANALYSIS_PARAMS if all(c in f.columns for f in frames)]
    if not use:
        return pd.DataFrame()
    merged = pd.concat([f[["image_id"] + use] for f in frames], ignore_index=True)
    return merged.groupby("image_id", as_index=False)[use].mean()


def icc21(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    """
    ICC(2,1)：双向随机效应、绝对一致性、单个评分者（Shrout & Fleiss 的 ICC(2,1)）

    与 pingouin 命名的对应关系（**易错点**）：
    pingouin 0.6.x 的 `intraclass_corr` 输出 Type 列是 `ICC(A,1)` / `ICC(C,1)` 这种写法，
    **没有** "ICC2" 这一行。按标准：
        ICC(2,1) 双向随机 + 绝对一致性  ->  pingouin 的 `ICC(A,1)`   （A = absolute）
        ICC(3,1) 双向混合 + 一致性      ->  pingouin 的 `ICC(C,1)`   （C = consistency）
    本函数取 `ICC(A,1)`。置信区间列名是 `CI95`（不是 `CI95%`），值是 [lo, hi] 列表。

    早期版本按任务书字面写了 `Type == "ICC2"`，结果永远匹配不到，异常被
    下层的 except 吞掉后返回 nan——不报错但结果全空，已修正并有测试覆盖。

    Args:
        pred, gt: 一维等长数组

    Returns:
        tuple[float, float, float]: (icc, ci_low, ci_high)；样本不足、方差为 0、
        pingouin 未安装或计算失败时返回 (nan, nan, nan)
    """
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(gt, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return math.nan, math.nan, math.nan
    try:
        import pingouin as pg  # 局部导入：pingouin 依赖较重
    except ImportError:
        return math.nan, math.nan, math.nan
    # 长表：每张图两行（rater 0 = GT，rater 1 = 预测）
    n = a.size
    df = pd.DataFrame({
        "target": np.repeat(np.arange(n), 2),
        "rater": np.tile([0, 1], n),
        "rating": np.empty(2 * n),
    })
    df.loc[0::2, "rating"] = b      # GT
    df.loc[1::2, "rating"] = a      # 预测
    try:
        res = pg.intraclass_corr(data=df, targets="target", raters="rater", ratings="rating")
        row = res[res["Type"] == ICC21_TYPE]
        if row.empty:
            return math.nan, math.nan, math.nan
        row = row.iloc[0]
        icc = float(row["ICC"])
        ci = row["CI95"]
        lo, hi = (float(ci[0]), float(ci[1])) if hasattr(ci, "__len__") and len(ci) == 2 \
            else (math.nan, math.nan)
        return icc, lo, hi
    except Exception:  # noqa: BLE001  第三方库异常不应中断整条分析
        return math.nan, math.nan, math.nan


def bland_altman(pred: np.ndarray, gt: np.ndarray) -> dict:
    """
    Bland-Altman：平均差（bias）、差的标准差、95% 一致性界限

    约定差值为 pred − gt（与 C8 任务书一致：|参数_pred − 参数_GT| 的误差方向）。

    Returns:
        dict: n, bias, sd, loa_low, loa_high（LoA = bias ± 1.96·SD）
    """
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(gt, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 2:
        return {"n": int(a.size), "bias": math.nan, "sd": math.nan,
                "loa_low": math.nan, "loa_high": math.nan}
    d = a - b
    bias = float(d.mean())
    sd = float(d.std(ddof=1))
    return {"n": int(a.size), "bias": bias, "sd": sd,
            "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd}


def build_icc_table(groups: dict[str, pd.DataFrame], gt: pd.DataFrame) -> pd.DataFrame:
    """
    每个配置 × 每个参数一行 ICC(2,1)，列与 SPEC 6.0 的 vascular_icc.csv 一致：
        run_group, param, icc, ci_low, ci_high

    Args:
        groups: {配置名: 已做种子平均的参数表}
        gt: GT 的参数表
    """
    g = gt.set_index("image_id")
    rows = []
    for name, df in groups.items():
        if df is None or df.empty:
            continue
        d = df.set_index("image_id")
        common = d.index.intersection(g.index)
        for param in ANALYSIS_PARAMS:
            if param not in d.columns or param not in g.columns:
                continue
            icc, lo, hi = icc21(d.loc[common, param].to_numpy(float),
                                g.loc[common, param].to_numpy(float))
            rows.append({"run_group": name, "param": param, "icc": icc,
                         "ci_low": lo, "ci_high": hi, "n": int(len(common))})
    return pd.DataFrame(rows)


def build_ba_table(groups: dict[str, pd.DataFrame], gt: pd.DataFrame) -> pd.DataFrame:
    """每个配置 × 每个参数的 Bland-Altman 明细（fig5 直接用它画图）"""
    g = gt.set_index("image_id")
    rows = []
    for name, df in groups.items():
        if df is None or df.empty:
            continue
        d = df.set_index("image_id")
        common = d.index.intersection(g.index)
        for param in ANALYSIS_PARAMS:
            if param not in d.columns or param not in g.columns:
                continue
            ba = bland_altman(d.loc[common, param].to_numpy(float),
                              g.loc[common, param].to_numpy(float))
            rows.append({"run_group": name, "param": param, **ba})
    return pd.DataFrame(rows)


def build_error_contrast(groups: dict[str, pd.DataFrame], gt: pd.DataFrame,
                         pairs: list[tuple[str, str, str]] | None = None) -> pd.DataFrame:
    """
    配对比较 |参数_a − GT| 与 |参数_b − GT|（Wilcoxon），检验 clDice 是否更接近 GT

    Args:
        groups: {配置名: 种子平均后的参数表}
        gt: GT 参数表
        pairs: [(模型标签, 配置a, 配置b), ...]，默认 unet / frunet 各一组
                （a = dice_cldice，b = dice）
    """
    from fivestopo.stats.bootstrap import wilcoxon_p

    if pairs is None:
        # 键名必须与 collect_groups() 返回的一致（用 arm 名 "模型+损失"，不是 run_id 前缀）
        pairs = [("unet", "unet+dicecl", "unet+dice"),
                 ("frunet", "frunet+dicecl", "frunet+dice")]
    g = gt.set_index("image_id")
    rows = []
    for label, name_a, name_b in pairs:
        da = groups.get(name_a)
        db = groups.get(name_b)
        if da is None or db is None or da.empty or db.empty:
            continue
        da = da.set_index("image_id")
        db = db.set_index("image_id")
        common = da.index.intersection(db.index).intersection(g.index)
        for param in ANALYSIS_PARAMS:
            if not all(param in x.columns for x in (da, db, g)):
                continue
            err_a = (da.loc[common, param] - g.loc[common, param]).abs().to_numpy(float)
            err_b = (db.loc[common, param] - g.loc[common, param]).abs().to_numpy(float)
            diff = err_a - err_b          # 负值表示 a 的误差更小（更好）
            mask = np.isfinite(diff)
            if mask.sum() < 2:
                continue
            d = diff[mask]
            rows.append({
                "model": label, "param": param,
                "group_cldice": name_a, "group_dice": name_b,
                "mean_err_cldice": float(err_a[mask].mean()),
                "mean_err_dice": float(err_b[mask].mean()),
                "mean_diff": float(d.mean()),
                "better": "dice_cldice" if d.mean() < 0 else "dice",
                "wilcoxon_p": wilcoxon_p(d), "n": int(mask.sum()),
            })
    return pd.DataFrame(rows)


# 主实验 C8 分析的配置名 → 参数 CSV 文件名（去掉 run_id 的 alnum 细节，用前缀匹配）
DEFAULT_GROUPS = {
    "unet+dice": "unet_dice_a0_k0_r2048_patch_s",
    "unet+dicecl": "unet_dicecl_a0.3_k11_r2048_patch_s",
    "frunet+dice": "frunet_dice_a0_k0_r2048_patch_s",
    "frunet+dicecl": "frunet_dicecl_a0.3_k13_r2048_patch_s",
}


def collect_groups(root=None) -> dict[str, pd.DataFrame]:
    """
    从 results/vascular/ 收集 4 个配置 × 3 个种子的参数表并做种子平均

    Returns:
        dict: {配置名: 种子平均后的 DataFrame}；缺种子时用已有的（并在键名标注）
    """
    out = {}
    for name, prefix in DEFAULT_GROUPS.items():
        frames = [load_vascular(f"{prefix}{s}", root) for s in (1, 2, 3)]
        have = [i + 1 for i, f in enumerate(frames) if f is not None]
        if not have:
            continue
        avg = seed_average(frames)
        if not avg.empty:
            out[name] = avg
    return out
