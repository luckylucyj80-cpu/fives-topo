"""
C9：图表生成（任务 C9 / T26）

统一风格（TASKS_C C9）：matplotlib，300 dpi，中文用微软雅黑；
配色固定为 **Dice 灰色、Dice+clDice 青色**，**U-Net 实线、FR-UNet 虚线**。

本脚本一次生成能出的全部图，缺数据的图会打印原因并跳过，不中断。

| 文件 | 内容 | 数据来源 | 当前状态 |
|---|---|---|---|
| table1_main.csv | 每个配置一行的主表 | metrics + seed_variability | 🟡 人类上限待 A10 |
| fig2_resolution.png | 分辨率 × 损失 | resolution.csv + r512 组 | ⬜ 等 A12 |
| fig3_radius_recall.png | 分档召回 | metrics 的 rec_bin1-5 | ✅ 可出 |
| fig4_disease_quality.png | 疾病 / 质量收益 | gain_by_*.csv + disease_quality | ✅ 可出 |
| fig5_vascular_agreement.png | Bland-Altman | vascular_icc / 预测图 | ⬜ 等 C8 |
| fig6_failure_cases.png | 漏断 / 桥接案例 | results/failure/ | ✅ 可出（仅 s1） |

用法：
    python scripts/c_figures.py                 # 出全部能出的图
    python scripts/c_figures.py --only fig3 fig4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # 无界面后端，服务器/沙箱都能跑
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fivestopo.common import paths

# ---- 统一风格（TASKS_C C9）----
DPI = 300
FONT_CANDIDATES = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans")
COLOR_DICE = "#8C8C8C"        # Dice 灰
COLOR_CLDICE = "#00A0A0"      # Dice+clDice 青
COLOR_ACCENT = "#C0392B"
LINESTYLE = {"unet": "-", "frunet": "--"}
MODEL_LABEL = {"unet": "U-Net", "frunet": "FR-UNet"}
LOSS_LABEL = {"dice": "Dice", "dice_cldice": "Dice+clDice"}
LOSS_COLOR = {"dice": COLOR_DICE, "dice_cldice": COLOR_CLDICE}
# 配置名（结果表里的 arm）用短写法，run_id / 指标表用全名，需要显式映射
LOSS_SHORT_TO_FULL = {"dice": "dice", "dicecl": "dice_cldice",
                      "dice_cldice": "dice_cldice", "skelrec": "skelrecall", "cbdice": "cbdice"}
DISEASE_LABEL = {"A": "AMD", "D": "DR", "G": "青光眼", "N": "正常"}

# 主实验的 4 个配置（B9，2026-11-27 定 α/k）
ARMS = [
    ("unet", "dice", "unet_dice_a0_k0_r2048_patch_s"),
    ("unet", "dice_cldice", "unet_dicecl_a0.3_k11_r2048_patch_s"),
    ("frunet", "dice", "frunet_dice_a0_k0_r2048_patch_s"),
    ("frunet", "dice_cldice", "frunet_dicecl_a0.3_k13_r2048_patch_s"),
]


def setup_style() -> None:
    """设定全局字体与刻度风格；找不到中文字体时退回默认并给出提示"""
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [f for f in FONT_CANDIDATES if f in available]
    if not chosen:
        print("[警告] 未找到中文字体，图中的中文可能显示为方块")
    plt.rcParams.update({
        "font.sans-serif": chosen + ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 9,
    })


def out_dir() -> Path:
    d = paths.results_root() / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _stats(name: str) -> pd.DataFrame | None:
    """读 results/stats/ 下的一个表；文件不存在或无列（空表）时返回 None"""
    p = paths.results_root() / "stats" / name
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p)
    except pd.errors.EmptyDataError:
        # c_stats 在数据不足时会写出没有表头的空文件（如尚无 r512 组的 resolution.csv）
        return None
    return df if not df.empty else None


def _metrics_arm(prefix: str, split_suffix: str = "") -> pd.DataFrame | None:
    """读一个配置 3 个种子的指标 CSV，拼成一张表（带 seed 列）"""
    frames = []
    mdir = paths.results_root() / "metrics"
    for s in (1, 2, 3):
        p = mdir / f"{prefix}{s}{split_suffix}.csv"
        if p.exists():
            df = pd.read_csv(p)
            df["seed"] = s
            frames.append(df)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


# ============================ table1 ============================

def _arm_note(prefix: str) -> str:
    """从 run_id 前缀解析出 α / k，填进 table1 的备注列"""
    import re

    m_alpha = re.search(r"_a(\d+(?:\.\d+)?)_k(\d+)_", prefix)
    if m_alpha:
        return f"α={m_alpha.group(1)} k={m_alpha.group(2)}"
    return ""


def make_table1() -> Path | None:
    """
    主表（table1_main.csv）：每个配置一行

    **口径说明**（写进表里，避免读者误解）：
    - 所有数值一律来自**测试集（200 张）**；验证集结果见 `results/qc/main_table_val.csv`
    - 百分比指标（dice / cldice / thin_sens）展开到 % 并保留 2 位小数
    - ep_diff、b0_err 是像素/个数的绝对差，不是百分比
    - 主实验 4 个配置为 3 个种子的均值 ± 种子间标准差；Frangi 与后处理对照是单次运行，无种子波动

    改用显式列名（带单位）和 split 列，而不是把 "±" 串进数字里——
    这样下游脚本可以直接解析，也避免把「—」「待 A10」这类非数值混进数值列。
    """
    df = _stats("seed_variability.csv")
    if df is None or df.empty:
        print("[跳过] table1：seed_variability.csv 不存在或为空")
        return None

    rows = []

    def _add(配置, split, n_seeds, dice, cldice, thin, ep_diff, b0_err, 来源, 备注=""):
        rows.append({
            "配置": 配置,
            "split": split,
            "n_seeds": n_seeds,
            "dice_pct": dice,
            "cldice_pct": cldice,
            "thin_sens_pct": thin,
            "ep_diff_px": ep_diff,
            "b0_err": b0_err,
            "数据来源": 来源,
            "备注": 备注,
        })

    # 主实验 4 个配置（3 种子）
    for model, loss, prefix in ARMS:
        sub = df[(df["model"] == model) & (df["loss"] == loss)]
        # seed_variability 现在按 (model, loss, res, mode) 分组，必须限定主实验那一组；
        # 否则会把 r512_whole 的行也拿来，取 iloc[0] 时拿到哪一组是不确定的
        if "res" in sub.columns:
            sub = sub[sub["res"] == "r2048"]
        if "mode" in sub.columns:
            sub = sub[sub["mode"] == "patch"]
        if sub.empty:
            continue
        r = sub.iloc[0]
        _add(f"{MODEL_LABEL[model]} + {LOSS_LABEL[loss]}", "test", int(r["n_seeds"]),
             f"{r['dice_mean'] * 100:.2f} ± {r['dice_std'] * 100:.2f}",
             f"{r['cldice_mean'] * 100:.2f} ± {r['cldice_std'] * 100:.2f}",
             f"{r['thin_sens_mean'] * 100:.2f} ± {r['thin_sens_std'] * 100:.2f}",
             f"{r['ep_diff_mean']:.2f} ± {r['ep_diff_std']:.2f}",
             f"{r['b0_err_mean']:.2f} ± {r['b0_err_std']:.2f}",
             "results/stats/seed_variability.csv", _arm_note(prefix))

    # Frangi 传统基线（单次）
    frangi = paths.results_root() / "metrics" / "frangi_r2048.csv"
    if frangi.exists():
        f = pd.read_csv(frangi)
        _add("Frangi（传统方法）", "test", 1,
             f"{f.dice.mean() * 100:.2f}", f"{f.cldice.mean() * 100:.2f}",
             f"{f.thin_sens.mean() * 100:.2f}", f"{f.ep_diff.mean():.2f}",
             f"{f.b0_err.mean():.2f}", "results/metrics/frangi_r2048.csv",
             "下限对照，单次运行")

    # 后处理对照（C5）
    post = _metrics_arm("close_r1_from_unet_dice_a0_k0_r2048_patch_s")
    if post is not None:
        _add("U-Net + Dice + 闭运算 r=1", "test", 1,
             f"{post.dice.mean() * 100:.2f}", f"{post.cldice.mean() * 100:.2f}",
             f"{post.thin_sens.mean() * 100:.2f}", f"{post.ep_diff.mean():.2f}",
             f"{post.b0_err.mean():.2f}",
             "results/metrics/close_r1_from_unet_dice_a0_k0_r2048_patch_s.csv",
             "C5 后处理对照，半径由 val 选出；仅种子 1")

    # 人类上限（等 A10）—— 用单独的状态列表示，不污染数值列
    human = paths.results_root() / "metrics" / "human_drive.csv"
    if human.exists():
        h = pd.read_csv(human)
        _add("人类上限（DRIVE 第二标注者）", "DRIVE", "—",
             f"{h.dice.mean() * 100:.2f}", f"{h.cldice.mean() * 100:.2f}",
             f"{h.thin_sens.mean() * 100:.2f}", f"{h.ep_diff.mean():.2f}",
             f"{h.b0_err.mean():.2f}", "results/metrics/human_drive.csv", "A10")
    else:
        _add("人类上限（DRIVE 第二标注者）", "DRIVE", "—",
             "", "", "", "", "", "待 A10 产出 results/metrics/human_drive.csv", "尚未完成")

    out = out_dir() / "table1_main.csv"
    # 用普通 utf-8，与其他 CSV 保持一致：utf-8-sig 会写 BOM，
    # 让 pandas 读到的第一列列名变成 '\ufeff配置'，下游脚本容易踩坑
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    missing = "（人类上限待 A10）" if not human.exists() else ""
    print(f"已写出 {out}（{len(rows)} 行，全部为 test 集口径{missing}）")
    return out


# ============================ fig3 ============================

def make_fig3() -> Path | None:
    """fig3：按血管半径分档的召回率（rec_bin1-5），4 个配置 + 误差棒"""
    bins = [f"rec_bin{i}" for i in range(1, 6)]
    data = []
    for model, loss, prefix in ARMS:
        df = _metrics_arm(prefix)
        if df is None or not all(b in df.columns for b in bins):
            continue
        # 每个种子先对图像求平均，再取种子间均值 ± 标准差
        per_seed = df.groupby("seed")[bins].mean()
        data.append((model, loss, per_seed.mean(), per_seed.std()))
    if not data:
        print("[跳过] fig3：rec_bin 数据不齐")
        return None

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    x = np.arange(len(bins))
    # 结构用线型 + 标记区分，损失用颜色区分（TASKS_C C9 的配色约定）
    markers = {"unet": "o", "frunet": "s"}
    for model, loss, mean, std in data:
        ax.errorbar(x, mean.values, yerr=std.values, capsize=3, linewidth=1.6,
                    linestyle=LINESTYLE[model], color=LOSS_COLOR[loss],
                    marker=markers[model], markersize=4,
                    markerfacecolor="white" if loss == "dice_cldice" else LOSS_COLOR[loss],
                    markeredgecolor=LOSS_COLOR[loss], markeredgewidth=1.0,
                    label=f"{MODEL_LABEL[model]} + {LOSS_LABEL[loss]}")
    ax.set_xticks(x, [f"档 {i + 1}" for i in x])
    ax.set_xlabel("血管半径分档（由细到粗）")
    ax.set_ylabel("召回率")
    ax.set_ylim(0.35, 1.02)
    ax.set_title("按血管半径分档的召回率（测试集 200 张）", fontsize=10)
    # 图例放到下方外部：细血管档（0.5–0.6）处曲线最挤，放在框内会压住数据
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    out = out_dir() / "fig3_radius_recall.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"已写出 {out}")
    return out


# ============================ fig4 ============================

def make_fig4() -> Path | None:
    """fig4：a 疾病收益、b 质量分层收益、c 疾病系数加质量项前后森林图"""
    by_dis = _stats("gain_by_disease.csv")
    by_q = _stats("gain_by_quality.csv")
    dq = _stats("disease_quality.csv")
    if by_dis is None and by_q is None:
        print("[跳过] fig4：gain_by_* 都不存在")
        return None

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))

    # a：每类疾病的 clDice 收益
    ax = axes[0]
    if by_dis is not None and not by_dis.empty:
        diseases = ["A", "D", "G", "N"]
        width = 0.36
        for i, model in enumerate(("unet", "frunet")):
            sub = by_dis[by_dis["model"] == model].set_index("group")
            xs = np.arange(len(diseases)) + (i - 0.5) * width
            vals = [sub.loc[d, "mean_diff"] * 100 if d in sub.index else np.nan for d in diseases]
            err_lo = [(sub.loc[d, "mean_diff"] - sub.loc[d, "ci_low"]) * 100 if d in sub.index else 0
                      for d in diseases]
            err_hi = [(sub.loc[d, "ci_high"] - sub.loc[d, "mean_diff"]) * 100 if d in sub.index else 0
                      for d in diseases]
            ax.bar(xs, vals, width, yerr=[err_lo, err_hi], capsize=2.5,
                   color=COLOR_DICE if model == "unet" else COLOR_CLDICE,
                   edgecolor="black", linewidth=0.5,
                   label=f"{MODEL_LABEL[model]}")
        ax.set_xticks(np.arange(len(diseases)), [DISEASE_LABEL[d] for d in diseases], fontsize=8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("ΔclDice（百分点）")
        ax.set_title("a　各疾病亚组的 clDice 收益", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    else:
        ax.text(0.5, 0.5, "缺 gain_by_disease", ha="center", transform=ax.transAxes)
        ax.set_axis_off()

    # b：质量分层
    ax = axes[1]
    if by_q is not None and not by_q.empty:
        groups = ["good", "poor"]
        labels = ["质量好\n(q_sum=3)", "质量差\n(q_sum<3)"]
        width = 0.36
        for i, model in enumerate(("unet", "frunet")):
            sub = by_q[by_q["model"] == model].set_index("group")
            xs = np.arange(len(groups)) + (i - 0.5) * width
            vals = [sub.loc[g, "mean_diff"] * 100 if g in sub.index else np.nan for g in groups]
            err_lo = [(sub.loc[g, "mean_diff"] - sub.loc[g, "ci_low"]) * 100 if g in sub.index else 0
                      for g in groups]
            err_hi = [(sub.loc[g, "ci_high"] - sub.loc[g, "mean_diff"]) * 100 if g in sub.index else 0
                      for g in groups]
            ax.bar(xs, vals, width, yerr=[err_lo, err_hi], capsize=2.5,
                   color=COLOR_DICE if model == "unet" else COLOR_CLDICE,
                   edgecolor="black", linewidth=0.5, label=MODEL_LABEL[model])
        ax.set_xticks(np.arange(len(groups)), labels, fontsize=8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("ΔclDice（百分点）")
        ax.set_title("b　按图像质量分层的 clDice 收益", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    else:
        ax.text(0.5, 0.5, "缺 gain_by_quality", ha="center", transform=ax.transAxes)
        ax.set_axis_off()

    # c：疾病系数加质量项前后
    ax = axes[2]
    if dq is not None and not dq.empty:
        diseases = ["A", "D", "G"]
        offsets = {"no_quality_mixed": -0.17, "with_quality_mixed": 0.17}
        colors = {"no_quality_mixed": COLOR_DICE, "with_quality_mixed": COLOR_CLDICE}
        names = {"no_quality_mixed": "未加质量项", "with_quality_mixed": "加质量项后"}
        for fit in ("no_quality_mixed", "with_quality_mixed"):
            sub = dq[dq["model"] == fit]
            if sub.empty:
                continue
            for j, d in enumerate(diseases):
                term = f"C(disease, Treatment('N'))[T.{d}]"
                row = sub[sub["term"] == term]
                if row.empty:
                    continue
                r = row.iloc[0]
                ax.errorbar(r["coef"], j + offsets[fit],
                            xerr=[[r["coef"] - r["ci_low"]], [r["ci_high"] - r["coef"]]],
                            fmt="o", capsize=2.5, markersize=4, color=colors[fit],
                            label=names[fit] if j == 0 else None)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_yticks(range(len(diseases)), [DISEASE_LABEL[d] for d in diseases], fontsize=8)
        ax.set_xlabel("疾病系数（相对正常）")
        ax.set_title("c　加质量协变量前后的疾病效应", fontsize=9)
        # 图例放在绘图区外，避免遮住 0 附近的青点（青光眼加质量项后的系数就在 0 附近）
        ax.legend(fontsize=7, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), ncol=2)
        ax.invert_yaxis()
        ax.tick_params(axis="x", labelsize=7)
    else:
        ax.text(0.5, 0.5, "缺 disease_quality", ha="center", transform=ax.transAxes)
        ax.set_axis_off()

    fig.suptitle("疾病与图像质量对 clDice 收益的影响（测试集）", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir() / "fig4_disease_quality.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"已写出 {out}")
    return out


# ============================ fig6 ============================

def make_fig6(max_cases: int = 3) -> Path | None:
    """
    fig6：漏断与桥接的典型案例

    直接引用 C6 生成的 cases/<case_id>.png（已含原图 | GT | 叠加三面板），
    漏断、桥接各取 max_cases 个横排。每个案例之间留 8 像素白缝，避免边界粘连。
    """
    cases_csv = paths.results_root() / "failure" / "cases.csv"
    cases_dir = paths.results_root() / "failure" / "cases"
    if not cases_csv.exists():
        print("[跳过] fig6：results/failure/cases.csv 不存在（先跑 c_failure_cases.py）")
        return None
    df = pd.read_csv(cases_csv)
    if df.empty:
        print("[跳过] fig6：cases.csv 为空")
        return None
    from matplotlib import image as mpimg

    rows = []
    for ctype, title in (("missing", "漏断（GT 有、预测没有）"), ("bridge", "桥接（预测多连 GT）")):
        picked = df[df["type"] == ctype].head(max_cases)
        if not picked.empty:
            rows.append((title, picked))
    if not rows:
        print("[跳过] fig6：没有可用案例")
        return None

    GAP = 8  # 案例之间的白缝（像素）

    def _hstack(panels: list[np.ndarray]) -> np.ndarray:
        """等高图横向拼接，中间留白缝；高度取最大值，短图补白"""
        h = max(p.shape[0] for p in panels)
        total_w = sum(p.shape[1] for p in panels) + GAP * (len(panels) - 1)
        canvas = np.ones((h, total_w, 3), dtype=float)
        x = 0
        for p in panels:
            canvas[:p.shape[0], x:x + p.shape[1]] = p[:, :, :3]
            x += p.shape[1] + GAP
        return canvas

    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 2.1 * len(rows)), squeeze=False)
    for i, (title, picked) in enumerate(rows):
        panels = []
        for _, r in picked.iterrows():
            p = cases_dir / f"{r['case_id']}.png"
            if p.exists():
                panels.append(mpimg.imread(p))
        ax = axes[i][0]
        if panels:
            canvas = _hstack(panels)
            # aspect="auto" 会拉伸，这里用默认的 equal 保持原始比例
            ax.imshow(canvas)
        ax.set_title(f"{title}（{len(panels)} 例；每例：原图 | GT | GT+预测叠加）",
                     fontsize=9, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.01, 0.005, "绿=GT（或命中），红=预测多余，黄=重叠；色条仅用于分隔面板",
             fontsize=7)
    fig.tight_layout()
    out = out_dir() / "fig6_failure_cases.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"已写出 {out}")
    return out


# ============================ fig2 ============================

R512_PREFIXES = [
    ("unet", "dice", "unet_dice_a0_k0_r512_whole_s"),
    ("unet", "dice_cldice", "unet_dicecl_a0.3_k4_r512_whole_s"),
]


def make_fig2() -> Path | None:
    """
    fig2：分辨率 × 损失交互 —— 检验「前人缩到 512 掩盖了拓扑损失的作用」

    两个口径同时给出：
    - 左两块（分组柱状）：r512 整图 vs 主分辨率 patch 在三个指标上的对比
    - 右一块（交互项）：resolution.csv 里 res × loss 的交互系数森林图

    数据来源：
    - r512 整图 6 个 run：A12 产出（configs/runs/resolution.txt）
    - r2048 patch：主实验 unet 的 6 个 run（已在本地）
    - 交互项：results/stats/resolution.csv（c_stats.py 第 8 步）

    缺 r512 时打印原因并返回 None。k 取值说明：r512 的 skel_iter_k 是 4
    （thresholds.json），不是主实验的 11/13。
    """
    res_stat = _stats("resolution.csv")
    # 四个主面板指标。b0_err 必须包含：
    # 它是四组差异最大的指标——512+clDice 的 b0_err 仅 13.7，
    # 比 2048 的两个配置都好一倍（30.9 / 34.0），
    # 而 cldice 的交互项反而不显著。漏掉 b0_err 会得出相反结论。
    metrics_3 = ["cldice", "b0_err", "ep_diff", "thin_sens"]

    # 先找 r512 整图的两个配置
    r512 = {}
    for model, loss, prefix in R512_PREFIXES:
        df = _metrics_arm(prefix) if prefix else None
        if df is not None:
            r512[(model, loss)] = df
    if not r512:
        print("[跳过] fig2：没有 r512 整图（mode=whole）的指标 —— "
              "需等 A12 跑完 6 个 run（configs/runs/resolution.txt）")
        return None

    # r2048 patch 的 unet 两组
    hi = {}
    for model, loss, prefix in ARMS:
        if model != "unet":
            continue
        df = _metrics_arm(prefix)
        if df is not None:
            hi[loss] = df

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))

    # a-d：四个指标（r512 vs r2048），按损失分组
    for ax, metric in zip(axes[:4], metrics_3):
        if metric not in ("cldice", "b0_err", "ep_diff", "thin_sens"):
            ax.set_visible(False)
            continue
        x = np.arange(2)                    # 0 = r512 whole, 1 = RES_MAIN patch
        width = 0.36
        for i, loss in enumerate(("dice", "dice_cldice")):
            vals, errs = [], []
            # r512
            d512 = r512.get(("unet", loss))
            if d512 is not None and metric in d512.columns:
                per_seed = d512.groupby("seed")[metric].mean()
                vals.append(per_seed.mean())
                errs.append(per_seed.std())
            else:
                vals.append(np.nan)
                errs.append(0)
            # r2048 patch
            dhi = hi.get(loss)
            if dhi is not None and metric in dhi.columns:
                per_seed = dhi.groupby("seed")[metric].mean()
                vals.append(per_seed.mean())
                errs.append(per_seed.std())
            else:
                vals.append(np.nan)
                errs.append(0)
            ax.bar(x + (i - 0.5) * width, vals, width, yerr=errs, capsize=3,
                   color=LOSS_COLOR[loss], edgecolor="black", linewidth=0.5,
                   label=LOSS_LABEL[loss])
        ax.set_xticks(x, ["r512 整图", f"r2048 patch\n(主实验)"], fontsize=8)
        ax.set_title(f"{metric}", fontsize=9)
        if metric == "cldice":
            ax.set_ylabel("clDice")
        elif metric == "b0_err":
            ax.set_ylabel("b0_err（碎片数误差，越小越好）")
        elif metric == "ep_diff":
            ax.set_ylabel("ep_diff（越小越好）")
        else:
            ax.set_ylabel("thin_sens")
        ax.legend(fontsize=7, frameon=False)

    # e：交互项系数
    # 注意：clDice 的系数在 1e-3 量级，b0_err/ep_diff 在 1e0~1e1 量级，
    # thin_sens 在 1e-2 量级。放在同一横轴上会让小量级的点缩成一个点、
    # 完全看不出来，因此每个指标用一个独立的窄轴，各自带自己的 x 刻度。
    ax = axes[4]
    if res_stat is not None and not res_stat.empty:
        inter = res_stat[res_stat["term"].str.contains(":")].copy()
        if not inter.empty:
            # 按 |系数| 从大到小排：b0_err / ep_diff 这类大效应的排前面，
            # 让读者第一眼看到真正重要的交互项
            inter["abs_coef"] = inter["coef"].abs()
            inter = inter.sort_values("abs_coef", ascending=False).reset_index(drop=True)
            ax.set_axis_off()
            n = len(inter)
            # 指标多（6 个）时一列太挤，改成两列
            ncol = 2 if n > 4 else 1
            nrow = int(np.ceil(n / ncol))
            col_w = 1.0 / ncol
            for k, (_, r) in enumerate(inter.iterrows()):
                ci, ri = divmod(k, nrow)          # 列优先：第 k 个放在第 ci 列第 ri 行
                x0 = ci * col_w
                y0 = 1 - (ri + 1) / nrow
                sub = ax.inset_axes([x0 + 0.06, y0 + 0.05, col_w - 0.10, 1 / nrow - 0.14])
                lo, hi = r["ci_low"], r["ci_high"]
                sub.errorbar([r["coef"]], [0],
                             xerr=[[r["coef"] - lo], [hi - r["coef"]]],
                             fmt="o", capsize=3, color=COLOR_ACCENT, markersize=5)
                sub.axvline(0, color="black", linewidth=0.8, linestyle="--")
                pad = max(abs(hi - lo) * 0.35, 1e-9)
                sub.set_xlim(min(lo, 0) - pad, max(hi, 0) + pad)
                sub.set_yticks([])
                sub.tick_params(axis="x", labelsize=5.5)
                # 显著的加星号标记
                star = "***" if r["p"] < 0.001 else ("*" if r["p"] < 0.05 else "")
                sub.set_title(f"{r['metric']}  {r['coef']:+.3g}{star}",
                              fontsize=6.5, loc="left", pad=1.5)
            fig.text(0.92, -0.02, "res × loss 交互系数（* p<0.05, *** p<0.001）",
                     ha="center", fontsize=7)
        else:
            ax.text(0.5, 0.5, "resolution.csv 无交互项",
                    ha="center", transform=ax.transAxes, fontsize=8)
            ax.set_axis_off()
    else:
        ax.text(0.5, 0.5, "缺 resolution.csv\n（需 r512 与 r2048 同时存在）",
                ha="center", transform=ax.transAxes, fontsize=8)
        ax.set_axis_off()

    fig.suptitle("分辨率 × 损失：缩到 512 是否掩盖了拓扑损失的作用", fontsize=11, y=1.03)
    fig.tight_layout()
    out = out_dir() / "fig2_resolution.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"已写出 {out}")
    return out


# ============================ fig5 ============================

def make_fig5(max_params: int = 3) -> Path | None:
    """
    fig5：血管参数 Bland-Altman —— 拓扑损失是否让下游参数更接近 GT

    三个参数（fd / density / n_branch）× 两种损失，每个子图：
    横轴 = 与 GT 的均值 (pred+GT)/2，纵轴 = 差值 pred − GT，
    实线 = bias，虚线 = 95% 一致性界限（bias ± 1.96 SD）。

    数据来源：results/stats/vascular_ba.csv（由 c_vascular_agreement.py 生成）。
    该表不存在或为空时打印原因并返回 None。
    """
    p = paths.results_root() / "stats" / "vascular_ba.csv"
    if not p.exists():
        print("[跳过] fig5：results/stats/vascular_ba.csv 不存在 —— "
              "先跑 scripts/c_vascular_agreement.py（需要 B 的 12 个预测图）")
        return None
    ba = pd.read_csv(p)
    if ba.empty:
        print("[跳过] fig5：vascular_ba.csv 为空")
        return None
    # 逐点数据（画散点用）：vascular_ba.csv 只有汇总，散点需要每图的差值
    per_image = _vascular_per_image()
    if per_image is None or per_image.empty:
        print("[跳过] fig5：无法取得逐图参数（results/vascular/ 数据不全）")
        return None

    # per_image 是长表：param 列区分参数，pred / gt 两列是数值
    if "param" not in per_image.columns:
        print("[跳过] fig5：逐图表缺少 param 列")
        return None
    available = list(per_image["param"].unique())
    params = [x for x in ("fd", "density", "n_branch") if x in available][:max_params]
    if not params:
        print(f"[跳过] fig5：逐图表里没有 fd / density / n_branch（实际有 {available}）")
        return None

    fig, axes = plt.subplots(2, len(params), figsize=(4.0 * len(params), 6.4), squeeze=False)
    for row, loss in enumerate(("dice", "dice_cldice")):
        for col, param in enumerate(params):
            ax = axes[row][col]
            sub = per_image[(per_image["loss"] == loss) & (per_image["param"] == param)]
            if sub.empty:
                ax.text(0.5, 0.5, "无数据", ha="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            gt = sub["gt"].to_numpy(float)
            pr = sub["pred"].to_numpy(float)
            ok = np.isfinite(gt) & np.isfinite(pr)
            gt, pr = gt[ok], pr[ok]
            mean = (gt + pr) / 2
            diff = pr - gt
            ax.scatter(mean, diff, s=8, alpha=0.5, color=LOSS_COLOR[loss], edgecolors="none")
            bias = diff.mean()
            sd = diff.std(ddof=1) if diff.size > 1 else 0.0
            ax.axhline(bias, color="black", linewidth=1.0)
            for k in (1.96, -1.96):
                ax.axhline(bias + k * sd, color="black", linewidth=0.7, linestyle="--")
            ax.set_title(f"{param}（{LOSS_LABEL[loss]}）\nbias={bias:+.4g}  1.96SD={1.96 * sd:.4g}",
                         fontsize=8)
            if col == 0:
                ax.set_ylabel("预测 − GT")
            if row == 1:
                ax.set_xlabel("与 GT 的均值")
    fig.suptitle("血管参数的 Bland-Altman 一致性（越窄越好）", fontsize=11, y=1.0)
    fig.tight_layout()
    out = out_dir() / "fig5_vascular_agreement.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"已写出 {out}")
    return out


def _vascular_per_image() -> pd.DataFrame | None:
    """
    把 results/vascular/ 的 GT 与各配置参数拼成逐图长表：
        image_id, model, loss, param..., gt
    只取已有种子的配置，多种子先平均。
    """
    from fivestopo.clinical import agreement as ag

    gt = ag.load_vascular("gt")
    if gt is None:
        return None
    groups = ag.collect_groups()
    if not groups:
        return None
    frames = []
    g = gt.set_index("image_id")
    for name, df in groups.items():
        model, _, loss_short = name.partition("+")
        # 配置名用的是短写法（unet+dicecl / unet+dice），
        # 统一映射到 full loss 名词（dice_cldice / dice），否则下层按
        # "dice_cldice" 过滤会一行都取不到、整排画成「无数据」
        loss = LOSS_SHORT_TO_FULL.get(loss_short, loss_short)
        d = df.set_index("image_id")
        common = d.index.intersection(g.index)
        if len(common) == 0:
            continue
        part = pd.DataFrame({"image_id": common})
        for param in ag.ANALYSIS_PARAMS:
            if param in d.columns and param in g.columns:
                part[param] = d.loc[common, param].to_numpy(float)
                part[f"gt_{param}"] = g.loc[common, param].to_numpy(float)
        part["model"] = model
        part["loss"] = loss
        frames.append(part)
    if not frames:
        return None
    long = pd.concat(frames, ignore_index=True)
    # 改成 (参数, gt, pred) 长格式，便于按 loss 分组画图
    rows = []
    for param in ag.ANALYSIS_PARAMS:
        if param not in long.columns or f"gt_{param}" not in long.columns:
            continue
        part = long[["image_id", "model", "loss", param, f"gt_{param}"]].copy()
        part = part.rename(columns={param: "pred", f"gt_{param}": "gt"})
        part["param"] = param
        rows.append(part)
    if not rows:
        return None
    out = pd.concat(rows, ignore_index=True)
    # 保留 unet（避免两个模型混在一张散点里）
    return out[out["model"] == "unet"] if (out["model"] == "unet").any() else out


BUILDERS = {
    "table1": make_table1,
    "fig2": make_fig2,
    "fig3": make_fig3,
    "fig4": make_fig4,
    "fig5": make_fig5,
    "fig6": make_fig6,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="C9 图表生成（TASKS_C C9）")
    ap.add_argument("--only", nargs="+", choices=sorted(BUILDERS),
                    help="只生成指定的图，默认全部")
    args = ap.parse_args()

    setup_style()
    print(f"结果根目录: {paths.results_root()}")
    print(f"输出目录: {out_dir()}")
    targets = args.only or list(BUILDERS)
    done, skipped = [], []
    for name in targets:
        print(f"\n--- {name} ---")
        result = BUILDERS[name]()
        (done if result else skipped).append(name)
    print(f"\n完成 {len(done)} 项：{', '.join(done) if done else '（无）'}")
    if skipped:
        print(f"跳过 {len(skipped)} 项：{', '.join(skipped)}")


if __name__ == "__main__":
    main()
