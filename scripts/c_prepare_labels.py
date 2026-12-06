"""
生成 C6 标注模板与辅助清单

产出：
    results/failure/labels_C.csv        C 的标注表（case_id + type 预填，label 待填）
    results/failure/review_sheet.csv    逐案例的审查清单（含质量元数据、图路径、裁剪坐标）
    results/failure/REVIEW_GUIDE.md    判据说明（给 C 和 A 对齐标准用）

设计要点
--------
- label 列留空，避免给出暗示（保证独立标注）
- 审查清单里带 q_sum 等客观质量分，帮标注者判断 poor_quality，
  但**不预填任何 label**，避免引导判断
- 漏断和桥接用两套互不重叠的标签集，清单里按 type 分列可选项
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fivestopo.common import paths

# TASKS_C C6 第 4 条规定
MISSING_LABELS = ("thin_low_contrast", "lesion", "poor_quality", "crossing", "other")
BRIDGE_LABELS = ("unlabeled_vessel", "false_bridge", "unsure")


def load_cases() -> pd.DataFrame:
    p = paths.results_root() / "failure" / "cases.csv"
    if not p.exists():
        raise SystemExit(f"{p} 不存在；先运行 scripts/c_failure_cases.py")
    return pd.read_csv(p)


def build_review_sheet(cases: pd.DataFrame) -> pd.DataFrame:
    """逐案例附上质量元数据、图路径与可选项，便于逐条审查"""
    meta_p = paths.processed_dir() / "metadata.csv"
    out = cases.copy()
    if meta_p.exists():
        meta = pd.read_csv(meta_p)[["image_id", "disease",
                                    "q_illum", "q_blur", "q_contrast", "q_sum"]]
        out = out.merge(meta, on="image_id", how="left")

    out["image_path"] = out["case_id"].map(
        lambda cid: str(paths.results_root() / "failure" / "cases" / f"{cid}.png"))
    out["label_options"] = out["type"].map(
        lambda t: "|".join(MISSING_LABELS if t == "missing" else BRIDGE_LABELS))
    out["label"] = ""          # 待填，故意留空
    out["note"] = ""
    return out


def build_labels_template(cases: pd.DataFrame) -> pd.DataFrame:
    """labels_C.csv / labels_A.csv 的骨架：只有 case_id / type / label 三列"""
    out = cases[["case_id", "type"]].copy()
    out["label"] = ""
    return out


GUIDE = """# C6 失败案例标注判据

> 本文件由 `scripts/c_prepare_labels.py` 生成，供 C 与 A 在**独立标注前**对齐标准。
> 对齐判据 ≠ 对齐答案：两人各自独立判，分歧照样要算 kappa；但对「什么算 lesion」
> 这类定义必须一致，否则 kappa 低反映的是标准不一致，而不是判断不一致。

## 一、先看数据

- 共 **{n_cases}** 个案例，来自 **{n_images}** 张测试图
- 其中 **{n_q0}** 张图的 `q_sum = 0`（光照/模糊/对比度三项全不合格）

这一点很重要：本批案例的绝大部分来自质量最差的图。标注时如果**先看质量分再判断**，
容易把一切都归为 `poor_quality`。建议**先只看图下判断，再看质量分做二次确认**。

## 二、漏断（missing）的五个标签

判定顺序建议由上往下，命中即停：

| 标签 | 判据 | 边界说明 |
|---|---|---|
| **`lesion`** | 断口处存在明确的病灶（出血点、渗出、玻璃膜疣等）遮挡血管 | 必须是**可见的局部病变**，不是整体发暗 |
| **`crossing`** | 断口发生在两条血管交叉/分叉处 | 看 GT 是否有交叉；单纯弯曲不算 |
| **`thin_low_contrast`** | 断口处的血管**细且**与背景对比度低 | 「细」建议：管径 < 5 px（r2048 下 GT 半径中位约 6 px）；「低对比度」看局部灰阶差是否明显弱于周边血管 |
| **`poor_quality`** | 整张图整体质量差，血管普遍难辨 | 用于**无法归入上面三类**的全局性问题；如果能归到具体病灶/交叉，优先用前三类 |
| **`other`** | 以上都不合适 | 请在 note 列写一句原因 |

## 三、桥接（bridge）的三个标签

| 标签 | 判据 |
|---|---|
| **`unlabeled_vessel`** | 该处**确实是血管**（原图上能看出血管结构），但 GT 没有标注 → **GT 漏标** |
| **`false_bridge`** | 该处**不是血管**（噪声、病灶边缘、反光），模型凭空连了一条 |
| **`unsure`** | 无法判断。请在 note 列写为什么 |

**这一类最关键**：如果大量桥接被判为 `unlabeled_vessel`，就直接说明
**GT 本身不完整，clDice 惩罚了「实际上正确」的预测**——这是报告讨论的核心论据。

## 四、操作建议

1. 按 `review_sheet.csv` 逐行打开 `image_path`（每张图是三面板：原图 | GT | 原图+预测叠加）
2. **先不看 `q_sum` 列**，只在图上判断，填 `label`
3. 填完再看 `q_sum`，如果判成 `thin_low_contrast` 但 `q_sum=0`，回头想想是否该是 `poor_quality`
4. 拿不准就填 `other` / `unsure` 并在 note 写原因，**不要猜**

## 五、与 A 的协作

- C 填 `labels_C.csv`，A 填 `labels_A.csv`，**互不查看**
- 两份都完成后，用 `scripts/c_failure_summary.py` 算 Cohen's kappa
- 分歧项讨论后填 `labels_final.csv`
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 C6 标注模板与审查清单")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的 labels_C.csv（会丢失已填内容）")
    args = ap.parse_args()

    base = paths.results_root() / "failure"
    if not base.exists():
        raise SystemExit(f"{base} 不存在；先运行 scripts/c_failure_cases.py")
    cases = load_cases()

    # 1) 审查清单
    sheet = build_review_sheet(cases)
    sheet_path = base / "review_sheet.csv"
    sheet.to_csv(sheet_path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"已写出 {sheet_path}（{len(sheet)} 行）")

    # 2) labels_C.csv 模板（保护已有内容）
    lbl_path = base / "labels_C.csv"
    if lbl_path.exists() and not args.force:
        print(f"已存在，跳过（加 --force 覆盖）：{lbl_path}")
    else:
        build_labels_template(cases).to_csv(
            lbl_path, index=False, encoding="utf-8", lineterminator="\n")
        print(f"已写出 {lbl_path}（{len(cases)} 行，label 列待填）")

    # 3) labels_A.csv 模板（给 A 用，同样留空）
    la_path = base / "labels_A.csv"
    if not la_path.exists():
        build_labels_template(cases).to_csv(
            la_path, index=False, encoding="utf-8", lineterminator="\n")
        print(f"已写出 {la_path}（给 A 的空白模板）")

    # 4) 判据说明
    guide = GUIDE.format(
        n_cases=len(cases),
        n_images=cases.image_id.nunique(),
        n_q0=int((sheet.get("q_sum", pd.Series(dtype=float)) == 0).sum()) if "q_sum" in sheet else 0,
    )
    guide_path = base / "REVIEW_GUIDE.md"
    guide_path.write_text(guide, encoding="utf-8")
    print(f"已写出 {guide_path}")

    # 5) 打印概览
    print("\n=== 待标注概览 ===")
    print(cases.groupby("type").size().to_string())
    print()
    print(f"涉及 {cases.image_id.nunique()} 张图，"
          f"{cases.run_id.nunique()} 个配置")


if __name__ == "__main__":
    main()
