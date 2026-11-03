"""
数据划分（任务 A3，SPEC 3.4）
test = 官方测试集 200 张；从官方训练集按"疾病 × q_sum"分层抽 10%（60 张）作 val；其余 540 张作 train
"""
from pathlib import Path

import numpy as np
import pandas as pd

from fivestopo.common import paths

SPLIT_NAMES = ("train", "val", "test")
VAL_FRACTION = 0.1
SEED = 2024
STRATA = ("disease", "q_sum")


def allocate(counts: dict, total: int) -> dict:
    """
    最大余数法：按各层样本数的比例分配 total 个名额，保证总数正好等于 total

    Args:
        counts: {层: 该层样本数}
        total: 要分配的总名额

    Returns:
        dict: {层: 分到的名额}；余数相同时按层的排序先后决定
    """
    n = sum(counts.values())
    if total > n:
        raise ValueError(f"要分配 {total} 个名额，但只有 {n} 个样本")
    keys = sorted(counts)
    exact = {k: counts[k] * total / n for k in keys}
    quota = {k: int(np.floor(exact[k])) for k in keys}
    left = total - sum(quota.values())
    by_remainder = sorted(keys, key=lambda k: (-(exact[k] - quota[k]), keys.index(k)))
    for k in by_remainder[:left]:
        quota[k] += 1
    return quota


def make_splits(meta: pd.DataFrame, val_fraction: float = VAL_FRACTION, seed: int = SEED) -> dict[str, list[str]]:
    """
    生成 train / val / test 三个集合的 image_id 列表

    Args:
        meta: metadata.csv 的内容（SPEC 3.3）
        val_fraction: 验证集占官方训练集的比例
        seed: 随机种子

    Returns:
        dict[str, list[str]]: {"train": [...], "val": [...], "test": [...]}，各列表按 image_id 排序，
        因此与 meta 的行顺序无关，三人生成的文件逐字节相同

    分两级分配名额：先按疾病分（每类疾病的验证集数量与其样本数成比例，FIVES 中各 15 张），
    再在每类疾病内部按 q_sum 用最大余数法分配，最后在每层内随机抽取。
    """
    official_train = meta[meta["official_split"] == "train"]
    test_ids = sorted(meta.loc[meta["official_split"] == "test", "image_id"])
    n_val = int(round(len(official_train) * val_fraction))

    disease_col, quality_col = STRATA
    by_disease = {d: g for d, g in official_train.groupby(disease_col)}
    disease_quota = allocate({d: len(g) for d, g in by_disease.items()}, n_val)

    rng = np.random.default_rng(seed)
    val_set = set()
    for d in sorted(by_disease):
        groups = {q: sorted(g["image_id"]) for q, g in by_disease[d].groupby(quality_col)}
        quota = allocate({q: len(v) for q, v in groups.items()}, disease_quota[d])
        for q in sorted(groups):
            if quota[q] > 0:
                val_set.update(rng.choice(groups[q], size=quota[q], replace=False).tolist())

    train_ids = sorted(official_train["image_id"])
    return {
        "train": [i for i in train_ids if i not in val_set],
        "val": [i for i in train_ids if i in val_set],
        "test": test_ids,
    }


def splits_dir() -> Path:
    """返回 data/processed/splits/"""
    return paths.processed_dir() / "splits"


def write_splits(splits: dict[str, list[str]], out_dir: Path | None = None) -> dict[str, Path]:
    """
    写出 {train,val,test}.csv，每个文件只有一列 image_id

    Args:
        splits: make_splits 的结果
        out_dir: 输出目录，默认 data/processed/splits/

    Returns:
        dict[str, Path]: {集合名: 文件路径}
    """
    out_dir = Path(out_dir) if out_dir is not None else splits_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name in SPLIT_NAMES:
        path = out_dir / f"{name}.csv"
        pd.DataFrame({"image_id": splits[name]}).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        written[name] = path
    return written


def check_splits(meta: pd.DataFrame, splits: dict[str, list[str]]) -> list[str]:
    """
    检查划分是否满足 SPEC 3.4，返回问题列表（空列表表示合格）
    """
    problems = []
    sets = {k: set(v) for k, v in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        both = sets[a] & sets[b]
        if both:
            problems.append(f"{a} 与 {b} 有重叠: {sorted(both)[:5]}")
    union = sets["train"] | sets["val"] | sets["test"]
    if union != set(meta["image_id"]):
        problems.append(f"三个集合合计 {len(union)} 张，与 metadata 的 {len(meta)} 张不一致")
    test_official = set(meta.loc[meta["official_split"] == "test", "image_id"])
    if sets["test"] != test_official:
        problems.append("test 集合不等于官方测试集")
    if any(i.startswith("test_") for i in sets["train"] | sets["val"]):
        problems.append("train 或 val 中混入了官方测试集图像")
    return problems


def distribution_table(meta: pd.DataFrame, splits: dict[str, list[str]]) -> pd.DataFrame:
    """
    各集合的"疾病 × q_sum"分布，用于 results/qc/split_distribution.csv

    Returns:
        pd.DataFrame: 列 split, disease, q_sum_0..q_sum_3, total
    """
    assign = {i: name for name, ids in splits.items() for i in ids}
    df = meta.assign(split=meta["image_id"].map(assign))
    table = (
        df.pivot_table(index=["split", "disease"], columns="q_sum", values="image_id",
                       aggfunc="count", fill_value=0)
        .reindex(columns=range(4), fill_value=0)
    )
    table.columns = [f"q_sum_{c}" for c in table.columns]
    table["total"] = table.sum(axis=1)
    table = table.reset_index()
    table["_order"] = table["split"].map({s: i for i, s in enumerate(SPLIT_NAMES)})
    return table.sort_values(["_order", "disease"]).drop(columns="_order").reset_index(drop=True)
