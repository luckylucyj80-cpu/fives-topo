"""测试数据划分（任务 A3）"""
import hashlib

import numpy as np
import pandas as pd
import pytest

from fivestopo.data import splits as sp


def _fake_meta(seed=0):
    """造一份结构与 FIVES 相同的元数据：训练 600（每类 150）、测试 200（每类 50），q_sum 不均衡"""
    rng = np.random.default_rng(seed)
    rows = []
    for split, per_class in (("train", 150), ("test", 50)):
        n = 0
        for d in "ADGN":
            for _ in range(per_class):
                n += 1
                q = int(rng.choice(4, p=[0.05, 0.07, 0.15, 0.73]))
                rows.append({"image_id": f"{split}_{n:03d}_{d}", "official_split": split,
                             "disease": d, "q_sum": q})
    return pd.DataFrame(rows)


def test_allocate_sums_exactly():
    counts = {("A", 3): 129, ("A", 2): 18, ("D", 0): 1, ("G", 0): 17, ("N", 3): 145}
    quota = sp.allocate(counts, 31)
    assert sum(quota.values()) == 31
    for k, c in counts.items():
        assert abs(quota[k] - c * 31 / sum(counts.values())) < 1


def test_allocate_rejects_too_many():
    with pytest.raises(ValueError):
        sp.allocate({"a": 2}, 3)


def test_make_splits_sizes_and_no_overlap():
    meta = _fake_meta()
    s = sp.make_splits(meta)
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (540, 60, 200)
    assert sp.check_splits(meta, s) == []


def test_val_is_stratified():
    """每类疾病正好 15 张；每个"疾病 × q_sum"层抽到的数量与按比例的期望相差不到 1"""
    meta = _fake_meta()
    s = sp.make_splits(meta)
    train = meta[meta["official_split"] == "train"]
    val = train[train["image_id"].isin(s["val"])]
    exp = train.groupby(["disease", "q_sum"]).size() * 60 / 600
    got = val.groupby(["disease", "q_sum"]).size().reindex(exp.index, fill_value=0)
    assert ((got - exp).abs() < 1).all()
    assert val["disease"].value_counts().to_dict() == {"A": 15, "D": 15, "G": 15, "N": 15}


def test_deterministic(tmp_path):
    """同样的元数据得到完全相同的文件（三人比对 md5 的依据）"""
    meta = _fake_meta()
    p1 = sp.write_splits(sp.make_splits(meta), tmp_path / "a")
    p2 = sp.write_splits(sp.make_splits(meta.sample(frac=1, random_state=1)), tmp_path / "b")
    for name in sp.SPLIT_NAMES:
        h1 = hashlib.md5(p1[name].read_bytes()).hexdigest()
        h2 = hashlib.md5(p2[name].read_bytes()).hexdigest()
        assert h1 == h2, name


def test_different_seed_differs():
    meta = _fake_meta()
    assert sp.make_splits(meta, seed=1)["val"] != sp.make_splits(meta, seed=2)["val"]


def test_check_splits_detects_leak():
    meta = _fake_meta()
    s = sp.make_splits(meta)
    s["val"] = s["val"] + [s["test"][0]]
    problems = sp.check_splits(meta, s)
    assert any("重叠" in p for p in problems)
    assert any("混入" in p for p in problems)


def test_distribution_table():
    meta = _fake_meta()
    t = sp.distribution_table(meta, sp.make_splits(meta))
    assert t["split"].unique().tolist() == ["train", "val", "test"]
    assert t.groupby("split")["total"].sum().to_dict() == {"test": 200, "train": 540, "val": 60}
