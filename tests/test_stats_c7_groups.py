"""
C7 三个子步骤的单元测试：按疾病 / 质量分层的 clDice 收益、GT 碎片数相关

用合成表构造已知差值，验证分组、配对与方向。
"""
import numpy as np
import pandas as pd
import pytest

from fivestopo.stats.models import (StatsConfig, cldice_gain_by_group,
                                    gain_vs_gt_fragmentation)


def _make_df(per_group=4, gain=0.01):
    """2 个模型 × 2 种损失 × 若干图；dice_cldice 比 dice 高 gain"""
    rows = []
    groups = ["A", "D", "G", "N"]
    for model in ("unet", "frunet"):
        for i in range(per_group * len(groups)):
            g = groups[i % len(groups)]
            img = f"img{i}"
            base = 0.90 + 0.001 * i
            for loss, delta in (("dice", 0.0), ("dice_cldice", gain)):
                rows.append({
                    "kind": "model", "mode": "patch", "res": "r2048",
                    "model": model, "loss": loss, "seed": 1,
                    "image_id": img, "disease": g, "q_sum": 3 if i % 2 else 1,
                    "q_illum": 1, "q_blur": 1, "q_contrast": 1,
                    "cldice": base + delta, "dice": base,
                })
    return pd.DataFrame(rows)


def test_gain_by_disease_covers_all_groups():
    df = _make_df()
    out = cldice_gain_by_group(df, StatsConfig(n_boot=100), group_by="disease")
    assert set(out["group"]) == {"A", "D", "G", "N"}
    assert set(out["model"]) == {"unet", "frunet"}


def test_gain_by_disease_recovers_known_delta():
    """构造的差值 +0.01 应被还原（bootstrap 均值即点估计）"""
    df = _make_df(gain=0.01)
    out = cldice_gain_by_group(df, StatsConfig(n_boot=100), group_by="disease")
    assert np.allclose(out["mean_diff"], 0.01, atol=1e-9)


def test_gain_by_disease_counts_images():
    df = _make_df(per_group=4)
    out = cldice_gain_by_group(df, StatsConfig(n_boot=100), group_by="disease")
    assert (out["n_images"] == 4).all()


def test_gain_by_disease_zero_gain_detected():
    df = _make_df(gain=0.0)
    out = cldice_gain_by_group(df, StatsConfig(n_boot=100), group_by="disease")
    assert np.allclose(out["mean_diff"], 0.0, atol=1e-12)


def test_gain_by_quality_splits_good_and_poor():
    df = _make_df()
    out = cldice_gain_by_group(df, StatsConfig(n_boot=100), group_by="q_sum3")
    assert set(out["group"]) == {"good", "poor"}


def test_gain_by_quality_counts_sum_to_total():
    """good + poor 的图数应等于全部图数"""
    df = _make_df(per_group=5)      # 20 张图，q_sum 交替 → 各 10 张
    out = cldice_gain_by_group(df, StatsConfig(n_boot=100), group_by="q_sum3")
    total = out.groupby("model")["n_images"].sum()
    assert (total == 20).all()


def test_gain_by_group_missing_column_returns_empty():
    df = _make_df()
    out = cldice_gain_by_group(df, StatsConfig(n_boot=100), group_by="nonexistent")
    assert out.empty


def test_gain_by_group_empty_input():
    out = cldice_gain_by_group(pd.DataFrame(), StatsConfig(n_boot=100))
    assert out.empty


def test_gain_by_group_requires_both_loss_arms():
    """只有 dice 一臂时无法配对，应返回空表"""
    df = _make_df()
    only_dice = df[df["loss"] == "dice"]
    out = cldice_gain_by_group(only_dice, StatsConfig(n_boot=100), group_by="disease")
    assert out.empty


def test_gain_vs_fragmentation_returns_rows():
    df = _make_df(per_group=10)
    topo = pd.DataFrame({
        "image_id": sorted(df["image_id"].unique()),
        "split": "test",
        "b0_gt": np.arange(len(df["image_id"].unique())) % 5 + 1,
        "n_small_frag": np.arange(len(df["image_id"].unique())) % 3,
    })
    out = gain_vs_gt_fragmentation(df, topo, model="unet")
    assert set(out["x_var"]) == {"b0_gt", "n_small_frag"}
    assert (out["n"] > 0).all()


def test_gain_vs_fragmentation_insufficient_data():
    df = _make_df(per_group=1)
    topo = pd.DataFrame({"image_id": ["img0"], "b0_gt": [3], "n_small_frag": [1]})
    out = gain_vs_gt_fragmentation(df, topo)
    assert out.empty
