"""
C8 一致性分析的单元测试

重点覆盖两个「不报错但结果全空」的坑：
1. pingouin 的 Type 名称是 ICC(A,1) 而不是 "ICC2"，CI 列名是 CI95 而不是 "CI95%"
2. 配置名用短写法（dicecl），与指标表用的全名（dice_cldice）不同
"""
import math

import numpy as np
import pandas as pd
import pytest

from fivestopo.clinical import agreement as ag


def _pair(n=30, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    gt = rng.normal(1.47, 0.05, n)
    pred = gt + rng.normal(0, noise, n)
    return pred, gt


# ---------------- bland_altman ----------------

def test_bland_altman_bias_and_loa():
    pred, gt = _pair(noise=0.0, n=10)
    ba = ag.bland_altman(pred, gt)
    assert ba["n"] == 10
    assert abs(ba["bias"]) < 1e-12          # 无噪声时 bias 为 0
    assert abs(ba["sd"]) < 1e-12


def test_bland_altman_known_offset():
    gt = np.arange(10, dtype=float)
    pred = gt + 2.0
    ba = ag.bland_altman(pred, gt)
    assert abs(ba["bias"] - 2.0) < 1e-12
    assert abs(ba["sd"]) < 1e-12
    assert abs(ba["loa_low"] - 2.0) < 1e-12 and abs(ba["loa_high"] - 2.0) < 1e-12


def test_bland_altman_ignores_nan():
    gt = np.array([1.0, 2.0, 3.0, np.nan])
    pred = np.array([1.1, 2.1, np.nan, 4.0])
    ba = ag.bland_altman(pred, gt)
    assert ba["n"] == 2


def test_bland_altman_too_few_points():
    ba = ag.bland_altman(np.array([1.0]), np.array([1.0]))
    assert ba["n"] == 1 and math.isnan(ba["bias"])


# ---------------- icc21 ----------------

def test_icc21_high_agreement():
    """几乎相同的两组测量，ICC 应接近 1"""
    pred, gt = _pair(n=50, noise=1e-4)
    icc, lo, hi = ag.icc21(pred, gt)
    assert np.isfinite(icc) and icc > 0.95
    # pingouin 的 CI95 只保留两位小数，icc 可能因舍入略微高于 hi（如 0.9999976 vs 1.0），
    # 用容差比较而不是严格不等
    assert lo - 0.01 <= icc <= hi + 0.01


def test_icc21_uses_correct_pingouin_type():
    """
    回归测试：早期版本按任务书字面找 Type == "ICC2"，pingouin 里没有这一行，
    异常被 except 吞掉后返回 nan —— 不报错但结果全空。
    这里直接断言 ICC 是有限值，防止再退化成全 nan。
    """
    pred, gt = _pair(n=30, noise=0.02)
    icc, _, _ = ag.icc21(pred, gt)
    assert np.isfinite(icc), "ICC 为 nan，很可能是 pingouin 的 Type 名称又对不上了"


def test_icc21_type_constant_is_pingouin_style():
    """锁住 Type 名称的字面值，pingouin 升级改了名字时这条会先失败"""
    assert ag.ICC21_TYPE == "ICC(A,1)"


def test_icc21_ci_is_a_pair_not_nan():
    """CI 列名是 CI95（不是 CI95%），解析失败会返回 nan"""
    pred, gt = _pair(n=40, noise=0.02)
    _, lo, hi = ag.icc21(pred, gt)
    assert np.isfinite(lo) and np.isfinite(hi)
    assert lo <= hi


def test_icc21_constant_series_does_not_crash():
    """
    方差为 0 时 pingouin 会发 RuntimeWarning 并算出 nan，
    我们的契约是「返回 nan 而不是抛异常」——不中断整条 C8 流水线。
    """
    pred = np.full(16, 3.0)
    gt = np.arange(16, dtype=float)
    icc, lo, hi = ag.icc21(pred, gt)
    assert math.isnan(icc)
    assert math.isnan(lo) and math.isnan(hi)


def test_build_icc_table_handles_constant_param():
    """
    某个参数在所有图上恒定（如某些退化图）时，该参数应是 nan，
    但不能让整张表崩掉、也不能影响其他参数。
    """
    n = 6
    gt = pd.DataFrame({
        "image_id": [f"i{k}" for k in range(n)],
        "fd": np.linspace(1.4, 1.5, n),
        "density": [0.1] * n,                 # 恒定 -> ICC 必为 nan
        "n_branch": np.arange(n, dtype=float),
        "n_end": np.arange(n, dtype=float) * 2,
    })
    out = ag.build_icc_table({"unet+dice": gt.copy()}, gt)
    assert len(out) == len(ag.ANALYSIS_PARAMS)
    fd_row = out[out["param"] == "fd"].iloc[0]
    assert np.isfinite(fd_row["icc"])          # 其他参数不受影响
    den_row = out[out["param"] == "density"].iloc[0]
    assert math.isnan(den_row["icc"])


def test_icc21_too_few_samples():
    icc, _, _ = ag.icc21(np.array([1.0, 2.0]), np.array([1.1, 2.1]))
    assert math.isnan(icc)


# ---------------- 配置名到 loss 全名的映射 ----------------

def test_loss_short_to_full_covers_config_names():
    """
    配置名（arm）用短写法 dicecl，指标表用全名 dice_cldice。
    fig5 曾因没做这个映射，导致 dice_cldice 那一排整排画成「无数据」。
    """
    from scripts.c_figures import LOSS_SHORT_TO_FULL  # noqa: PLC0415

    assert LOSS_SHORT_TO_FULL["dicecl"] == "dice_cldice"
    assert LOSS_SHORT_TO_FULL["dice"] == "dice"


def test_default_groups_use_short_loss_suffix():
    """DEFAULT_GROUPS 的键名应能被 partition('+') 解析出短写法"""
    for name in ag.DEFAULT_GROUPS:
        model, _, loss = name.partition("+")
        assert model in {"unet", "frunet"}
        assert loss in {"dice", "dicecl"}


# ---------------- seed_average / 表构建 ----------------

def test_seed_average_means_across_seeds():
    frames = [pd.DataFrame({"image_id": ["a", "b"], "fd": [1.0 + s, 2.0 + s],
                            "density": [0.1, 0.2], "n_branch": [10, 20],
                            "n_end": [5, 6], "tortuosity": [np.nan, np.nan]})
              for s in (0.0, 1.0, 2.0)]
    out = ag.seed_average(frames)
    assert len(out) == 2
    assert np.isclose(out.loc[out.image_id == "a", "fd"].iloc[0], 2.0)   # (1+2+3)/3


def test_seed_average_skips_missing_seeds():
    frames = [pd.DataFrame({"image_id": ["a"], "fd": [1.0], "density": [0.1],
                            "n_branch": [1], "n_end": [1], "tortuosity": [np.nan]}),
              None,
              pd.DataFrame({"image_id": ["a"], "fd": [3.0], "density": [0.3],
                            "n_branch": [3], "n_end": [3], "tortuosity": [np.nan]})]
    out = ag.seed_average(frames)
    assert np.isclose(out.loc[0, "fd"], 2.0)


def test_seed_average_empty():
    assert ag.seed_average([None, None]).empty


def test_analysis_params_excludes_tortuosity():
    """tortuosity 默认全 nan（SPEC 6.1 标为可选），不应进入分析"""
    assert "tortuosity" not in ag.ANALYSIS_PARAMS
    assert set(ag.ANALYSIS_PARAMS) == {"fd", "density", "n_branch", "n_end"}


def test_build_icc_table_shape():
    gt = pd.DataFrame({"image_id": ["a", "b", "c", "d"],
                       "fd": [1.0, 1.1, 1.2, 1.3], "density": [0.1] * 4,
                       "n_branch": [10, 11, 12, 13], "n_end": [5, 6, 7, 8]})
    groups = {"unet+dice": gt.copy()}
    out = ag.build_icc_table(groups, gt)
    assert set(out.columns) >= {"run_group", "param", "icc", "ci_low", "ci_high"}
    assert set(out["param"]) == set(ag.ANALYSIS_PARAMS)


def test_build_error_contrast_direction():
    """配置 a 更接近 GT 时，mean_diff 应为负、better 标为 dice_cldice"""
    gt = pd.DataFrame({"image_id": ["a", "b", "c", "d", "e"],
                       "fd": [1.0] * 5, "density": [0.1] * 5,
                       "n_branch": [10] * 5, "n_end": [5] * 5})
    close = gt.copy()
    close["fd"] = [1.01] * 5          # 误差 0.01
    far = gt.copy()
    far["fd"] = [1.10] * 5            # 误差 0.10
    groups = {"unet_dicecl": close, "unet_dice": far}
    out = ag.build_error_contrast(groups, gt, pairs=[("unet", "unet_dicecl", "unet_dice")])
    row = out[out["param"] == "fd"].iloc[0]
    assert row["mean_diff"] < 0
    assert row["better"] == "dice_cldice"
