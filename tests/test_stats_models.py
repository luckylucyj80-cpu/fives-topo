"""
C2 统计模型测试（合成 all_metrics 表，不依赖真实数据）
"""
import numpy as np
import pandas as pd
import pytest

from fivestopo.stats import models as sm


def _synthetic(n_images: int = 60, seed: int = 0) -> pd.DataFrame:
    """造一张 2 模型 × 2 损失 × 3 种子的表，人为让 dicecl 的拓扑指标更好"""
    rng = np.random.default_rng(seed)
    rows = []
    for model in ("unet", "frunet"):
        for loss in ("dice", "dice_cldice"):
            for seed_ in (1, 2, 3):
                for i in range(n_images):
                    gain = 0.03 if loss == "dice_cldice" else 0.0
                    rows.append({
                        "run_id": f"{model}_{loss}_s{seed_}", "kind": "model",
                        "model": model, "loss": loss, "alpha": 0.5, "k": 7,
                        "res": "r1024", "mode": "patch", "seed": seed_,
                        "image_id": f"test_{i:03d}_A", "disease": "A",
                        "q_illum": 1, "q_blur": 1, "q_contrast": 1, "q_sum": 3,
                        "cldice": 0.90 + gain + rng.normal(0, 0.01),
                        "dice": 0.95 + rng.normal(0, 0.005),
                        "b0_err": 50 - (20 if loss == "dice_cldice" else 0) + rng.normal(0, 3),
                        "b1_err": 5 + rng.normal(0, 1),
                        "bm_err": 60 - (25 if loss == "dice_cldice" else 0) + rng.normal(0, 4),
                        "ep_diff": 100 - (55 if loss == "dice_cldice" else 0) + rng.normal(0, 5),
                        "thin_sens": 0.88 + (0.04 if loss == "dice_cldice" else 0) + rng.normal(0, 0.01),
                    })
    return pd.DataFrame(rows)


def test_select_main_averages_seeds_and_excludes_fake():
    df = _synthetic()
    df = pd.concat([df, df.assign(kind="fake", is_fake=True)], ignore_index=True)
    cfg = sm.StatsConfig(res_main="r1024", alpha=0.5, k=7)
    out = sm.select_main(df, cfg)
    # 2 模型 × 2 损失 × 60 图 = 240 行（假 run 被排除）
    assert len(out) == 240
    assert set(out["model"]) == {"unet", "frunet"}
    assert set(out["loss"]) == {"dice", "dice_cldice"}


def test_select_main_respects_filters():
    df = _synthetic()
    out = sm.select_main(df, sm.StatsConfig(res_main="r2048"))
    assert out.empty


def test_paired_diff_detects_design_effect():
    df_img = sm.select_main(_synthetic(), sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    d = sm.paired_diff(df_img, "cldice", "unet")
    assert len(d) == 60
    assert d.mean() == pytest.approx(0.03, abs=0.01)


def test_paired_diff_aligns_on_image_id():
    df = _synthetic()
    # 删掉 dice 组的一张图，配对后应只剩 59 张
    df = df[~((df["loss"] == "dice") & (df["image_id"] == "test_000_A"))]
    df_img = sm.select_main(df, sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    d = sm.paired_diff(df_img, "cldice", "unet")
    assert len(d) == 59


def test_build_contrasts_detects_gain_and_holm():
    df_img = sm.select_main(_synthetic(), sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    out = sm.build_contrasts(df_img, sm.StatsConfig(n_boot=300, seed=2024))
    assert len(out) == 2 * len(sm.CONTRAST_METRICS)   # 2 模型 × 7 指标
    assert "holm_p" in out.columns
    cl = out[(out["model"] == "unet") & (out["metric"] == "cldice")].iloc[0]
    assert cl["mean_diff"] > 0.02
    assert cl["ci_low"] > 0
    ep = out[(out["model"] == "unet") & (out["metric"] == "ep_diff")].iloc[0]
    assert ep["mean_diff"] < 0      # dicecl 断点更少


def test_success_check_flags_designed_success():
    df_img = sm.select_main(_synthetic(), sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    contrasts = sm.build_contrasts(df_img, sm.StatsConfig(n_boot=300, seed=2024))
    checks = sm.success_check(contrasts)
    assert len(checks) == 2
    for c in checks:
        assert c["gain_ok"] is True
        assert c["dice_ok"] is True
        assert c["success"] is True


def test_success_check_fails_when_no_gain():
    df = _synthetic()
    # 抹掉 dicecl 的增益
    df.loc[df["loss"] == "dice_cldice", "cldice"] -= 0.03
    df_img = sm.select_main(df, sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    contrasts = sm.build_contrasts(df_img, sm.StatsConfig(n_boot=300, seed=2024))
    checks = sm.success_check(contrasts)
    assert all(c["success"] is False for c in checks)


def test_h1_test_runs_on_synthetic():
    df_img = sm.select_main(_synthetic(), sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    out = sm.h1_test(df_img, sm.StatsConfig(n_boot=200, seed=2024))
    assert "cldice" in out
    r = out["cldice"]
    assert np.isfinite(r["loss_effect"])
    assert np.isfinite(r["diff"])
    assert r["loss_effect"] > r["struct_effect"]   # 设计上损失效应远大于结构效应


def test_fit_mixed_returns_expected_columns():
    df_img = sm.select_main(_synthetic(), sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    out = sm.fit_mixed(df_img, "cldice")
    assert list(out.columns) == ["term", "coef", "ci_low", "ci_high", "p"]
    # 合成数据里疾病/质量全恒定，模型可能退化；只要求不抛异常且列正确
    assert isinstance(out, pd.DataFrame)


def test_structural_contrast_runs():
    df_img = sm.select_main(_synthetic(), sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    out = sm.build_structural_contrasts(df_img, sm.StatsConfig(n_boot=100, seed=1))
    assert not out.empty
    assert set(out["loss"]) == {"dice", "dice_cldice"}


def test_resolution_analysis_empty_without_res_column():
    df = _synthetic().drop(columns=["res"])
    assert sm.resolution_analysis(df).empty


def test_seed_variability_multiple_metrics():
    """C9 的 table1 需要多个指标的均值 ± 种子间标准差，不能只有 clDice"""
    df = _synthetic()
    out = sm.seed_variability(df)
    assert not out.empty
    for m in ("cldice", "dice", "ep_diff", "thin_sens"):
        assert f"{m}_mean" in out.columns
        assert f"{m}_std" in out.columns
    assert "n_seeds" in out.columns
    assert len(out) == 4          # 2 模型 × 2 损失
    assert set(out["n_seeds"]) == {3}


def test_seed_variability_empty_and_missing_columns():
    assert sm.seed_variability(pd.DataFrame()).empty
    assert sm.seed_variability(pd.DataFrame({"model": ["unet"], "loss": ["dice"]})).empty


def test_seed_variability_contaminated_by_fake_rows():
    """假 run 混入会让 clDice 虚高（真实情况：假 run 约 0.99、真 run 约 0.90）"""
    df = _synthetic()
    fake = df.copy()
    fake["kind"] = "fake"
    fake["cldice"] = 0.999
    mixed = pd.concat([df, fake], ignore_index=True)
    real_only = sm.seed_variability(mixed[mixed["kind"] != "fake"])
    contaminated = sm.seed_variability(mixed)
    assert real_only["cldice_mean"].max() < contaminated["cldice_mean"].max()


def test_disease_quality_uses_mixed_model():
    """
    df_img 是重复测量（同一张图 4 行），必须用混合模型而不是 OLS。

    放在子进程里跑：statsmodels 的混合模型优化在本项目全量 pytest 上下文中
    会与前面加载的原生扩展（torch/MKL）冲突导致收集期崩溃，
    单独运行时正常。用独立进程验证，既不丢测试价值也不影响全量。
    """
    import subprocess
    import sys

    code = (
        "import pandas as pd;"
        "from fivestopo.stats import models as sm;"
        "import tests.test_stats_models as T;"
        "df=T._synthetic();"
        "df['disease']=(df.index%4).map({0:'A',1:'D',2:'G',3:'N'});"
        "df['q_illum']=(df.index%2).astype(int);"
        "df['q_blur']=(df.index%3==0).astype(int);"
        "df['q_contrast']=(df.index%5==0).astype(int);"
        "img=sm.select_main(df, sm.StatsConfig(res_main='r1024', alpha=0.5, k=7));"
        "out=sm.disease_quality(img);"
        "assert not out.empty, 'empty';"
        "assert out['term'].str.startswith('C(disease').all();"
        "assert 'no_quality_mixed' in set(out['model']);"
        "print('OK')"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout


def test_holm_scope_global_vs_within_model():
    """hol_m_scope=global 时全部检验统一校正，within_model 时每模型内单独校正"""
    df_img = sm.select_main(_synthetic(), sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    g = sm.build_contrasts(df_img, sm.StatsConfig(n_boot=200, seed=1, holm_scope="global"))
    w = sm.build_contrasts(df_img, sm.StatsConfig(n_boot=200, seed=1, holm_scope="within_model"))
    n = sm.build_contrasts(df_img, sm.StatsConfig(n_boot=200, seed=1, holm_scope="none"))
    assert len(g) == len(w) == len(n) == 14
    # global 校正的检验数更多，校正后 p 值不会更小
    assert (g["holm_p"].fillna(0) >= w["holm_p"].fillna(0) - 1e-12).all()
    # none 等价于原始 p
    assert np.allclose(n["holm_p"], n["wilcoxon_p"], equal_nan=True)


def test_holm_scope_invalid_raises():
    df_img = sm.select_main(_synthetic(), sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    with pytest.raises(ValueError):
        sm.build_contrasts(df_img, sm.StatsConfig(n_boot=10, holm_scope="bogus"))


def test_success_check_uses_configurable_thresholds():
    """阈值来自 StatsConfig，与预注册第 5 节对应，可覆盖"""
    df_img = sm.select_main(_synthetic(), sm.StatsConfig(res_main="r1024", alpha=0.5, k=7))
    contrasts = sm.build_contrasts(df_img, sm.StatsConfig(n_boot=200, seed=2024))
    # 默认 0.02：合成数据增益约 0.03，应通过
    strict_pass = sm.success_check(contrasts, sm.StatsConfig())
    assert all(c["gain_ok"] for c in strict_pass)
    # 把门槛提到 0.5，同样数据应全部不达标
    strict_fail = sm.success_check(
        contrasts, sm.StatsConfig(cldice_gain_min=0.5, dice_drop_max=0.005))
    assert all(not c["gain_ok"] for c in strict_fail)
    # 每行都带回实际使用的判据
    assert all("clDice≥" in c["thresholds"] for c in strict_pass)


def test_statsconfig_describe_mentions_thresholds():
    s = sm.StatsConfig().describe()
    assert "clDice≥" in s and "Dice 下降≤" in s and "holm=" in s
