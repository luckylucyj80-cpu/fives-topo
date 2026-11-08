"""
C2 bootstrap / 统计推断基础测试（合成数据）
"""
import math

import numpy as np
import pytest

from fivestopo.stats.bootstrap import (
    bootstrap_mean_ci,
    diff_of_abs_effects_ci,
    holm_adjust,
    wilcoxon_p,
)


def test_bootstrap_ci_covers_truth():
    # 已知真值 2.0，样本量足够大时 CI 应覆盖
    rng = np.random.default_rng(0)
    x = rng.normal(2.0, 1.0, 500)
    mean, lo, hi = bootstrap_mean_ci(x, n_boot=2000, seed=2024)
    assert lo < 2.0 < hi
    assert lo < mean < hi


def test_bootstrap_ci_constant():
    x = np.full(50, 3.5)
    mean, lo, hi = bootstrap_mean_ci(x, n_boot=200, seed=1)
    assert mean == pytest.approx(3.5)
    assert lo == pytest.approx(3.5)
    assert hi == pytest.approx(3.5)


def test_bootstrap_ci_empty():
    m, lo, hi = bootstrap_mean_ci(np.array([]), n_boot=10)
    assert all(math.isnan(v) for v in (m, lo, hi))


def test_bootstrap_ci_ignores_nan():
    x = np.array([1.0, 2.0, np.nan, 3.0])
    m, _, _ = bootstrap_mean_ci(x, n_boot=100, seed=1)
    assert m == pytest.approx(2.0)


def test_wilcoxon_p_significant_shift():
    rng = np.random.default_rng(1)
    d = rng.normal(0.5, 0.2, 100)
    p = wilcoxon_p(d)
    assert 0 <= p < 0.01


def test_wilcoxon_p_nan_on_zero_or_short():
    assert math.isnan(wilcoxon_p(np.zeros(10)))
    assert math.isnan(wilcoxon_p(np.array([1.0])))


def test_holm_adjust_monotone_and_nan_preserved():
    raw = [0.001, 0.02, 0.04, 0.9, float("nan")]
    adj = holm_adjust(raw)
    assert math.isnan(adj[4])
    assert adj[0] <= adj[1] <= adj[2] <= adj[3]
    assert adj[0] >= raw[0]
    assert all(0 <= v <= 1 for v in adj[:4])


def test_diff_of_abs_effects_ci():
    rng = np.random.default_rng(2)
    a = rng.normal(1.0, 0.2, 300)     # |效应A| 约 1
    b = rng.normal(0.3, 0.2, 300)     # |效应B| 约 0.3
    point, lo, hi = diff_of_abs_effects_ci(a, b, n_boot=1000, seed=2024)
    assert point > 0
    assert lo > 0                      # A 明显大于 B，CI 下限应大于 0
    assert lo < point < hi


def test_diff_of_abs_effects_ci_empty():
    p, lo, hi = diff_of_abs_effects_ci(np.array([]), np.array([]))
    assert all(math.isnan(v) for v in (p, lo, hi))
