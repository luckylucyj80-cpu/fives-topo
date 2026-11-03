"""测试指标库（任务 A8，SPEC 5.1）；64×64 合成图"""
import math

import numpy as np
import pytest

from fivestopo.eval import metrics as mt
from fivestopo.eval import topology as topo

FULL = np.ones((64, 64), dtype=bool)
CFG = {"thin_radius_px": {"r2048": 2.0}, "radius_bins_px_r2048": [0, 1.5, 2.5, 3.5, 5.0, 1000]}


def _bar(thick=5, row=32):
    m = np.zeros((64, 64), dtype=bool)
    m[row - thick // 2:row + thick // 2 + 1, 8:56] = True
    return m


def _ring():
    yy, xx = np.mgrid[:64, :64]
    r = np.sqrt((yy - 32) ** 2 + (xx - 32) ** 2)
    return (r >= 15) & (r <= 20)


def test_self_comparison_is_perfect():
    bar = _bar()
    out = mt.compute_all(bar.astype(np.float32), 0.5, bar, FULL, CFG)
    assert set(out) == set(mt.METRIC_COLUMNS)
    assert out["dice"] == 1 and out["cldice"] == 1 and out["sens"] == 1 and out["spec"] == 1
    for k in ("b0_err", "b1_err", "ep_diff"):
        assert out[k] == 0
    assert out["thin_sens"] == 1 or math.isnan(out["thin_sens"])


def test_broken_bar():
    bar = _bar()
    pred = bar.copy()
    pred[:, 30:34] = False
    out = mt.compute_all(pred.astype(np.float32), 0.5, bar, FULL, CFG)
    assert out["b0_pred"] == 2 and out["b0_gt"] == 1 and out["b0_err"] == 1
    assert out["ep_diff"] == 2
    assert out["cldice"] < 1 and out["dice"] < 1


def test_ring_betti1():
    out = mt.compute_all(_ring().astype(np.float32), 0.5, _ring(), FULL, CFG)
    assert out["b1_pred"] == 1 and out["b1_gt"] == 1 and out["b1_err"] == 0


def test_thin_sensitivity_only_sees_thin_vessels():
    thick, thin = _bar(thick=9, row=16), _bar(thick=1, row=48)   # 半径约 5 和 1
    gt = thick | thin
    skel, radius = topo.skeleton_radius(gt)
    miss_thin = mt.thin_sensitivity(thick, skel, radius, 2.0)
    miss_thick = mt.thin_sensitivity(thin, skel, radius, 2.0)
    assert miss_thin == 0 and miss_thick == 1


def test_recall_by_radius():
    thick, thin = _bar(thick=9, row=16), _bar(thick=1, row=48)
    gt = thick | thin
    skel, radius = topo.skeleton_radius(gt)
    rec = mt.recall_by_radius(thin, skel, radius, CFG["radius_bins_px_r2048"])
    assert len(rec) == 5
    assert rec[0] == 1                       # 半径 1 的细线全部召回
    assert rec[3] == 0                       # 半径 5 的粗线落在 (3.5, 5.0] 档，全部漏掉
    assert math.isnan(rec[4])                # 没有半径 > 5 的骨架


def test_fov_is_applied():
    bar = _bar()
    fov = np.zeros_like(FULL)
    fov[:, :32] = True
    pred = bar.copy()
    pred[:, 40:] = False                    # 只在 FOV 外有差别
    out = mt.compute_all(pred.astype(np.float32), 0.5, bar, fov, CFG)
    assert out["dice"] == 1


def test_binarize():
    prob = np.array([[0.2, 0.5], [0.7, 0.9]], np.float32)
    fov = np.array([[True, True], [True, False]])
    assert mt.binarize(prob, 0.5, fov).tolist() == [[False, True], [True, False]]


def test_empty_denominators():
    empty = np.zeros((64, 64), bool)
    assert mt.dice(empty, empty) == 0
    assert mt.cldice(empty, _bar()) == 0
    assert math.isnan(mt.sens(_bar(), empty))
    s, r = topo.skeleton_radius(empty)
    assert math.isnan(mt.thin_sensitivity(_bar(), s, r, 2.0))


def test_gt_cache_gives_same_result():
    bar = _bar()
    pred = bar.copy()
    pred[:, 30:34] = False
    a = mt.compute_all(pred.astype(np.float32), 0.5, bar, FULL, CFG)
    b = mt.compute_all(pred.astype(np.float32), 0.5, bar, FULL, CFG, gt_cache=topo.skeleton_radius(bar))
    assert a.keys() == b.keys()
    for k in a:
        assert (a[k] == b[k]) or (math.isnan(a[k]) and math.isnan(b[k]))


def test_betti_matching_missing_library_returns_nan():
    if topo.betti_matching_available():
        pytest.skip("已安装 betti_matching")
    assert math.isnan(topo.betti_matching_error(_bar(), _bar()))
