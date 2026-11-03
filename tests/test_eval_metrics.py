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


def test_betti_matching_missing_library_returns_nan(monkeypatch):
    monkeypatch.setattr(topo, "betti_matching_available", lambda: False)
    assert math.isnan(topo.betti_matching_error(_bar(), _bar()))


needs_bm = pytest.mark.skipif(not topo.betti_matching_available(), reason="未安装 betti_matching")


@needs_bm
def test_betti_matching_synthetic():
    """与自身比较为 0；切断一处多 1 个连通域；圆环对横线多 1 个环且横线与圆环不重叠"""
    bar = _bar()
    broken = bar.copy()
    broken[:, 30:34] = False
    assert topo.betti_matching_error(bar, bar) == 0
    assert topo.betti_matching_error(broken, bar) == 1
    assert topo.betti_matching_error(_ring(), _ring()) == 0
    assert topo.betti_matching_error(_ring(), bar) >= 1


@needs_bm
def test_betti_matching_uses_8_connectivity_and_border():
    """对角线是一个连通域（前景 8 邻域）；碰到图像边缘的血管也正常计数"""
    diag = np.zeros((64, 64), bool)
    diag[np.arange(10, 40), np.arange(10, 40)] = True
    assert topo.betti_matching_error(diag, diag) == 0
    edge = np.zeros((64, 64), bool)
    edge[30:35, :] = True                   # 横穿整张图
    broken = edge.copy()
    broken[:, 30:34] = False
    assert topo.betti_matching_error(edge, edge) == 0
    assert topo.betti_matching_error(broken, edge) == 1


def test_fill_small_holes():
    m = np.ones((40, 40), bool)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False   # 外部背景
    m[5, 5] = False                                    # 1 像素针孔
    m[10:13, 10:13] = False                            # 9 像素孔
    m[20:30, 20:30] = False                            # 100 像素的真环
    out = topo.fill_small_holes(m)
    assert out[5, 5] and out[11, 11] and not out[25, 25]
    assert not out[0, 0]                               # 外部背景不填
    assert topo.betti1(m) == 3 and topo.betti1(out) == 1


def test_pinholes_do_not_count_as_loops():
    bar = _bar(thick=9)
    holed = bar.copy()
    holed[32, 20] = holed[32, 40] = False   # GT 里的两个针孔
    out = mt.compute_all(bar.astype(np.float32), 0.5, holed, FULL, CFG)
    assert out["b1_gt"] == 0 and out["b1_err"] == 0
