"""测试 GT 拓扑分析与阈值计算（任务 A6）；只用合成数组"""
import numpy as np
import pytest

from fivestopo.data import gt_analysis as gta


def _vessels():
    """两条粗细不同的横线 + 一个 2 像素的小碎片"""
    m = np.zeros((64, 64), dtype=bool)
    m[10:13, 5:60] = True      # 宽 3，半径约 2
    m[30:37, 5:60] = True      # 宽 7，半径约 4
    m[50:52, 50] = True        # 小碎片
    return m


def test_small_fragments():
    m = _vessels()
    assert gta.small_fragments(m) == 1
    assert gta.small_fragments(m, max_px=1000) == 3
    assert gta.small_fragments(np.zeros((8, 8), bool)) == 0


def test_analyze_gt_stats():
    m = _vessels()
    fov = np.ones_like(m)
    out = gta.analyze_gt(m, fov)
    s = out["stats"]
    assert s["b0_gt"] == 3 and s["b1_gt"] == 0 and s["n_small_frag"] == 1
    assert s["vessel_px"] == int(m.sum()) and s["fov_px"] == 64 * 64
    assert out["skel"].dtype == bool and out["radius"].dtype == np.float32
    assert np.all(out["radius"][~out["skel"]] == 0)
    assert out["radius_counts"].sum() == out["skel"].sum()
    # 宽线的半径大于细线
    assert out["radius"][33, 30] > out["radius"][11, 30]


def test_analyze_gt_empty():
    out = gta.analyze_gt(np.zeros((16, 16), bool), np.ones((16, 16), bool))
    assert out["stats"]["b0_gt"] == 0 and np.isnan(out["stats"]["r_p50"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_percentiles_from_counts_matches_numpy(seed):
    rng = np.random.default_rng(seed)
    values = np.sqrt(rng.integers(1, 60, 25)).astype(np.float64)
    counts = rng.integers(0, 40, 25)
    counts[0] = 5  # 至少有数据
    qs = [0, 10, 33, 50, 95, 99, 100]
    expected = np.percentile(np.repeat(values, counts), qs)
    assert np.allclose(gta.percentiles_from_counts(values, counts, qs), expected)


def test_percentiles_from_counts_empty():
    with pytest.raises(ValueError):
        gta.percentiles_from_counts([1.0], [0], [50])


def test_merge_counts():
    v, c = gta.merge_counts([(np.array([1.0, 2.0]), np.array([3, 1])),
                             (np.array([2.0, 3.0]), np.array([4, 2]))])
    assert v.tolist() == [1.0, 2.0, 3.0] and c.tolist() == [3, 5, 2]


def test_make_bins_rounding_and_strictly_increasing():
    bins = gta.make_bins({"p10": 1.0, "p33": 1.2, "p50": 2.3, "p95": 7.6})
    assert bins == [0.0, 1.0, 1.5, 2.5, 7.5, 1000.0]
    assert all(b % 0.5 == 0 for b in bins)
    assert all(a < b for a, b in zip(bins, bins[1:]))


def test_radius_bin_index_right_closed():
    bins = [0, 1.0, 1.5, 2.5, 7.5, 1000]
    r = np.array([1.0, 1.0001, 1.5, 2.0, 7.5, 9.0, 2000.0])
    assert gta.radius_bin_index(r, bins).tolist() == [0, 1, 1, 2, 3, 4, 4]


def test_make_thresholds_fields_and_rules():
    values = np.array([1.0, 1.414, 2.0, 3.0, 9.2])
    counts = np.array([30, 20, 20, 20, 10])
    th = gta.make_thresholds(values, counts)
    assert set(th) == {"computed_on", "radius_percentiles_r2048", "thin_radius_px",
                       "radius_bins_px_r2048", "skel_iter_k"}
    assert th["computed_on"] == "train"
    p = th["radius_percentiles_r2048"]
    assert set(p) == {"p10", "p33", "p50", "p95", "p99"}
    assert th["thin_radius_px"]["r1024"] == pytest.approx(p["p33"] / 2, abs=1e-4)
    assert th["thin_radius_px"]["r512"] == pytest.approx(p["p33"] / 4, abs=1e-4)
    k = th["skel_iter_k"]
    assert k["r2048"] == int(np.ceil(p["p95"]))
    assert k["r512"] >= gta.MIN_SKEL_ITER and k["r1024"] >= k["r512"]
    assert len(th["radius_bins_px_r2048"]) == 6


def test_gt_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("FIVESTOPO_DATA", str(tmp_path))
    out = gta.analyze_gt(_vessels(), np.ones((64, 64), bool))
    gta.save_gt_cache("train_001_A", out["skel"], out["radius"])
    skel, radius = gta.load_gt_cache("train_001_A")
    assert np.array_equal(skel, out["skel"]) and np.array_equal(radius, out["radius"])
