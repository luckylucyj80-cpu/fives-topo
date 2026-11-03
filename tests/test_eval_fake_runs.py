"""测试假预测生成（任务 A7）；只用合成数组"""
import numpy as np

from fivestopo.data import gt_analysis as gta
from fivestopo.eval import fake_runs as fr
from fivestopo.eval import topology as topo


def _gt():
    m = np.zeros((128, 128), dtype=bool)
    m[20:23, 5:120] = True       # 细血管，半径约 2
    m[60:63, 5:120] = True
    m[95:115, 5:120] = True      # 粗血管，半径约 10，不会被选为断点
    return m


def test_fake_specs():
    specs = fr.fake_specs()
    ids = [s["run_id"] for s in specs]
    assert len(specs) == 13 and len(set(ids)) == 13
    assert fr.PERFECT_ID in ids and all(i.startswith("fake_") for i in ids)
    for s in specs:
        if s["run_id"] == fr.PERFECT_ID:
            continue
        base = {("unet", "dice"): 80, ("unet", "dice_cldice"): 50,
                ("frunet", "dice"): 70, ("frunet", "dice_cldice"): 45}[(s["model"], s["loss"])]
        assert abs(s["n_breaks"] - base) <= fr.JITTER
    assert specs == fr.fake_specs()  # 多次调用结果相同


def test_break_vessels_only_on_thin_and_increases_components():
    gt = _gt()
    skel, radius = topo.skeleton_radius(gt)
    out = fr.break_vessels(gt, skel, radius, 4, np.random.default_rng(0))
    assert out.dtype == bool and not np.any(out & ~gt)
    assert topo.betti0(out) > topo.betti0(gt)
    assert np.array_equal(out[95:115], gt[95:115])  # 粗血管不动


def test_break_vessels_zero_and_too_many():
    gt = _gt()
    skel, radius = topo.skeleton_radius(gt)
    assert np.array_equal(fr.break_vessels(gt, skel, radius, 0, np.random.default_rng(0)), gt)
    fr.break_vessels(gt, skel, radius, 10 ** 6, np.random.default_rng(0))  # 不报错


def test_fake_prob_range_and_fov():
    gt = _gt()
    fov = np.zeros_like(gt)
    fov[:, :64] = True
    p = fr.fake_prob(gt, fov)
    assert p.dtype == np.float32 and p.min() >= 0 and p.max() <= 1
    assert np.all(p[~fov] == 0)
    assert np.all(p[21, 10:60] >= 0.5)  # 细血管中线模糊后仍高于阈值


def test_perfect_prediction_equals_gt():
    gt = _gt()
    fov = np.ones_like(gt)
    skel, radius = topo.skeleton_radius(gt)
    p = fr.make_fake_prediction(gt, fov, skel, radius, fr.PERFECT_ID, "test_001_A", None)
    assert np.array_equal(p >= 0.5, gt)


def test_prediction_reproducible():
    gt = _gt()
    fov = np.ones_like(gt)
    skel, radius = topo.skeleton_radius(gt)
    a = fr.make_fake_prediction(gt, fov, skel, radius, "fake_unet_dice_s1", "test_001_A", 3)
    b = fr.make_fake_prediction(gt, fov, skel, radius, "fake_unet_dice_s1", "test_001_A", 3)
    c = fr.make_fake_prediction(gt, fov, skel, radius, "fake_unet_dice_s2", "test_001_A", 3)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_run_meta_fields():
    spec = fr.fake_specs()[0]
    meta = fr.run_meta(spec, "abc1234")
    assert meta["kind"] == "fake" and meta["is_fake"] is True and meta["status"] == "done"
    assert meta["run_id"] == spec["run_id"] and meta["git_commit"] == "abc1234"


def test_uses_gt_cache_format(tmp_path, monkeypatch):
    """假预测直接用 gt_cache 里的骨架和半径"""
    monkeypatch.setenv("FIVESTOPO_DATA", str(tmp_path))
    gt = _gt()
    skel, radius = topo.skeleton_radius(gt)
    gta.save_gt_cache("test_001_A", skel, radius)
    s2, r2 = gta.load_gt_cache("test_001_A")
    p = fr.make_fake_prediction(gt, np.ones_like(gt), s2, r2, "fake_unet_dice_s1", "test_001_A", 2)
    assert p.shape == gt.shape
