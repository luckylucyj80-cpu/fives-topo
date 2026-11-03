"""测试 FOV 掩码（任务 A2）"""
import numpy as np

from fivestopo.data import fov as fov_mod


def _disc_image(size=256, radius=100, seed=0, brightness=150, vignette=False):
    """
    合成眼底图：纯黑背景上的亮圆盘，加噪声和一条暗"血管"
    vignette=True 时圆盘从中心到边缘逐渐变暗（模拟真实眼底图的暗角）
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    r = np.sqrt((yy - size / 2) ** 2 + (xx - size / 2) ** 2)
    disc = r <= radius
    gain = np.clip(1.0 - 0.9 * (r / radius) ** 2, 0.1, 1.0) if vignette else np.ones_like(r)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    for c, w in enumerate((1.0, 0.5, 0.2)):
        rgb[..., c] = np.where(disc, brightness * w * gain, 0)
    rgb[size // 2 - 2:size // 2 + 2, size // 4:3 * size // 4, :] *= 0.4
    rgb[disc] += rng.normal(0, 3, (disc.sum(), 3))
    rgb[~disc] = rng.integers(0, 4, ((~disc).sum(), 3))  # 背景只有很弱的噪声（≤3）
    return np.clip(rgb, 0, 255).astype(np.uint8), disc


def _iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_make_fov_matches_disc():
    """合成圆盘：不腐蚀时 IoU > 0.95"""
    rgb, disc = _disc_image()
    fov = fov_mod.make_fov(rgb, erode_px=0)
    assert fov.dtype == bool and fov.shape == disc.shape
    assert _iou(fov, disc) > 0.95


def test_vignetted_disc_not_cut():
    """边缘明显变暗的圆盘仍能完整识别（Otsu 在这种图上会把 FOV 切小）"""
    rgb, disc = _disc_image(vignette=True)
    fov = fov_mod.make_fov(rgb, erode_px=0)
    assert _iou(fov, disc) > 0.95


def test_make_fov_erodes_inward():
    """腐蚀后 FOV 严格位于原 FOV 内、面积变小"""
    rgb, _ = _disc_image()
    fov0 = fov_mod.make_fov(rgb, erode_px=0)
    fov5 = fov_mod.make_fov(rgb, erode_px=5)
    assert fov5.sum() < fov0.sum()
    assert not (fov5 & ~fov0).any()


def test_dark_vessel_inside_is_filled():
    """圆盘内部的暗条纹不会在 FOV 中留下洞"""
    rgb, _ = _disc_image()
    assert fov_mod.make_fov(rgb, erode_px=0)[128, 128]


def test_area_flag():
    """面积比例超出合理范围时 area_ok 为 False"""
    _, info = fov_mod.make_fov_with_info(_disc_image(radius=40)[0])
    assert not info["area_ok"]
    _, info = fov_mod.make_fov_with_info(_disc_image(radius=125)[0])
    assert info["area_ok"]


def test_gt_outside_fraction_ignores_border():
    """图像边框上的标注瑕疵不计入外溢比例，但会被单独计数"""
    label = np.zeros((20, 20), dtype=bool)
    label[10, 5:15] = True       # 10 个正常血管像素
    label[0, :] = True           # 20 个边框瑕疵像素
    fov = np.zeros((20, 20), dtype=bool)
    fov[5:15, 5:10] = True       # 正常血管只有 5 个在 FOV 内
    assert fov_mod.gt_outside_fraction(label, fov) == 0.5
    assert fov_mod.gt_outside_fraction(label, fov, ignore_border=0) == 25 / 30
    assert fov_mod.gt_border_pixels(label) == 20
    assert fov_mod.gt_outside_fraction(np.zeros_like(label), fov) == 0.0


def test_border_pixels_inside_fov_are_not_artifacts():
    """眼底贴到图像边缘时，边框上的 GT 在 FOV 内，是真血管，不算瑕疵"""
    label = np.zeros((20, 20), dtype=bool)
    label[0, 2:8] = True      # 6 个像素：在 FOV 内（眼底贴边处的血管）
    label[0, 12:18] = True    # 6 个像素：在 FOV 外（黑背景上的线）
    fov = np.zeros((20, 20), dtype=bool)
    fov[:, :10] = True
    assert fov_mod.gt_border_pixels(label) == 12
    assert fov_mod.gt_border_pixels(label, fov) == 6


def test_overlay_gray_shape():
    rgb, _ = _disc_image()
    out = fov_mod.overlay_gray(rgb, fov_mod.make_fov(rgb), size=64)
    assert out.shape == (64, 64) and out.dtype == np.uint8
    assert out.max() == 255
