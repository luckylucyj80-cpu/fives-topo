"""测试预处理与缩放（任务 A4）"""
import cv2
import numpy as np

from fivestopo.data import preprocess as pp
from fivestopo.eval import topology as topo


def _slanted_line(width, slope=0.3, n=256, row_offset=0):
    m = np.zeros((n, n), dtype=bool)
    for x in range(10, n - 10):
        y = int(round(40 + slope * x)) + row_offset
        m[y:y + width, x] = True
    return m


def test_preprocess_image_shape_and_fov():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    fov = np.zeros((64, 64), dtype=bool)
    fov[8:56, 8:56] = True
    out = pp.preprocess_image(rgb, fov)
    assert out.shape == (64, 64) and out.dtype == np.uint8
    assert out[~fov].max() == 0
    assert out[fov].max() > 0


def test_preprocess_uses_green_channel():
    """只改红、蓝通道不影响结果"""
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    fov = np.ones((64, 64), dtype=bool)
    other = rgb.copy()
    other[..., 0] = 0
    other[..., 2] = 255
    assert np.array_equal(pp.preprocess_image(rgb, fov), pp.preprocess_image(other, fov))


def test_clean_label_removes_outside_fov():
    label = np.zeros((10, 10), dtype=bool)
    label[0, :] = True
    label[5, 2:8] = True
    fov = np.zeros((10, 10), dtype=bool)
    fov[2:9, 2:9] = True
    out = pp.clean_label(label, fov)
    assert out[5, 2:8].all() and not out[0].any()


def test_resize_mask_keeps_odd_row_thin_line():
    """位于奇数行的 1 像素水平细线：面积插值保留，最近邻整条消失"""
    m = np.zeros((128, 128), dtype=bool)
    m[41, 10:118] = True
    assert pp.resize_mask(m, 64).sum() > 0
    nearest = cv2.resize(m.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST) > 0
    assert nearest.sum() == 0


def test_resize_mask_keeps_2px_line_connected():
    """2 像素宽的斜线缩小一半后仍是一个连通域，无论落在哪一行"""
    for off in (0, 1):
        assert topo.betti0(pp.resize_mask(_slanted_line(2, row_offset=off), 128)) == 1


def test_resize_mask_breaks_1px_slanted_line():
    """1 像素宽的斜线缩小一半后会断开：这是降低分辨率本身的代价，用来提醒不要误以为插值能避免"""
    assert topo.betti0(pp.resize_mask(_slanted_line(1), 128)) > 1


def test_resize_identity_and_types():
    img = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    assert np.array_equal(pp.resize_image(img, 64), img)
    assert pp.resize_image(img, 32).shape == (32, 32)
    m = img > 100
    out = pp.resize_mask(m, 16)
    assert out.dtype == bool and out.shape == (16, 16)
