"""
postproc 模块的单元测试（任务 C5）

用小的合成掩码验证闭运算、选半径与命名，不依赖真实数据。
"""
import numpy as np
import pytest

from fivestopo.baselines.postproc import (FIXED_THRESHOLD, RADIUS_CANDIDATES, closing_radius,
                                          close_prob, postproc_run_id, select_radius)


def _fov(h=64, w=64):
    return np.ones((h, w), dtype=bool)


def test_closing_radius_zero_is_identity():
    """r=0 时原样返回（只与 FOV 求交）"""
    m = np.zeros((8, 8), dtype=bool)
    m[2:5, 2:5] = True
    out = closing_radius(m, 0, _fov(8, 8))
    assert np.array_equal(out, m)


def test_closing_radius_bridges_small_gap():
    """真实血管宽度（约 11 像素）下，2 像素断口应被 r=2 的闭运算连上"""
    m = np.zeros((80, 120), dtype=bool)
    m[38:49, 5:40] = True
    m[38:49, 44:80] = True       # 40..44 是 4 像素断口
    before = m.sum()
    out = closing_radius(m, 2, _fov(80, 120))
    assert out.sum() > before
    assert out[38:49, 40:44].any()          # 断口被填上


def test_closing_radius_too_small_leaves_gap():
    """r=1 不足以跨过 4 像素断口（形态学的真实边界，用于说明半径的作用范围）"""
    m = np.zeros((80, 120), dtype=bool)
    m[38:49, 5:40] = True
    m[38:49, 44:80] = True
    out = closing_radius(m, 1, _fov(80, 120))
    assert not out[38:49, 40:44].any()


def test_closing_radius_one_px_line_unchanged():
    """1 像素细线做闭运算等于原样（细到判为噪声时闭运算无效，这是选择更大半径的原因）"""
    m = np.zeros((32, 64), dtype=bool)
    m[16, 5:20] = True
    m[16, 24:40] = True
    out = closing_radius(m, 3, _fov(32, 64))
    assert not out[16, 20:24].any()


def test_closing_radius_respects_fov():
    """闭运算后 FOV 外必须为 False"""
    m = np.zeros((16, 16), dtype=bool)
    m[0:4, 0:4] = True
    fov = np.zeros((16, 16), dtype=bool)
    fov[4:, 4:] = True
    out = closing_radius(m, 3, fov)
    assert not out[~fov].any()


def test_close_prob_returns_binary():
    """close_prob 的输出只能是 0 或 1"""
    prob = np.zeros((16, 16), dtype=np.float32)
    prob[8, 4:12] = 0.9
    out = close_prob(prob, 0.5, 1, _fov(16, 16))
    assert set(np.unique(out)).issubset({0.0, 1.0})


def test_close_prob_uses_source_threshold():
    """低于源阈值的像素不应进入二值图"""
    prob = np.full((8, 8), 0.4, dtype=np.float32)
    out = close_prob(prob, 0.5, 0, _fov(8, 8))
    assert out.sum() == 0


def test_postproc_run_id_format():
    """SPEC 4.2：close_r{r}_from_<源run_id>"""
    assert postproc_run_id(2, "unet_dice_a0_k0_r2048_patch_s1") == \
        "close_r2_from_unet_dice_a0_k0_r2048_patch_s1"


def test_select_radius_takes_max():
    assert select_radius({1: 0.90, 2: 0.93, 3: 0.91}) == 2


def test_select_radius_tie_takes_smaller():
    """并列时取较小的半径（TASKS_C C5 第 2 条）"""
    assert select_radius({1: 0.93, 2: 0.93, 3: 0.92}) == 1


def test_select_radius_ignores_nan():
    assert select_radius({1: float("nan"), 2: 0.91}) == 2


def test_select_radius_all_nan_returns_min():
    out = select_radius({1: float("nan"), 2: float("nan")})
    assert out == 1


def test_fixed_threshold_is_half():
    """闭运算输出是二值图，存盘用固定 0.5 阈值"""
    assert FIXED_THRESHOLD == 0.5


def test_radius_candidates_match_task_spec():
    """TASKS_C C5：半径候选 {1,2,3,4,5}"""
    assert set(RADIUS_CANDIDATES) == {1, 2, 3, 4, 5}
