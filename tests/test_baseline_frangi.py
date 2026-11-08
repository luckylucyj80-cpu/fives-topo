"""
C4 Frangi 基线测试（合成图，不依赖真实数据）
"""
import numpy as np
import pytest

from fivestopo.baselines.frangi import THRESHOLD_GRID, dice_curve, frangi_response


def test_threshold_grid_matches_spec():
    assert THRESHOLD_GRID[0] == 0.05
    assert THRESHOLD_GRID[-1] == 0.95
    assert len(THRESHOLD_GRID) == 19
    assert all(abs(THRESHOLD_GRID[i + 1] - THRESHOLD_GRID[i] - 0.05) < 1e-9
               for i in range(len(THRESHOLD_GRID) - 1))


def test_frangi_response_range_and_fov():
    # 暗色管状结构在亮背景上，black_ridges=True 应给出较高响应
    img = np.full((128, 128), 200, np.uint8)
    img[60:68, :] = 40
    fov = np.ones((128, 128), bool)
    fov[:, :10] = False
    prob = frangi_response(img, fov, sigmas=(1, 2, 3))
    assert prob.shape == img.shape
    assert prob.dtype == np.float32
    assert prob.min() >= 0.0 and prob.max() <= 1.0
    assert not np.any(prob[~fov] > 0)       # FOV 外必须为 0
    assert prob[64, 64] > prob[20, 64]      # 血管处响应高于背景


def test_frangi_response_all_zero_response():
    # 全零图像（无结构）应返回全 0，不产生 nan
    img = np.zeros((64, 64), np.uint8)
    fov = np.ones((64, 64), bool)
    prob = frangi_response(img, fov, sigmas=(1, 2))
    assert np.all(prob == 0)
    assert np.isfinite(prob).all()


def test_frangi_response_empty_fov():
    img = np.full((64, 64), 100, np.uint8)
    fov = np.zeros((64, 64), bool)
    prob = frangi_response(img, fov, sigmas=(1, 2))
    assert np.all(prob == 0)


def test_dice_curve_length_and_perfect_case():
    gt = np.zeros((64, 64), bool)
    gt[20:44, 20:44] = True
    fov = np.ones((64, 64), bool)
    prob = gt.astype(np.float32)
    curve = dice_curve(prob, gt, fov)
    assert len(curve) == len(THRESHOLD_GRID)
    # prob 取 0/1 且 gt 一致，所有 0.05–0.95 阈值下都完全命中，Dice 恒为 1
    assert all(v == pytest.approx(1.0) for v in curve)
