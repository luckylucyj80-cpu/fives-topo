"""
C3 血管参数单元测试（合成图，不依赖真实数据）
"""
import math

import numpy as np
import pytest

from fivestopo.clinical.vascular import (
    VASCULAR_COLUMNS,
    branch_points,
    fractal_dimension,
    tortuosity,
    vascular_params,
    vessel_density,
)


def _fov(shape):
    return np.ones(shape, dtype=bool)


def test_fractal_dimension_line_and_square():
    # 一条水平直线的分形维数接近 1
    line = np.zeros((256, 256), bool)
    line[128, 16:240] = True
    fd_line = fractal_dimension(line, _fov(line.shape))
    assert fd_line == pytest.approx(1.0, abs=0.15)

    # 填满的方块分形维数接近 2
    square = np.zeros((256, 256), bool)
    square[32:224, 32:224] = True
    fd_square = fractal_dimension(square, _fov(square.shape))
    assert fd_square == pytest.approx(2.0, abs=0.2)


def test_fractal_dimension_empty_and_subset_sizes():
    empty = np.zeros((64, 64), bool)
    assert math.isnan(fractal_dimension(empty, _fov(empty.shape)))
    # 只有 2 个尺度也能拟合
    line = np.zeros((128, 128), bool)
    line[64, :] = True
    assert fractal_dimension(line, _fov(line.shape), sizes=(2, 4)) > 0


def test_vessel_density():
    mask = np.zeros((10, 10), bool)
    mask[:5, :] = True                      # 50 像素前景
    fov = np.zeros((10, 10), bool)
    fov[:10, :] = True                     # 100 像素 FOV
    assert vessel_density(mask, fov) == pytest.approx(0.5)

    # FOV 外的前景不计入
    fov2 = np.zeros((10, 10), bool)
    fov2[5:, :] = True
    assert vessel_density(mask, fov2) == pytest.approx(0.0)

    assert math.isnan(vessel_density(mask, np.zeros((10, 10), bool)))


def test_branch_points_y_shape():
    # Y 形：竖干 + 两条斜臂，汇合处应有 1 个分支团、3 个端点
    skel = np.zeros((100, 100), bool)
    skel[50:90, 50] = True
    for i in range(30):
        skel[50 - i, 50 + i] = True
        skel[50 - i, 50 - i] = True
    assert branch_points(skel) == 1


def test_branch_points_no_branch():
    line = np.zeros((50, 50), bool)
    line[25, :] = True
    assert branch_points(line) == 0


def test_vascular_params_y_shape():
    skel = np.zeros((128, 128), bool)
    skel[64:110, 64] = True
    for i in range(30):
        skel[64 - i, 64 + i] = True
        skel[64 - i, 64 - i] = True
    fov = _fov(skel.shape)
    out = vascular_params(skel, fov)
    assert list(out.keys()) == list(VASCULAR_COLUMNS)
    assert out["n_branch"] == 1
    assert out["n_end"] == 3
    assert 0 < out["density"] < 1
    assert out["fd"] > 0


def test_tortuosity_default_is_nan():
    # SPEC 6.1：tortuosity 为可选，没做时填空（nan）
    line = np.zeros((120, 120), bool)
    line[60, 10:110] = True
    assert math.isnan(tortuosity(line, min_len=20))


def test_tortuosity_empty_is_nan():
    empty = np.zeros((50, 50), bool)
    assert math.isnan(tortuosity(empty))


def test_tortuosity_opt_in_straight_line():
    # opt-in 路径在独立子进程里验证，避免 skan 原生扩展污染主 pytest 进程
    import subprocess
    import sys

    code = (
        "import numpy as np;"
        "from fivestopo.clinical.vascular import tortuosity;"
        "l=np.zeros((120,120),bool);l[60,10:110]=True;"
        "t=tortuosity(l,min_len=20,use_skan=True);"
        "print(t)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout.strip()) == pytest.approx(1.0, abs=0.2)
