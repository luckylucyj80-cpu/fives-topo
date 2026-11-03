"""测试拓扑基础函数（任务 A8 的一部分）"""
import numpy as np

from fivestopo.eval import topology as topo


def _bar(h=64, w=64, thick=5):
    m = np.zeros((h, w), dtype=bool)
    m[h // 2 - thick // 2:h // 2 + thick // 2 + 1, 8:w - 8] = True
    return m


def test_single_bar():
    bar = _bar()
    assert topo.betti0(bar) == 1
    assert topo.betti1(bar) == 0
    assert topo.endpoints(topo.skeleton(bar)) == 2


def test_broken_bar():
    """横线从中间切断：连通域 2 个、端点 4 个"""
    bar = _bar()
    bar[:, 30:34] = False
    assert topo.betti0(bar) == 2
    assert topo.endpoints(topo.skeleton(bar)) == 4


def test_ring_has_one_loop():
    yy, xx = np.mgrid[:64, :64]
    r = np.sqrt((yy - 32) ** 2 + (xx - 32) ** 2)
    ring = (r >= 15) & (r <= 20)
    assert topo.betti0(ring) == 1
    assert topo.betti1(ring) == 1
    assert topo.endpoints(topo.skeleton(ring)) == 0


def test_diagonal_is_one_component():
    """对角线只靠角点相连，8 邻域下仍是一个连通域"""
    diag = np.eye(32, dtype=bool)
    assert topo.betti0(diag) == 1
    assert topo.endpoints(diag) == 2


def test_skeleton_radius():
    """5 像素粗的横线，骨架上的半径约为 3（距离变换在中心线上取 ceil(5/2)）"""
    skel, radius = topo.skeleton_radius(_bar(thick=5))
    assert skel.any()
    assert np.all(radius[~skel] == 0)
    assert 2.5 <= np.median(radius[skel]) <= 3.5
