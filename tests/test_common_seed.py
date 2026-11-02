"""测试随机种子模块"""
import random

import numpy as np
import torch

from fivestopo.common.seed import set_seed


def test_seed_reproducibility():
    """测试种子设置的可复现性"""
    # 第一次运行
    set_seed(42)
    r1 = random.random()
    n1 = np.random.rand()
    t1 = torch.rand(1).item()

    # 重置相同种子，第二次运行
    set_seed(42)
    r2 = random.random()
    n2 = np.random.rand()
    t2 = torch.rand(1).item()

    # 结果应完全相同
    assert r1 == r2, "Python random 不可复现"
    assert n1 == n2, "NumPy random 不可复现"
    assert t1 == t2, "PyTorch random 不可复现"


def test_different_seeds_produce_different_results():
    """测试不同种子产生不同结果"""
    set_seed(1)
    n1 = np.random.rand()

    set_seed(2)
    n2 = np.random.rand()

    assert n1 != n2, "不同种子应产生不同结果"