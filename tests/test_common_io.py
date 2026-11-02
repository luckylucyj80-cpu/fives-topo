"""测试 I/O 模块"""
import json
from pathlib import Path

import numpy as np
import pytest

from fivestopo.common import io


def test_write_read_gray(tmp_path):
    """测试灰度图写入和读取"""
    # 创建测试图像
    img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
    path = tmp_path / "test_gray.png"

    # 写入并读取
    io.write_gray(path, img)
    img_read = io.read_gray(path)

    # 验证
    assert img_read.shape == img.shape
    assert img_read.dtype == np.uint8
    np.testing.assert_array_equal(img_read, img)


def test_write_read_mask(tmp_path):
    """测试掩码写入和读取"""
    # 创建测试掩码
    mask = np.random.rand(100, 100) > 0.5
    path = tmp_path / "test_mask.png"

    # 写入并读取
    io.write_mask(path, mask)
    mask_read = io.read_mask(path)

    # 验证
    assert mask_read.shape == mask.shape
    assert mask_read.dtype == bool
    np.testing.assert_array_equal(mask_read, mask)


def test_write_read_prob(tmp_path):
    """测试概率图写入和读取（验收要求：误差 ≤ 1/255）"""
    # 创建测试概率图
    prob = np.random.rand(100, 100).astype(np.float32)
    path = tmp_path / "test_prob.png"

    # 写入并读取
    io.write_prob(path, prob)
    prob_read = io.read_prob(path)

    # 验证
    assert prob_read.shape == prob.shape
    assert prob_read.dtype == np.float32
    assert prob_read.min() >= 0
    assert prob_read.max() <= 1

    # 误差必须 ≤ 1/255
    max_error = np.abs(prob_read - prob).max()
    assert max_error <= 1.0 / 255.0, f"最大误差 {max_error:.6f} 超过 1/255"


def test_prob_clipping(tmp_path):
    """测试概率图自动裁剪到 [0, 1]"""
    # 故意创建超出范围的值
    prob = np.array([[-0.5, 0.3], [0.7, 1.5]], dtype=np.float32)
    path = tmp_path / "test_clip.png"

    # 应该不报错，自动裁剪
    io.write_prob(path, prob)
    prob_read = io.read_prob(path)

    assert prob_read.min() >= 0
    assert prob_read.max() <= 1


def test_write_read_json(tmp_path):
    """测试 JSON 写入和读取"""
    data = {
        "model": "unet",
        "alpha": 0.5,
        "list": [1, 2, 3],
        "中文": "测试"
    }
    path = tmp_path / "test.json"

    io.write_json(path, data)
    data_read = io.read_json(path)

    assert data_read == data


def test_chinese_path(tmp_path):
    """测试中文路径支持"""
    # 创建包含中文的路径
    chinese_dir = tmp_path / "中文目录"
    chinese_dir.mkdir()
    path = chinese_dir / "测试图像.png"

    # 写入并读取
    img = np.ones((50, 50), dtype=np.uint8) * 128
    io.write_gray(path, img)
    img_read = io.read_gray(path)

    np.testing.assert_array_equal(img_read, img)


def test_auto_create_directory(tmp_path):
    """测试自动创建不存在的目录"""
    nested_path = tmp_path / "a" / "b" / "c" / "test.png"
    img = np.zeros((10, 10), dtype=np.uint8)

    # 应该自动创建 a/b/c/ 目录
    io.write_gray(nested_path, img)
    assert nested_path.exists()