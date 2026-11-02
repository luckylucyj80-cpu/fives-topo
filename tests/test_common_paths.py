"""测试路径管理模块"""
import os
from pathlib import Path

from fivestopo.common import paths


def test_project_root():
    """测试项目根目录识别"""
    assert paths.PROJECT_ROOT.exists()
    assert (paths.PROJECT_ROOT / "README.md").exists()
    assert (paths.PROJECT_ROOT / "pyproject.toml").exists()


def test_data_root_default():
    """测试默认数据根目录"""
    # 清除环境变量
    os.environ.pop("FIVESTOPO_DATA", None)
    root = paths.data_root()
    assert root == paths.PROJECT_ROOT / "data"


def test_data_root_override(tmp_path, monkeypatch):
    """测试环境变量覆盖数据根目录"""
    monkeypatch.setenv("FIVESTOPO_DATA", str(tmp_path))
    root = paths.data_root()
    assert root == tmp_path


def test_results_root_default():
    """测试默认结果根目录"""
    os.environ.pop("FIVESTOPO_RESULTS", None)
    root = paths.results_root()
    assert root == paths.PROJECT_ROOT / "results"


def test_results_root_override(tmp_path, monkeypatch):
    """测试环境变量覆盖结果根目录"""
    monkeypatch.setenv("FIVESTOPO_RESULTS", str(tmp_path))
    root = paths.results_root()
    assert root == tmp_path


def test_raw_fives_dir():
    """测试原始数据目录"""
    os.environ.pop("FIVESTOPO_DATA", None)
    fives_dir = paths.raw_fives_dir()
    assert fives_dir == paths.PROJECT_ROOT / "data" / "raw" / "FIVES"


def test_processed_dir_no_res():
    """测试预处理根目录"""
    os.environ.pop("FIVESTOPO_DATA", None)
    proc_dir = paths.processed_dir()
    assert proc_dir == paths.PROJECT_ROOT / "data" / "processed"


def test_processed_dir_with_res():
    """测试指定分辨率的预处理目录"""
    os.environ.pop("FIVESTOPO_DATA", None)
    r1024_dir = paths.processed_dir("r1024")
    assert r1024_dir == paths.PROJECT_ROOT / "data" / "processed" / "r1024"

    r2048_dir = paths.processed_dir("r2048")
    assert r2048_dir == paths.PROJECT_ROOT / "data" / "processed" / "r2048"


def test_run_dir():
    """测试 run 目录"""
    os.environ.pop("FIVESTOPO_RESULTS", None)
    run_id = "unet_dice_a0_k0_r1024_patch_s1"
    run_path = paths.run_dir(run_id)
    assert run_path == paths.PROJECT_ROOT / "results" / "runs" / run_id