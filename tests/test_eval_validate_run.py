"""测试 run 目录检查 validate_run_dir（SPEC 4.3）；用临时目录造小数据集"""
import numpy as np
import pandas as pd
import pytest

from fivestopo.common import io
from fivestopo.data import sample
from fivestopo.eval import evaluate_run as er
from fivestopo.eval import fake_runs as fr

SIZE = er.PRED_SIZE


@pytest.fixture
def env(tmp_path, monkeypatch):
    """2 张 val、2 张 test 的数据目录；r2048 FOV 为中间方块"""
    data, results = tmp_path / "data", tmp_path / "results"
    monkeypatch.setenv("FIVESTOPO_DATA", str(data))
    monkeypatch.setenv("FIVESTOPO_RESULTS", str(results))
    sample.clear_cache()
    splits = data / "processed" / "splits"
    splits.mkdir(parents=True)
    ids = {"train": [], "val": ["train_001_A", "train_002_D"], "test": ["test_001_A", "test_002_D"]}
    for s, v in ids.items():
        pd.DataFrame({"image_id": v}).to_csv(splits / f"{s}.csv", index=False)
    fov = np.zeros((SIZE, SIZE), bool)
    fov[100:-100, 100:-100] = True
    label = np.zeros((SIZE, SIZE), bool)
    label[1000:1004, 200:1800] = True
    for i in ids["val"] + ids["test"]:
        io.write_mask(data / "processed" / "r2048" / "fov" / f"{i}.png", fov)
        io.write_mask(data / "processed" / "r2048" / "labels" / f"{i}.png", label)
    yield {"ids": ids, "fov": fov, "label": label, "results": results}
    sample.clear_cache()


def _make_fake_run(env, run_id="fake_unet_dice_s1"):
    spec = next(s for s in fr.fake_specs() if s["run_id"] == run_id)
    d = fr.write_run_files(spec, "abc1234")
    prob = fr.fake_prob(env["label"], env["fov"])
    for split, sub in er.PRED_DIRS.items():
        for i in env["ids"][split]:
            io.write_prob(d / sub / f"{i}.png", prob)
    return d


def test_valid_fake_run(env):
    _make_fake_run(env)
    assert er.validate_run_dir("fake_unet_dice_s1") == []


def test_missing_dir(env):
    assert "不存在" in er.validate_run_dir("nope")[0]


def test_missing_prediction_and_wrong_size(env):
    d = _make_fake_run(env)
    (d / "pred_test" / "test_002_D.png").unlink()
    io.write_prob(d / "pred_val" / "train_001_A.png", np.zeros((512, 512), np.float32))
    problems = " ".join(er.validate_run_dir("fake_unet_dice_s1"))
    assert "pred_test/ 缺少 1 张" in problems and "512×512" in problems


def test_extra_prediction(env):
    d = _make_fake_run(env)
    io.write_prob(d / "pred_test" / "test_099_N.png", np.zeros((SIZE, SIZE), np.float32))
    assert any("不属于 test" in p for p in er.validate_run_dir("fake_unet_dice_s1"))


def test_nonzero_outside_fov(env):
    d = _make_fake_run(env)
    io.write_prob(d / "pred_test" / "test_001_A.png", np.full((SIZE, SIZE), 0.3, np.float32))
    assert any("FOV 外" in p for p in er.validate_run_dir("fake_unet_dice_s1"))


def test_bad_meta_and_threshold(env):
    d = _make_fake_run(env)
    meta = io.read_json(d / "run_meta.json")
    meta["status"] = "running"
    meta["is_fake"] = "yes"
    del meta["notes"]
    io.write_json(d / "run_meta.json", meta)
    io.write_json(d / "threshold.json", {"threshold": 0.4, "selected_on": "test", "criterion": "dice"})
    problems = " ".join(er.validate_run_dir("fake_unet_dice_s1"))
    assert "notes" in problems and "running" in problems and "is_fake" in problems
    assert "验证集" in problems


def test_model_run_requires_training_files(env):
    d = _make_fake_run(env)
    meta = io.read_json(d / "run_meta.json")
    meta.update(kind="model", is_fake=False, k=7)
    io.write_json(d / "run_meta.json", meta)
    problems = " ".join(er.validate_run_dir("fake_unet_dice_s1"))
    for name in ("config.yaml", "train_log.csv", "best.pt", "fake_"):
        assert name in problems
