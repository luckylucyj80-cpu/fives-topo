import os

import pytest
import yaml

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(os.getenv("FIVESTOPO_SLOW") != "1",
                                 reason="慢测试：设置 FIVESTOPO_SLOW=1 后运行")]


def test_train_smoke(tmp_path, monkeypatch):
    from fivestopo.common import io
    from fivestopo.eval.evaluate_run import validate_run_dir
    from fivestopo.train.trainer import LOG_COLUMNS, train

    monkeypatch.setenv("FIVESTOPO_RESULTS", str(tmp_path / "results"))  # 不写进真实 results/
    cfg = {"res": "r512", "mode": "patch", "patch": 128, "batch_size": 4, "epochs": 2,
           "samples_per_epoch": 16, "val_every": 1, "infer": {"patch": 512, "batch": 1},
           "num_workers": 0, "device": "cpu", "amp": False}
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    run_id = train(path)
    assert run_id == "unet_dice_a0_k0_r512_patch_s1"
    assert validate_run_dir(run_id) == []

    run = tmp_path / "results" / "runs" / run_id
    meta = io.read_json(run / "run_meta.json")
    assert meta["status"] == "done" and meta["n_params"] > 0 and meta["infer_sec_per_image"] > 0
    lines = (run / "train_log.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(LOG_COLUMNS) and len(lines) == 3