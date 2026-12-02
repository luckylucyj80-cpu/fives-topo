"""runall 调度逻辑的单元测试（不训练、不依赖真实数据）。"""
from fivestopo.train import runall


def test_decide():
    assert runall.decide("done", True, True) == "skip-done"
    assert runall.decide("done", False, False) == "skip-done"
    assert runall.decide("running", True, True) == "resume"
    assert runall.decide("failed", True, True) == "resume"
    assert runall.decide(None, True, True) == "resume"
    assert runall.decide("running", True, False) == "dirty"
    assert runall.decide(None, False, False) == "train"


def test_parse_list(tmp_path):
    p = tmp_path / "main.txt"
    p.write_text(
        "# 注释行\n\nconfigs/runs/a.yaml\n/nas_3/x/b.yaml\n  configs/runs/c.yaml  \n",
        encoding="utf-8",
    )
    items = runall.parse_list(p)
    assert len(items) == 3
    assert items[0].name == "a.yaml" and items[0].is_absolute()
    assert str(items[1]) == "/nas_3/x/b.yaml"
    assert items[2].name == "c.yaml" and items[2].is_absolute()


def test_plan_run(tmp_path, monkeypatch):
    cfg = tmp_path / "a.yaml"
    cfg.write_text("model: unet\nloss: dice\nres: r2048\nseed: 1\n", encoding="utf-8")
    monkeypatch.setattr(runall.paths, "run_dir", lambda run_id: tmp_path / run_id)

    run_id, action = runall.plan_run(cfg)
    assert run_id == "unet_dice_a0_k0_r2048_patch_s1"
    assert action == "train"

    run = tmp_path / run_id
    run.mkdir()
    runall.io.write_json(run / "run_meta.json", {"status": "running"})
    assert runall.plan_run(cfg)[1] == "dirty"
    (run / "last.pt").write_bytes(b"x")
    assert runall.plan_run(cfg)[1] == "resume"
    runall.io.write_json(run / "run_meta.json", {"status": "done"})
    assert runall.plan_run(cfg)[1] == "skip-done"
    