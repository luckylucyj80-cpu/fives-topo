"""按序批量训练（B9 / A12）的调度逻辑。

列表文件每行一个 yaml 路径（相对仓库根或绝对路径），`#` 开头与空行忽略。
动作规则（对应 SPEC 4.3 的 run 目录约定）：
  run_meta.json 的 status 为 done   → skip-done
  目录存在且有 last.pt              → resume（续训）
  目录存在但没有 last.pt            → dirty（记失败，不自动删目录）
  目录不存在                        → train（全新训练）
"""
from __future__ import annotations

from pathlib import Path

from fivestopo.common import io, paths
from fivestopo.train.trainer import load_config, make_run_id, train


def parse_list(path: Path | str) -> list[Path]:
    """读列表文件，返回 yaml 的绝对路径列表（不检查文件是否存在）。"""
    out: list[Path] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        out.append(p if p.is_absolute() else paths.PROJECT_ROOT / p)
    return out


def decide(status: str | None, dir_exists: bool, has_last_pt: bool) -> str:
    """返回 'skip-done' / 'resume' / 'dirty' / 'train'。"""
    if status == "done":
        return "skip-done"
    if dir_exists and has_last_pt:
        return "resume"
    if dir_exists:
        return "dirty"
    return "train"


def plan_run(cfg_path: Path) -> tuple[str, str]:
    """返回 (run_id, action)。"""
    run_id = make_run_id(load_config(cfg_path))
    run = paths.run_dir(run_id)
    meta = run / "run_meta.json"
    status = io.read_json(meta).get("status") if meta.exists() else None
    return run_id, decide(status, run.exists(), (run / "last.pt").exists())


def run_all(list_path: Path | str, dry_run: bool = False) -> list[str]:
    """按序训练；返回失败列表（空表示全部成功或已跳过）。"""
    cfgs = parse_list(list_path)
    print(f"列表 {list_path}：{len(cfgs)} 条")
    plans: list[tuple[Path, str | None, str]] = []
    for cfg in cfgs:
        if not cfg.exists():
            plans.append((cfg, None, "missing-yaml"))
            continue
        run_id, action = plan_run(cfg)
        plans.append((cfg, run_id, action))
    for cfg, run_id, action in plans:
        print(f"  {action:12s} {run_id or '-':44s} {cfg.name}")
    if dry_run:
        return []

    failed: list[str] = []
    for cfg, run_id, action in plans:
        if action == "skip-done":
            continue
        if action in ("missing-yaml", "dirty"):
            print(f"[跳过] {action}: {cfg}")
            failed.append(str(cfg))
            continue
        print(f"[开始] {run_id}（{action}）", flush=True)
        try:
            train(cfg, resume=(action == "resume"))
        except Exception as exc:  # noqa: BLE001 单个 run 失败不能中断整批
            print(f"[失败] {run_id}: {exc}", flush=True)
            failed.append(str(run_id))

    print(f"\n结束：{len(plans) - len(failed)}/{len(plans)} 成功")
    for name in failed:
        print(f"  失败: {name}")
    return failed