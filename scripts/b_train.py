"""
训练 → 预测 → 选阈值（任务 B5）
用法：python scripts/b_train.py --config configs/runs/<name>.yaml [--resume]
"""
import argparse

from fivestopo.train.trainer import train


def main() -> None:
    ap = argparse.ArgumentParser(description="训练并产出完整 run 目录（SPEC 4.3）")
    ap.add_argument("--config", required=True, help="实验 yaml，只写与 base.yaml 不同的字段")
    ap.add_argument("--resume", action="store_true", help="从 run 目录的 last.pt 继续")
    args = ap.parse_args()
    run_id = train(args.config, resume=args.resume)
    print(f"完成：{run_id}。交付前请运行 python scripts/a_check_run.py --run {run_id}")


if __name__ == "__main__":  # Windows 下 DataLoader 多进程需要这个保护
    main()