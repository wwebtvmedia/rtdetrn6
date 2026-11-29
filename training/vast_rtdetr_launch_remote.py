#!/usr/bin/env python3
"""
vast_rtdetr_launch_remote.py — Local Control CLI for Vast.ai RT-DETR-N6-Depth Training.

Syncs this repository to a Vast.ai GPU instance over SSH, installs dependencies +
COCO 2017, launches training in tmux, monitors GPU & metrics, and pulls back
`best.pt` + exported INT8 ONNX + `robot_calib.h` for local STM32N6 compilation!

Examples:
  # 1. Sync code to Vast.ai
  python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 sync

  # 2. Setup deps + download COCO 2017 on Vast.ai
  python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 setup

  # 3. Launch pseudo-depth generation + training in tmux
  python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 train --robot-subset --batch-size 64

  # 4. Monitor GPU & latest training metrics
  python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 status

  # 5. Pull best.pt, samples, and ONNX exports back locally
  python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 pull --local-out remote_runs/rtdetr_n6
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str], check: bool = True) -> int:
    print("[CMD]", " ".join(cmd), flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        sys.exit(res.returncode)
    return res.returncode


def ssh_cmd(host: str, port: int, user: str, remote_cmd: str) -> list[str]:
    return [
        "ssh", "-p", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "ConnectTimeout=15",
        f"{user}@{host}",
        remote_cmd,
    ]


def cmd_sync(args) -> None:
    run(ssh_cmd(args.host, args.port, args.user, f"mkdir -p {args.remote_dir}"))
    run(
        [
            "rsync", "-avz", "--progress",
            "-e", f"ssh -p {args.port} -o StrictHostKeyChecking=no",
            "--exclude", ".git/",
            "--exclude", "__pycache__/",
            "--exclude", ".venv/",
            "--exclude", "build/",
            "--exclude", "remote_runs/",
            f"{REPO_ROOT}/training/",
            f"{args.user}@{args.host}:{args.remote_dir}/training/",
        ]
    )
    run(
        [
            "rsync", "-avz",
            "-e", f"ssh -p {args.port} -o StrictHostKeyChecking=no",
            f"{REPO_ROOT}/profiles/",
            f"{args.user}@{args.host}:{args.remote_dir}/profiles/",
        ]
    )


def cmd_setup(args) -> None:
    flag = "--val-only" if args.val_only else ""
    remote = f"cd {args.remote_dir} && bash training/vast_rtdetr_setup.sh {flag}"
    run(ssh_cmd(args.host, args.port, args.user, remote))


def cmd_train(args) -> None:
    env_parts = [
        f"VARIANT={args.variant}",
        f"EPOCHS={args.epochs}",
        f"BATCH_SIZE={args.batch_size}",
        f"DEPTH_TEACHER={args.depth_teacher}",
        f"ROBOT_SUBSET={'1' if args.robot_subset else '0'}",
        f"RUN_STAGE2_SIM={'1' if args.stage2_sim else '0'}",
        f"OUTPUT_DIR={args.remote_out}",
    ]
    remote = f"cd {args.remote_dir} && {' '.join(env_parts)} bash training/vast_rtdetr_train.sh"
    run(ssh_cmd(args.host, args.port, args.user, remote))


def cmd_status(args) -> None:
    remote = (
        f"nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader; "
        f"echo '--- TMUX ---'; tmux ls 2>/dev/null || echo '(no tmux)'; "
        f"echo '--- LOG TAIL ---'; tail -n 25 {args.remote_out}/train.log 2>/dev/null || echo '(no train.log yet)'; "
        f"echo '--- METRICS TAIL ---'; tail -n 5 {args.remote_out}/metrics.jsonl 2>/dev/null || echo '(no metrics.jsonl yet)'"
    )
    run(ssh_cmd(args.host, args.port, args.user, remote), check=False)


def cmd_pull(args) -> None:
    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    run(
        [
            "rsync", "-avz", "--progress",
            "-e", f"ssh -p {args.port} -o StrictHostKeyChecking=no",
            "--include", "best.pt",
            "--include", "metrics.jsonl",
            "--include", "resolved_config.yaml",
            "--include", "samples/***",
            "--include", "export_n6/***",
            "--exclude", "*",
            f"{args.user}@{args.host}:{args.remote_out}/",
            f"{local_out}/",
        ]
    )
    print(f"[OK] Pulled checkpoints, samples & ONNX exports into {local_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Vast.ai Remote Control CLI for RT-DETR-N6-Depth")
    ap.add_argument("--host", type=str, required=True, help="Vast.ai SSH host (e.g. ssh8.vast.ai)")
    ap.add_argument("--port", type=int, required=True, help="Vast.ai SSH port")
    ap.add_argument("--user", type=str, default="root")
    ap.add_argument("--remote-dir", type=str, default="/workspace/rtdetrn6")
    ap.add_argument("--remote-out", type=str, default="/workspace/runs/rtdetr_n6_coco_depth")

    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("sync", help="Rsync training code & NPU profiles to Vast.ai")

    p_setup = sub.add_parser("setup", help="Install dependencies and download COCO 2017")
    p_setup.add_argument("--val-only", action="store_true", help="Only download val2017 (fast test)")

    p_train = sub.add_parser("train", help="Launch pseudo-depth generation + training in tmux")
    p_train.add_argument("--variant", default="small", choices=["nano", "small", "base"])
    p_train.add_argument("--epochs", type=int, default=72)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--depth-teacher", default="small", choices=["small", "base", "large"])
    p_train.add_argument("--robot-subset", action="store_true", help="Filter COCO to 20 tabletop graspable classes")
    p_train.add_argument("--stage2-sim", action="store_true", help="Automatically run Stage-2 Eye-in-Hand Robot Arm Digital Twin fine-tuning after Stage-1 COCO")

    sub.add_parser("status", help="Inspect remote GPU, tmux sessions, and latest training logs")

    p_pull = sub.add_parser("pull", help="Pull best.pt, samples, and ONNX exports from Vast.ai")
    p_pull.add_argument("--local-out", type=str, default="remote_runs/rtdetr_n6")

    args = ap.parse_args()
    {
        "sync": cmd_sync,
        "setup": cmd_setup,
        "train": cmd_train,
        "status": cmd_status,
        "pull": cmd_pull,
    }[args.action](args)


if __name__ == "__main__":
    main()
