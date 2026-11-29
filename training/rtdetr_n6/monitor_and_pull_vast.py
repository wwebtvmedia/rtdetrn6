#!/usr/bin/env python3
"""
monitor_and_pull_vast.py — Standalone Autonomous Vast.ai Monitor, Artifact Puller,
                           Convergence Analyzer & STM32N6 Auto-Finalizer.

Runs 100% independently on your local PC (no AI agent or API tokens required!).

Features:
  1. Checks Vast.ai GPU health (utilization, VRAM, temp), tmux session `rtdetr_train`,
     and remaining Vast.ai credit.
  2. Periodically pulls (`rsync`) Stage-1 COCO (`/workspace/runs/rtdetr_n6_coco_depth`)
     and Stage-2 MuJoCo Digital Twin (`/workspace/runs/rtdetr_n6_digital_twin`):
       - `best.pt`, `metrics.jsonl`, `resolved_config.yaml`, `samples/`, `export_n6/`, `sim_eval/`
  3. Checks mathematical convergence from `metrics.jsonl`:
       - Detects NaN/Inf, loss divergence, overfitting, or plateau
       - Writes live Markdown report: `remote_runs/CONVERGENCE_REPORT.md`
  4. On completion (or low credit < `--min-credit`):
       - Performs final pull
       - Optionally (`--auto-compile-n6`) compiles the pulled checkpoint locally via
         ST Edge AI 4.0 and builds/signs STM32N6 camera firmware (`scripts/build_rtdetr_n6.sh`)
       - Optionally (`--auto-stop-on-done`) stops the Vast.ai instance after pull!

Usage:
  # Single check + pull + convergence report right now:
  python3 training/rtdetr_n6/monitor_and_pull_vast.py --once

  # Continuous background watchdog (every 15 minutes):
  nohup python3 -u training/rtdetr_n6/monitor_and_pull_vast.py \
      --interval 900 --auto-compile-n6 >> remote_runs/monitor.log 2>&1 &
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def run_cmd(cmd: List[str], timeout: int = 120) -> Tuple[int, str, str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return res.returncode, res.stdout, res.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "Command timed out"
    except Exception as exc:
        return 1, "", str(exc)


def ssh_exec(host: str, port: int, user: str, remote_cmd: str, timeout: int = 30) -> Tuple[int, str, str]:
    return run_cmd(
        [
            "ssh", "-p", str(port),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=12",
            f"{user}@{host}",
            remote_cmd,
        ],
        timeout=timeout,
    )


def get_vast_credit() -> Optional[float]:
    vast_bin = shutil.which("vastai") or str(Path.home() / ".local" / "bin" / "vastai")
    if not Path(vast_bin).exists():
        return None
    rc, out, _ = run_cmd([vast_bin, "show", "user", "--raw"], timeout=20)
    if rc != 0:
        return None
    try:
        data = json.loads(out)
        return float(data.get("credit", 0.0))
    except Exception:
        return None


def pull_stage(host: str, port: int, user: str, remote_dir: str, local_dir: Path) -> bool:
    rc, out, _ = ssh_exec(host, port, user, f"[ -d '{remote_dir}' ] && echo EXISTS || echo MISSING")
    if rc != 0 or "EXISTS" not in out:
        return False
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "rsync", "-az", "--partial",
        "-e", f"ssh -p {port} -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=12",
        "--include", "best.pt",
        "--include", "metrics.jsonl",
        "--include", "resolved_config.yaml",
        "--include", "train.log",
        "--include", "samples/",
        "--include", "samples/*.png",
        "--include", "export_n6/",
        "--include", "export_n6/***",
        "--include", "sim_eval/",
        "--include", "sim_eval/***",
        "--exclude", "*",
        f"{user}@{host}:{remote_dir}/",
        f"{local_dir}/",
    ]
    rc, _, err = run_cmd(cmd, timeout=300)
    if rc != 0:
        print(f"[WARN] rsync failed for {remote_dir}: {err.strip()}", flush=True)
        return False
    return True


def analyze_convergence(metrics_path: Path, stage_name: str) -> Dict[str, Any]:
    if not metrics_path.exists():
        return {"stage": stage_name, "status": "PENDING", "epochs": 0, "alerts": []}

    rows: List[dict] = []
    with open(metrics_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue

    if not rows:
        return {"stage": stage_name, "status": "EMPTY", "epochs": 0, "alerts": []}

    alerts: List[str] = []
    latest = rows[-1]
    losses = [r.get("loss_total", float("nan")) for r in rows]

    # 1. NaN / Inf check
    if any((not isinstance(x, (int, float))) or math.isnan(x) or math.isinf(x) for x in losses[-5:]):
        alerts.append("CRITICAL: NaN/Inf detected in recent training loss!")

    finite_losses = [x for x in losses if isinstance(x, (int, float)) and math.isfinite(x)]
    min_loss = min(finite_losses) if finite_losses else float("nan")
    cur_loss = finite_losses[-1] if finite_losses else float("nan")

    # 2. Divergence check
    if len(finite_losses) >= 5 and cur_loss > min_loss * 1.20:
        alerts.append(f"WARNING: Loss divergence (cur={cur_loss:.3f} > 1.2x min={min_loss:.3f})")

    # 3. Validation metrics & overfitting check
    val_rows = [r for r in rows if "val_f1_50" in r]
    best_f1 = max((r["val_f1_50"] for r in val_rows), default=0.0)
    best_rmse = min((r["val_depth_rmse_m"] for r in val_rows), default=float("nan"))
    best_d1 = max((r["val_depth_delta1"] for r in val_rows), default=0.0)
    best_3d = min((r["val_pos3d_err_cm"] for r in val_rows if r.get("val_pos3d_err_cm", 0) > 0), default=float("nan"))

    if len(val_rows) >= 4:
        val_losses = [r.get("val_loss_total", float("nan")) for r in val_rows]
        val_fin = [x for x in val_losses if math.isfinite(x)]
        if val_fin and val_fin[-1] > min(val_fin) * 1.15 and cur_loss < min_loss * 1.05:
            alerts.append(f"WARNING: Possible overfitting (val_loss={val_fin[-1]:.3f} vs min={min(val_fin):.3f})")

        # Plateau detection over last 5 validation checks
        recent_f1 = [r["val_f1_50"] for r in val_rows[-5:]]
        if len(recent_f1) == 5 and (max(recent_f1) - min(recent_f1)) < 0.005 and best_f1 > 0.05:
            alerts.append("INFO: Validation F1@50 plateaued over last 5 evals")

    # Trend string
    if len(finite_losses) >= 2:
        delta = finite_losses[-1] - finite_losses[0]
        trend = f"{finite_losses[0]:.3f} -> {finite_losses[-1]:.3f} ({delta:+.3f})"
    else:
        trend = f"{cur_loss:.3f}"

    status = "ALERT" if any("CRITICAL" in a or "WARNING" in a for a in alerts) else "CONVERGING"
    return {
        "stage": stage_name,
        "status": status,
        "epochs": len(rows),
        "latest_epoch": latest.get("epoch", len(rows) - 1),
        "lr": latest.get("lr"),
        "loss_total": cur_loss,
        "loss_min": min_loss,
        "loss_trend": trend,
        "loss_vfl": latest.get("loss_vfl"),
        "loss_bbox": latest.get("loss_bbox"),
        "loss_mask": latest.get("loss_mask"),
        "loss_obj_depth": latest.get("loss_obj_depth"),
        "loss_dense_depth": latest.get("loss_dense_depth"),
        "best_val_f1_50": best_f1,
        "best_val_rmse_m": best_rmse,
        "best_val_delta1": best_d1,
        "best_val_pos3d_cm": best_3d,
        "latest_val": val_rows[-1] if val_rows else None,
        "alerts": alerts,
    }


def write_report(
    out_md: Path,
    ts: str,
    gpu_line: str,
    tmux_alive: bool,
    credit: Optional[float],
    log_tail: str,
    s1: Dict[str, Any],
    s2: Dict[str, Any],
) -> None:
    def fmt_stage(st: Dict[str, Any]) -> str:
        if st["epochs"] == 0:
            return f"### {st['stage']}\n- Status: **{st['status']}** (no epochs logged yet)\n"
        lv = st.get("latest_val") or {}
        lines = [
            f"### {st['stage']} — **{st['status']}**",
            f"- Epochs completed: `{st['epochs']}` (latest `ep={st['latest_epoch']}`, `lr={st['lr']}`)",
            f"- Total Loss trend: `{st['loss_trend']}` (min `{st['loss_min']:.4f}`)",
            f"- Components (latest): `vfl={st['loss_vfl']}` | `box={st['loss_bbox']}` | `mask={st['loss_mask']}` | `obj_d={st['loss_obj_depth']}` | `dense_d={st['loss_dense_depth']}`",
            f"- Best Validation: `F1@50={st['best_val_f1_50']:.3f}` | `Depth RMSE={st['best_val_rmse_m']:.3f}m` | `delta1={st['best_val_delta1']:.3f}` | `3D err={st['best_val_pos3d_cm']:.1f}cm`",
        ]
        if lv:
            lines.append(
                f"- Latest Validation (ep {lv.get('epoch')}): `F1@50={lv.get('val_f1_50', 0):.3f}` | "
                f"`RMSE={lv.get('val_depth_rmse_m', 0):.3f}m` | `d1={lv.get('val_depth_delta1', 0):.3f}` | `3D={lv.get('val_pos3d_err_cm', 0):.1f}cm`"
            )
        if st["alerts"]:
            lines.append("- Alerts:")
            for a in st["alerts"]:
                lines.append(f"  - **{a}**")
        return "\n".join(lines) + "\n"

    def clean_log_tail(raw: str, max_lines: int = 30) -> str:
        cleaned = []
        for raw_line in raw.splitlines():
            parts = [p for p in raw_line.split("\r") if p.strip()]
            if parts:
                cleaned.append(parts[-1])
        return "\n".join(cleaned[-max_lines:])

    credit_str = f"${credit:.3f}" if credit is not None else "unknown"
    md = [
        f"# RT-DETR-N6-Depth Autonomous Monitor & Convergence Report",
        f"- Updated: `{ts}`",
        f"- Vast.ai GPU: `{gpu_line}`",
        f"- tmux `rtdetr_train`: `{'RUNNING' if tmux_alive else 'STOPPED / FINISHED'}`",
        f"- Remaining Vast.ai Credit: `{credit_str}`",
        "",
        fmt_stage(s1),
        fmt_stage(s2),
        "### Latest Remote Log Tail",
        "```text",
        clean_log_tail(log_tail),
        "```",
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md))


def compile_n6_locally(stage2_dir: Path, stage1_dir: Path) -> None:
    """Compile the best available pulled checkpoint for STM32N6 Neural-ART NPU + build signed firmware."""
    if (stage2_dir / "best.pt").exists():
        ckpt = stage2_dir / "best.pt"
        cfg = REPO_ROOT / "training" / "configs" / "rtdetr_n6_digital_twin_finetune.yaml"
        calib_flag = ["--synthetic-calib", "--calib-samples", "32"]
    elif (stage1_dir / "best.pt").exists():
        ckpt = stage1_dir / "best.pt"
        cfg = REPO_ROOT / "training" / "configs" / "rtdetr_n6_coco_depth.yaml"
        calib_flag = ["--synthetic-calib", "--calib-samples", "32"]
    else:
        print("[N6-BUILD] No best.pt found locally yet — skipping N6 compile.", flush=True)
        return

    print(f"[N6-BUILD] Exporting & compiling {ckpt} via ST Edge AI 4.0...", flush=True)
    rc, out, err = run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "training" / "rtdetr_n6" / "export_n6.py"),
            "--config", str(cfg),
            "--checkpoint", str(ckpt),
            *calib_flag,
            "--out-dir", str(REPO_ROOT / "build" / "rtdetr_n6_export"),
            "--compile-stedgeai",
            "--sync-firmware",
        ],
        timeout=600,
    )
    print(out[-2000:], flush=True)
    if rc != 0:
        print(f"[N6-BUILD][ERR] export_n6.py failed ({rc}): {err[-1000:]}", flush=True)
        return

    print("[N6-BUILD] Building & signing STM32N6 camera firmware...", flush=True)
    rc2, out2, err2 = run_cmd(["bash", str(REPO_ROOT / "scripts" / "build_rtdetr_n6.sh")], timeout=300)
    print(out2[-1500:], flush=True)
    if rc2 != 0:
        print(f"[N6-BUILD][ERR] build_rtdetr_n6.sh failed ({rc2}): {err2[-1000:]}", flush=True)
    else:
        print("[N6-BUILD][OK] STM32N6 camera firmware & NPU weights ready to flash!", flush=True)


def run_cycle(args) -> bool:
    """Run one monitoring + pull + convergence check cycle. Returns True if training is finished."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stage1_local = Path(args.local_root) / "stage1_coco"
    stage2_local = Path(args.local_root) / "stage2_mujoco"
    report_path = Path(args.local_root) / "CONVERGENCE_REPORT.md"

    credit = get_vast_credit()
    rc_s, out_s, err_s = ssh_exec(
        args.host, args.port, args.user,
        "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader; "
        "echo '===TMUX==='; tmux has-session -t rtdetr_train 2>/dev/null && echo ALIVE || echo DEAD; "
        "echo '===LOG==='; tail -n 15 /workspace/runs/rtdetr_n6_coco_depth/train.log 2>/dev/null || echo '(no log)'",
    )

    if rc_s != 0:
        print(f"[{ts}] [ERR] SSH check failed (rc={rc_s}): {err_s.strip()}", flush=True)
        return False

    parts = out_s.split("===TMUX===")
    gpu_line = parts[0].strip().splitlines()[-1] if parts[0].strip() else "unknown"
    rest = parts[1].split("===LOG===") if len(parts) > 1 else ["DEAD", ""]
    tmux_alive = "ALIVE" in rest[0]
    log_tail = rest[1] if len(rest) > 1 else ""

    # Pull Stage 1 and Stage 2 artifacts
    pulled_s1 = pull_stage(args.host, args.port, args.user, args.remote_stage1, stage1_local)
    pulled_s2 = pull_stage(args.host, args.port, args.user, args.remote_stage2, stage2_local)

    # Analyze convergence
    s1 = analyze_convergence(stage1_local / "metrics.jsonl", "Stage 1 — COCO 2017 + Depth Anything V2")
    s2 = analyze_convergence(stage2_local / "metrics.jsonl", "Stage 2 — MuJoCo Eye-in-Hand Robot Arm")
    write_report(report_path, ts, gpu_line, tmux_alive, credit, log_tail, s1, s2)

    c_str = f"${credit:.3f}" if credit is not None else "n/a"
    print(
        f"[{ts}] GPU=({gpu_line}) | tmux={'ALIVE' if tmux_alive else 'DONE/DEAD'} | credit={c_str} | "
        f"S1: ep={s1['epochs']} ({s1['status']}, F1={s1.get('best_val_f1_50', 0):.3f}, RMSE={s1.get('best_val_rmse_m', float('nan')):.3f}m) | "
        f"S2: ep={s2['epochs']} ({s2['status']}, F1={s2.get('best_val_f1_50', 0):.3f}, RMSE={s2.get('best_val_rmse_m', float('nan')):.3f}m) | "
        f"pulled=(S1:{pulled_s1},S2:{pulled_s2})",
        flush=True,
    )
    for alert in s1["alerts"] + s2["alerts"]:
        print(f"  [CONVERGENCE] {alert}", flush=True)

    stage2_done = (stage2_local / "sim_eval" / "sim_eval_summary.json").exists()
    low_credit = (credit is not None) and (credit < args.min_credit)
    finished = stage2_done or (not tmux_alive and (s1["epochs"] > 0 or s2["epochs"] > 0))

    if low_credit:
        print(f"[{ts}] [ALERT] Vast.ai credit ({c_str}) below safety floor (${args.min_credit:.2f})! Final artifacts pulled to {args.local_root}.", flush=True)

    if finished or low_credit:
        if args.auto_compile_n6:
            compile_n6_locally(stage2_local, stage1_local)
        if args.push_hf_repo:
            print(f"[{ts}] [HF-PUSH] Uploading final artifacts to Hugging Face repo '{args.push_hf_repo}'...", flush=True)
            hf_cmd = [
                sys.executable, str(REPO_ROOT / "training" / "rtdetr_n6" / "push_to_hf.py"),
                "--repo-id", args.push_hf_repo,
                "--local-root", str(args.local_root),
            ]
            if args.hf_private:
                hf_cmd.append("--private")
            rc_hf, out_hf, err_hf = run_cmd(hf_cmd, timeout=900)
            if out_hf:
                print(out_hf[-1500:], flush=True)
            if rc_hf != 0:
                print(f"[{ts}] [HF-PUSH][ERR] push_to_hf.py failed ({rc_hf}): {err_hf[-1000:]}", flush=True)
        if args.auto_stop_on_done and args.instance_id and (stage2_done or low_credit):
            vast_bin = shutil.which("vastai") or str(Path.home() / ".local" / "bin" / "vastai")
            print(f"[{ts}] [AUTO-STOP] Stopping Vast.ai instance {args.instance_id} to preserve credit...", flush=True)
            run_cmd([vast_bin, "stop", "instance", str(args.instance_id)], timeout=30)
        return True

    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Vast.ai Monitor, Artifact Puller & Convergence Checker")
    ap.add_argument("--host", default="ssh4.vast.ai")
    ap.add_argument("--port", type=int, default=25970)
    ap.add_argument("--user", default="root")
    ap.add_argument("--instance-id", type=int, default=63160385)
    ap.add_argument("--remote-stage1", default="/workspace/runs/rtdetr_n6_coco_depth")
    ap.add_argument("--remote-stage2", default="/workspace/runs/rtdetr_n6_digital_twin")
    ap.add_argument("--local-root", default=str(REPO_ROOT / "remote_runs"))
    ap.add_argument("--interval", type=int, default=900, help="Polling interval in seconds (default 900 = 15 min)")
    ap.add_argument("--min-credit", type=float, default=0.45, help="Safety credit threshold ($) for final pull/stop")
    ap.add_argument("--once", action="store_true", help="Run a single check + pull + report and exit")
    ap.add_argument("--auto-compile-n6", action="store_true", help="Auto-compile pulled best.pt for STM32N6 on finish")
    ap.add_argument("--auto-stop-on-done", action="store_true", help="Auto-stop Vast.ai instance once Stage 2 finishes or low credit")
    ap.add_argument("--push-hf-repo", default=os.environ.get("HF_REPO_ID", ""), help="Hugging Face repo ID to push artifacts to when training finishes")
    ap.add_argument("--hf-private", action="store_true", help="Create/push to a private Hugging Face repo")
    args = ap.parse_args()

    Path(args.local_root).mkdir(parents=True, exist_ok=True)
    if args.once:
        run_cycle(args)
        return

    print(f"[START] Standalone monitor running every {args.interval}s -> {args.local_root}/CONVERGENCE_REPORT.md", flush=True)
    while True:
        done = run_cycle(args)
        if done:
            print("[EXIT] Monitoring complete.", flush=True)
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
