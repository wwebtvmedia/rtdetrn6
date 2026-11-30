#!/usr/bin/env python3
"""
push_to_hf.py — Upload RT-DETR-N6-Depth training checkpoints, ONNX FP32/INT8 QDQ,
metrics, sample visuals, and STM32N6 Neural-ART artifacts to Hugging Face Hub.

Authentication (uses first available):
  1. --token <hf_...>
  2. HF_TOKEN / HUGGING_FACE_HUB_TOKEN environment variable
  3. Saved CLI login (`hf auth login` -> ~/.cache/huggingface/token)

Usage:
  python3 training/rtdetr_n6/push_to_hf.py --repo-id <user>/rtdetr-n6-depth-robot
  python3 training/rtdetr_n6/push_to_hf.py --repo-id <user>/rtdetr-n6-depth-robot --private
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]


def summarize_metrics(metrics_path: Path) -> Dict[str, Any]:
    if not metrics_path.exists():
        return {"epochs": 0}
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
        return {"epochs": 0}
    val_rows = [r for r in rows if "val_f1_50" in r]
    return {
        "epochs": len(rows),
        "latest_epoch": rows[-1].get("epoch", len(rows) - 1),
        "final_loss": rows[-1].get("loss_total", float("nan")),
        "best_f1_50": max((r["val_f1_50"] for r in val_rows), default=0.0),
        "best_rmse_m": min((r["val_depth_rmse_m"] for r in val_rows), default=float("nan")),
        "best_delta1": max((r["val_depth_delta1"] for r in val_rows), default=0.0),
        "best_3d_cm": min((r["val_pos3d_err_cm"] for r in val_rows if r.get("val_pos3d_err_cm", 0) > 0), default=float("nan")),
    }


def fmt_num(v: Any, fmt: str = ".3f", suffix: str = "") -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:{fmt}}{suffix}"
    return "n/a"


def build_model_card(repo_id: str, s1: Dict[str, Any], s2: Dict[str, Any], has_n6_bin: bool) -> str:
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""---
license: mit
library_name: pytorch
pipeline_tag: object-detection
tags:
  - stm32n6
  - neural-art
  - rt-detr
  - monocular-depth
  - instance-segmentation
  - robotics
  - robot-arm
  - onnx
  - int8-quantization
  - mujoco
  - azure-digital-twins
datasets:
  - detection-datasets/coco
---

# RT-DETR-N6-Depth ({repo_id})

**STM32N6 Neural-ART NPU-native Real-Time Detection Transformer (`RTDETRN6Depth`)** jointly predicting:
1. **2D Bounding Boxes + 20 Robot-Graspable Object Classes** (NMS-free Hungarian-matched queries)
2. **Prototype Instance Shape Masks** (`MaskProtoHead`, 64×64) for PCA grasp orientation $\\theta$ and minor-axis grip width
3. **Per-Object Metric Depth** $(z, \\log\\sigma)$ + **Dense Metric Depth Map** (FastDepth decoder) for 3D camera/robot-frame $(X, Y, Z)$ back-projection

Compiled with **ST Edge AI 4.0** using 100% 4D static INT8 QDQ operators (**0 pure-SW epochs, 0 B PSRAM spill** on STM32N6570-DK).

- Source repository: `https://github.com/wwebtvmedia/rtdetrn6`
- Uploaded: `{now}`

## Training Summary

| Stage | Dataset | Epochs | Final Loss | Best F1@50 | Best Depth RMSE | Best $\\delta < 1.25$ | Best 3D Error |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stage 1** | COCO 2017 (20 robot classes) + Depth Anything V2 Metric Indoor | {s1.get('epochs', 0)} | {fmt_num(s1.get('final_loss'))} | {fmt_num(s1.get('best_f1_50'))} | {fmt_num(s1.get('best_rmse_m'), '.3f', ' m')} | {fmt_num(s1.get('best_delta1'))} | {fmt_num(s1.get('best_3d_cm'), '.1f', ' cm')} |
| **Stage 2** | MuJoCo 6-DOF Eye-in-Hand Robot Arm + Azure Digital Twins (DTDL v3) | {s2.get('epochs', 0)} | {fmt_num(s2.get('final_loss'))} | {fmt_num(s2.get('best_f1_50'))} | {fmt_num(s2.get('best_rmse_m'), '.3f', ' m')} | {fmt_num(s2.get('best_delta1'))} | {fmt_num(s2.get('best_3d_cm'), '.1f', ' cm')} |

## Repository Layout

- `stage1_coco/` — Stage 1 PyTorch checkpoint (`best.pt`), `metrics.jsonl`, `resolved_config.yaml`, `samples/`, and `export_n6/` (`rtdetr_n6_depth_fp32.onnx`, `rtdetr_n6_depth_int8.onnx`, `robot_calib.h`)
- `stage2_mujoco/` — Stage 2 MuJoCo eye-in-hand fine-tuned checkpoint, INT8 QDQ ONNX, and closed-loop visual servoing evaluation (`sim_eval/`)
- `CONVERGENCE_REPORT.md` — Final autonomous training & convergence report
{"- `stm32n6_artifacts/` — Ready-to-flash STM32N6570-DK Neural-ART NPU weights (`rtdetr_n6_atonbuf.xSPI2.raw`) and signed camera firmware (`rtdetr_n6_cam_trusted.bin`)" if has_n6_bin else ""}

## Quick PC Webcam Test (Exact Same INT8 QDQ Graph as STM32N6)

```bash
git clone https://github.com/wwebtvmedia/rtdetrn6.git
cd rtdetrn6
python3 training/rtdetr_n6/test_camera_pc.py \\
    --model stage2_mujoco/export_n6/rtdetr_n6_depth_int8.onnx \\
    --config training/configs/rtdetr_n6_digital_twin_finetune.yaml \\
    --source 0
```
"""


def stage_files(local_root: Path, staging_dir: Path, include_n6_artifacts: bool) -> bool:
    """Copy curated training artifacts (skipping huge/noisy files) into a clean staging folder."""
    has_any = False

    def copy_if(src: Path, dst: Path):
        nonlocal has_any
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            has_any = True

    def copy_tree_filtered(src_dir: Path, dst_dir: Path, exts: Optional[set] = None):
        nonlocal has_any
        if not src_dir.is_dir():
            return
        for p in src_dir.rglob("*"):
            if not p.is_file():
                continue
            if exts is not None and p.suffix.lower() not in exts:
                continue
            rel = p.relative_to(src_dir)
            out_p = dst_dir / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out_p)
            has_any = True

    for stage_name in ("stage1_coco", "stage2_mujoco"):
        s_dir = local_root / stage_name
        if not s_dir.is_dir():
            continue
        dst = staging_dir / stage_name
        for fname in ("best.pt", "metrics.jsonl", "resolved_config.yaml", "train.log"):
            copy_if(s_dir / fname, dst / fname)
        copy_tree_filtered(s_dir / "samples", dst / "samples", {".png", ".jpg"})
        copy_tree_filtered(s_dir / "export_n6", dst / "export_n6", {".onnx", ".json", ".h", ".yaml", ".txt"})
        copy_tree_filtered(s_dir / "sim_eval", dst / "sim_eval", {".json", ".jsonl", ".png", ".txt"})

    copy_if(local_root / "CONVERGENCE_REPORT.md", staging_dir / "CONVERGENCE_REPORT.md")

    has_n6_bin = False
    if include_n6_artifacts:
        n6_out = staging_dir / "stm32n6_artifacts"
        candidates = [
            REPO_ROOT / "st_ai_output_rtdetr_n6" / "rtdetr_n6_atonbuf.xSPI2.raw",
            REPO_ROOT / "st_ai_output_rtdetr_n6" / "rtdetr_n6_generate_report.txt",
            REPO_ROOT / "build" / "rtdetr_n6_cam_trusted.bin",
            REPO_ROOT / "stm32n6_app" / "build" / "rtdetr_n6_cam_trusted.bin",
            REPO_ROOT / "stm32n6_app" / "App" / "robot_calib.h",
        ]
        for c in candidates:
            if c.is_file():
                copy_if(c, n6_out / c.name)
                has_n6_bin = True

        copy_if(REPO_ROOT / "build" / "rtdetr_n6_depth_android.apk", staging_dir / "android_artifacts" / "rtdetr_n6_depth_android.apk")
        copy_if(REPO_ROOT / "test_bench_unseen" / "benchmark_results.json", staging_dir / "benchmarks" / "external_benchmark_results.json")
        copy_if(REPO_ROOT / "test_bench_unseen" / "nyu_kinect_verification.png", staging_dir / "benchmarks" / "nyu_kinect_verification.png")
        copy_if(REPO_ROOT / "test_bench_unseen" / "coco_heldout_verification.png", staging_dir / "benchmarks" / "coco_heldout_verification.png")
        copy_if(REPO_ROOT / "build" / "n6_vs_python" / "n6_vs_python_summary.json", staging_dir / "benchmarks" / "n6_vs_python_summary.json")

    if not has_any:
        raise RuntimeError(f"No training artifacts found under {local_root}")
    return has_n6_bin


def push_to_huggingface(
    repo_id: str,
    local_root: Path,
    token: Optional[str] = None,
    private: bool = False,
    include_n6_artifacts: bool = True,
    commit_message: Optional[str] = None,
) -> str:
    from huggingface_hub import HfApi

    resolved_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=resolved_token)

    # Verify auth early with a clear error message
    who = api.whoami()
    hf_user = who.get("name", "unknown")
    if "/" not in repo_id:
        repo_id = f"{hf_user}/{repo_id}"

    print(f"[HF] Authenticated as '{hf_user}'. Target model repo: '{repo_id}' (private={private})", flush=True)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=private)

    s1 = summarize_metrics(local_root / "stage1_coco" / "metrics.jsonl")
    s2 = summarize_metrics(local_root / "stage2_mujoco" / "metrics.jsonl")

    with tempfile.TemporaryDirectory(prefix="hf_rtdetr_n6_") as tmp:
        staging = Path(tmp)
        has_n6_bin = stage_files(local_root, staging, include_n6_artifacts=include_n6_artifacts)
        card = build_model_card(repo_id, s1, s2, has_n6_bin=has_n6_bin)
        (staging / "README.md").write_text(card)

        msg = commit_message or (
            f"Upload RT-DETR-N6-Depth artifacts (S1 ep={s1.get('epochs', 0)}, S2 ep={s2.get('epochs', 0)})"
        )
        print(f"[HF] Uploading folder to https://huggingface.co/{repo_id} ...", flush=True)
        api.upload_folder(
            folder_path=str(staging),
            repo_id=repo_id,
            repo_type="model",
            commit_message=msg,
        )

    url = f"https://huggingface.co/{repo_id}"
    print(f"[HF][OK] Successfully pushed training artifacts to {url}", flush=True)
    return url


def main() -> None:
    ap = argparse.ArgumentParser(description="Push RT-DETR-N6-Depth training artifacts to Hugging Face Hub")
    ap.add_argument("--repo-id", required=True, help="HF repo id, e.g. 'username/rtdetr-n6-depth-robot' or just 'rtdetr-n6-depth-robot'")
    ap.add_argument("--local-root", default=str(REPO_ROOT / "remote_runs"), help="Directory containing stage1_coco / stage2_mujoco")
    ap.add_argument("--token", default=None, help="Optional HF token (otherwise uses HF_TOKEN or `hf auth login`)")
    ap.add_argument("--private", action="store_true", help="Create/use a private HF model repo")
    ap.add_argument("--no-n6-artifacts", action="store_true", help="Skip stm32n6_artifacts binary/weights upload")
    ap.add_argument("--message", default=None, help="Custom HF commit message")
    args = ap.parse_args()

    push_to_huggingface(
        repo_id=args.repo_id,
        local_root=Path(args.local_root),
        token=args.token,
        private=args.private,
        include_n6_artifacts=not args.no_n6_artifacts,
        commit_message=args.message,
    )


if __name__ == "__main__":
    main()
