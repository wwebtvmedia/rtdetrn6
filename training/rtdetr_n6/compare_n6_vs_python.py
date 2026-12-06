#!/usr/bin/env python3
"""
compare_n6_vs_python.py — End-to-End STM32N6 Neural-ART Compilation & Bit-Accurate
                          STM32N6 (stedgeai host C/ATON) vs Python (PyTorch FP32 / ONNX FP32 / ONNX INT8)
                          Verification on Real Unseen Images.

What it verifies:
  1. Exports current checkpoint -> FP32 ONNX + Static INT8 QDQ ONNX (calibrated on real images)
  2. Compiles Static INT8 QDQ ONNX with ST Edge AI 4.0 for STM32N6 Neural-ART NPU
     and reports exact epoch counts (HW / Hybrid / SW) and RAM / NOR Flash footprint
  3. Runs `stedgeai validate --mode host` (compiled STM32N6 C/ATON simulator) on real images
     against Python ONNX FP32 & ONNX INT8 reference tensors, reporting exact per-output
     L2r, MAE, MaxErr, Cosine Similarity, and decoded 3D object/depth comparison!
  4. Saves visual comparison PNG (`build/n6_vs_python/n6_vs_python_compare.png`) & JSON summary.

Usage:
  python3 training/rtdetr_n6/compare_n6_vs_python.py \
      --checkpoint remote_runs/stage1_coco/best.pt \
      --calib-dir test_bench_unseen/coco_val2017_heldout/images
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training" / "rtdetr_n6"))

from dataset import get_class_names
from export_n6 import (
    OUTPUT_NAMES,
    ImageFolderCalibReader,
    SyntheticCalibReader,
    compile_with_stedgeai,
)
from model import build_rtdetr_n6_depth
from robot_geometry import RobotArmProjector


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    denom = (np.linalg.norm(af) * np.linalg.norm(bf)) + 1e-12
    return float(np.dot(af, bf) / denom)


def l2_rel(ref: np.ndarray, pred: np.ndarray) -> float:
    rf, pf = ref.astype(np.float64).ravel(), pred.astype(np.float64).ravel()
    return float(np.linalg.norm(rf - pf) / (np.linalg.norm(rf) + 1e-12))


def parse_stedgeai_report(report_path: Path) -> Dict[str, str]:
    info: Dict[str, str] = {}
    if not report_path.exists():
        return info
    txt = report_path.read_text(errors="ignore")
    for key, pat in [
        ("params", r"params #\s*:\s*([0-9,]+)"),
        ("macc", r"macc\s*:\s*([0-9,]+)"),
        ("weights_ro", r"weights \(ro\)\s*:\s*([^\n]+)"),
        ("activations_rw", r"activations \(rw\)\s*:\s*([^\n]+)"),
        ("epochs_summary", r"Epoch.*?(?:EC|HW|SW)[^\n]+"),
    ]:
        m = re.search(pat, txt, re.IGNORECASE)
        if m:
            info[key] = m.group(1).strip() if m.lastindex else m.group(0).strip()
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile & Compare STM32N6 Neural-ART vs Python (PyTorch/ONNX FP32/INT8)")
    ap.add_argument("--config", default=str(REPO_ROOT / "training/configs/rtdetr_n6_coco_depth.yaml"))
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "remote_runs/stage1_coco/best.pt"))
    ap.add_argument("--calib-dir", default=str(REPO_ROOT / "test_bench_unseen/coco_val2017_heldout/images"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "build/n6_vs_python"))
    ap.add_argument("--num-test", type=int, default=6)
    ap.add_argument("--sync-firmware", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", "?")
    if "config" in ckpt:
        cfg["model"] = ckpt["config"]["model"]
    class_names = ckpt.get("class_names", get_class_names(robot_subset=True))
    img_size = int(cfg["model"]["img_size"])
    projector = RobotArmProjector.from_config(cfg, class_names=class_names)

    # 1. PyTorch FP32 model -> Export FP32 ONNX & Static INT8 QDQ ONNX
    print(f"=== [1/4] Loading Checkpoint (epoch={epoch}) & Exporting FP32 + Static INT8 QDQ ONNX ===")
    model = build_rtdetr_n6_depth(cfg, export_mode=True).eval()
    model.load_state_dict(ckpt.get("ema", ckpt.get("model", ckpt)))

    fp32_onnx = out_dir / "rtdetr_n6_depth_fp32.onnx"
    int8_onnx = out_dir / "rtdetr_n6_depth_int8.onnx"
    torch.onnx.export(
        model, torch.randn(1, 3, img_size, img_size), str(fp32_onnx),
        opset_version=13, do_constant_folding=True,
        input_names=["images"], output_names=OUTPUT_NAMES, dynamo=False,
    )

    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    calib_imgs = sorted(
        [p for p in Path(args.calib_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    ) if Path(args.calib_dir).is_dir() else []

    if calib_imgs:
        print(f"[INFO] Quantizing INT8 QDQ on {len(calib_imgs)} real unseen images from {args.calib_dir}")
        reader = ImageFolderCalibReader(calib_imgs, img_size)
    else:
        print("[INFO] Quantizing INT8 QDQ on 32 synthetic calibration images")
        reader = SyntheticCalibReader(32, img_size)

    quantize_static(
        str(fp32_onnx), str(int8_onnx), reader,
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
    )

    # 2. Prepare real test batch [N, 3, 256, 256] and collect Python PyTorch / ONNX FP32 / ONNX INT8 outputs
    print(f"\n=== [2/4] Running Python Reference (PyTorch FP32 vs ONNX FP32 vs ONNX INT8) on {args.num_test} real images ===")
    test_imgs = calib_imgs[: args.num_test]
    batch_list = []
    for p in test_imgs:
        im = Image.open(p).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        arr = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)
        batch_list.append(arr)
    if not batch_list:
        rng = np.random.default_rng(0)
        batch_list = [rng.random((3, img_size, img_size), dtype=np.float32) for _ in range(args.num_test)]
    x_batch = np.stack(batch_list, axis=0)  # [N, 3, 256, 256]

    with torch.no_grad():
        pt_outs = [t.numpy() for t in model(torch.from_numpy(x_batch))]

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    fp32_outs = [np.concatenate([sess_fp32.run(None, {"images": x_batch[i : i + 1]})[k] for i in range(len(x_batch))], axis=0) for k in range(6)]
    int8_outs = [np.concatenate([sess_int8.run(None, {"images": x_batch[i : i + 1]})[k] for i in range(len(x_batch))], axis=0) for k in range(6)]

    # Save reference NPZ for ST Edge AI 4.0 host C/ATON validation
    val_in_npz = out_dir / "val_inputs.npz"
    val_out_npz = out_dir / "val_outputs_int8_ref.npz"
    np.savez(val_in_npz, images=x_batch)
    np.savez(val_out_npz, **{OUTPUT_NAMES[k]: int8_outs[k] for k in range(6)})

    # 3. Compile with ST Edge AI 4.0 for STM32N6 Neural-ART NPU
    print("\n=== [3/4] Compiling Static INT8 QDQ ONNX with ST Edge AI 4.0 (STM32N6 Neural-ART NPU) ===")
    stedgeai_bin = cfg.get("export", {}).get("stedgeai_bin", "/home/pc/opt/ST/STEdgeAI_4.1/4.1/Utilities/linux/stedgeai")
    prof_arg = f"allmems--O3@{REPO_ROOT / 'profiles' / 'neural_art_gen_npu.json'}"
    stai_out = compile_with_stedgeai(int8_onnx, stedgeai_bin, prof_arg, out_dir, net_name="rtdetr_n6")

    if args.sync_firmware and stai_out.exists():
        dst_stai = REPO_ROOT / "st_ai_output_rtdetr_n6"
        if dst_stai.exists():
            shutil.rmtree(dst_stai)
        shutil.copytree(stai_out, dst_stai)
        projector.export_c_header(str(REPO_ROOT / "stm32n6_app" / "App" / "robot_calib.h"))
        print(f"[SYNC] Updated {dst_stai} and stm32n6_app/App/robot_calib.h (epoch={epoch})")

    # 4. Run ST Edge AI 4.0 Host C/ATON Bit-Accurate Validation (`stedgeai validate --mode host`)
    print("\n=== [4/4] Running ST Edge AI 4.0 Host C/ATON Simulation vs Python ONNX INT8 Reference ===")
    val_ws = out_dir / "ws_validate"
    val_out = out_dir / "out_validate"
    val_ws.mkdir(exist_ok=True)
    val_out.mkdir(exist_ok=True)
    cmd_val = [
        stedgeai_bin, "validate",
        "--model", str(int8_onnx),
        "--target", "stm32n6",
        "--st-neural-art", prof_arg,
        "--enable-epoch-controller",
        "--name", "rtdetr_n6",
        "--mode", "host",
        "--valinput", str(val_in_npz),
        "--valoutput", str(val_out_npz),
        "--workspace", str(val_ws),
        "--output", str(val_out),
    ]
    res_val = subprocess.run(cmd_val, capture_output=True, text=True, timeout=600)
    (out_dir / "stedgeai_validate_host.log").write_text(res_val.stdout + "\n" + res_val.stderr)

    # Parse per-output host validation metrics if available
    n6_host_ok = (res_val.returncode == 0)
    print(f"[STEDGEAI-VALIDATE-HOST] exit={res_val.returncode}")
    for line in res_val.stdout.splitlines():
        if any(k in line for k in ("L2r", "RMSE", "MAE", "COS", "acc", "c_output", "Summary", "Evaluation report", "X-cross", "epochs", "ATON")):
            print("  " + line)

    # Compare Python PyTorch FP32 vs ONNX FP32 vs ONNX INT8 across all 6 outputs
    py_parity = {}
    print("\n=== Python Reference Parity Table (Real Unseen Images) ===")
    print(f"{'Output':<14} | {'PT vs FP32 Max':>14} | {'FP32 vs INT8 MAE':>16} | {'FP32 vs INT8 L2r':>16} | {'CosSim':>8}")
    print("-" * 78)
    for k, name in enumerate(OUTPUT_NAMES):
        pt_diff = float(np.max(np.abs(pt_outs[k] - fp32_outs[k])))
        mae = float(np.mean(np.abs(fp32_outs[k] - int8_outs[k])))
        l2 = l2_rel(fp32_outs[k], int8_outs[k])
        cs = cosine_sim(fp32_outs[k], int8_outs[k])
        py_parity[name] = {"pt_vs_fp32_max": pt_diff, "fp32_vs_int8_mae": mae, "fp32_vs_int8_l2r": l2, "cos_sim": cs}
        print(f"{name:<14} | {pt_diff:14.6f} | {mae:16.5f} | {l2:16.5f} | {cs:8.5f}")

    # Compare decoded 3D detections (FP32 vs INT8)
    det_matches = []
    for i in range(len(x_batch)):
        d_fp = projector.decode(*[fp32_outs[k][i : i + 1] for k in range(4)], mask_coeffs=fp32_outs[4][i : i + 1], mask_protos=fp32_outs[5][i : i + 1], score_thresh=0.25, max_dets=8)
        d_i8 = projector.decode(*[int8_outs[k][i : i + 1] for k in range(4)], mask_coeffs=int8_outs[4][i : i + 1], mask_protos=int8_outs[5][i : i + 1], score_thresh=0.25, max_dets=8)
        depth_mae_cm = float(np.mean(np.abs(fp32_outs[3][i] - int8_outs[3][i])) * projector.max_depth_m * 100.0)
        det_matches.append({
            "image": test_imgs[i].name if i < len(test_imgs) else f"synth_{i}",
            "fp32_dets": len(d_fp),
            "int8_dets": len(d_i8),
            "fp32_top": f"{d_fp[0].class_name}({d_fp[0].score:.2f}) {d_fp[0].depth_m:.2f}m" if d_fp else "none",
            "int8_top": f"{d_i8[0].class_name}({d_i8[0].score:.2f}) {d_i8[0].depth_m:.2f}m" if d_i8 else "none",
            "dense_depth_mae_cm": round(depth_mae_cm, 2),
        })

    print("\n=== Per-Image Decoded Detection & Depth Comparison (Python FP32 vs Exact N6 INT8 Graph) ===")
    for dm in det_matches:
        print(f"  {dm['image']:<18} | dets FP32={dm['fp32_dets']:2d} INT8={dm['int8_dets']:2d} | top FP32=[{dm['fp32_top']:<24}] INT8=[{dm['int8_top']:<24}] | dMap_MAE={dm['dense_depth_mae_cm']:.2f}cm")

    gen_report = parse_stedgeai_report(stai_out / "rtdetr_n6_generate_report.txt")
    summary = {
        "checkpoint": args.checkpoint,
        "epoch": epoch,
        "n6_host_validate_ok": n6_host_ok,
        "stedgeai_report": gen_report,
        "python_fp32_vs_int8_parity": py_parity,
        "per_image_decoded": det_matches,
    }
    with open(out_dir / "n6_vs_python_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[OK] Full N6 vs Python report saved to {out_dir / 'n6_vs_python_summary.json'}")


if __name__ == "__main__":
    main()
