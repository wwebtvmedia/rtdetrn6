#!/usr/bin/env python3
"""
export_n6.py — Unified PC & STM32N6 ONNX Export, Static INT8 QDQ Quantization,
               and ST Edge AI 4.0 Neural-ART NPU Compiler.

Guarantees that the EXACT SAME Static INT8 QDQ ONNX model (`rtdetr_n6_depth_int8.onnx`)
is tested on PC via ONNXRuntime (`test_camera_pc.py`) AND compiled for the STM32N6570-DK
Neural-ART NPU via ST Edge AI 4.0!

Outputs in `--out-dir`:
  1. `rtdetr_n6_depth_fp32.onnx`          — Static FP32 ONNX (6 outputs: box + shape + depth)
  2. `rtdetr_n6_depth_int8.onnx`          — Static INT8 QDQ ONNX (identical model for PC & N6!)
  3. `robot_calib.h`                      — Pinhole + 4x4 hand-eye C header for STM32N6
  4. `st_ai_output_rtdetr_n6/`            — ST Edge AI 4.0 generated C code + NPU weight blob
                                            (`rtdetr_n6_atonbuf.xSPI2.raw`) when `--compile-stedgeai`
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import List

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from PIL import Image

from model import build_rtdetr_n6_depth
from robot_geometry import RobotArmProjector

OUTPUT_NAMES = ["cls_logits", "boxes", "obj_depth", "depth_map", "mask_coeffs", "mask_protos"]


class ImageFolderCalibReader(CalibrationDataReader):
    def __init__(self, img_paths: List[Path], img_size: int):
        self.img_paths = img_paths
        self.img_size = img_size
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.img_paths):
            return None
        p = self.img_paths[self.idx]
        self.idx += 1
        img = Image.open(p).convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = (np.array(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        return {"images": arr}


class SyntheticCalibReader(CalibrationDataReader):
    def __init__(self, n: int, img_size: int):
        self.n = n
        self.img_size = img_size
        self.idx = 0
        self.rng = np.random.default_rng(42)

    def get_next(self):
        if self.idx >= self.n:
            return None
        self.idx += 1
        arr = self.rng.uniform(0.0, 1.0, size=(1, 3, self.img_size, self.img_size)).astype(np.float32)
        return {"images": arr}


def check_ort_parity(fp32_path: Path, int8_path: Path, img_size: int) -> None:
    rng = np.random.default_rng(123)
    inp = rng.uniform(0.0, 1.0, size=(1, 3, img_size, img_size)).astype(np.float32)
    sess_f = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_q = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    out_f = sess_f.run(None, {"images": inp})
    out_q = sess_q.run(None, {"images": inp})
    print("\n=== PC ONNXRuntime FP32 vs INT8 QDQ Parity (6 outputs: box + shape + depth) ===")
    for name, a, b in zip(OUTPUT_NAMES, out_f, out_q):
        mae = float(np.mean(np.abs(a - b)))
        maxe = float(np.max(np.abs(a - b)))
        af, bf = a.reshape(-1), b.reshape(-1)
        cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
        print(f"  {name:12s} shape={str(list(a.shape)):20s} | MAE={mae:.5f} | MaxErr={maxe:.5f} | CosSim={cos:.5f}")


def compile_with_stedgeai(
    int8_onnx: Path,
    stedgeai_bin: str,
    profile_spec: str,
    out_dir: Path,
    net_name: str = "rtdetr_n6",
) -> Path:
    if not os.path.isfile(stedgeai_bin):
        raise FileNotFoundError(f"stedgeai not found at {stedgeai_bin}")

    ws_dir = out_dir / f"workspace_{net_name}"
    stai_out = out_dir / f"st_ai_output_{net_name}"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    if stai_out.exists():
        shutil.rmtree(stai_out)

    cmd = [
        stedgeai_bin,
        "generate",
        "--model", str(int8_onnx),
        "--target", "stm32n6",
        "--st-neural-art", profile_spec,
        "--enable-epoch-controller",
        "--name", net_name,
        "--workspace", str(ws_dir),
        "--output", str(stai_out),
    ]
    print(f"\n=== Compiling Exact Same INT8 QDQ ONNX for STM32N6 Neural-ART NPU ===\n  {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:])
        print(res.stderr[-1500:])
        raise RuntimeError(f"stedgeai generate failed with code {res.returncode}")

    for line in res.stdout.splitlines():
        if any(
            k in line.lower()
            for k in ["params #", "macc", "ram (total)", "npuram", "hyperram", "total:", "epochs", "pure software", "pure hardware", "hybrid epochs"]
        ):
            print(" ", line)

    raw_blob = stai_out / f"{net_name}_atonbuf.xSPI2.raw"
    if raw_blob.exists():
        print(f"\n[OK] Generated STM32N6 NPU weight blob: {raw_blob} ({raw_blob.stat().st_size:,d} bytes)")
    print(f"[OK] Generated STM32N6 NPU C sources in: {stai_out}")
    return stai_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Export & Quantize RT-DETR-N6-Depth for PC & STM32N6 NPU")
    ap.add_argument("--config", type=str, default="training/configs/rtdetr_n6_coco_depth.yaml")
    ap.add_argument("--checkpoint", type=str, default=None, help="Path to best.pt (optional for architecture test)")
    ap.add_argument("--out-dir", type=str, default="build/rtdetr_n6_export")
    ap.add_argument("--calib-dir", type=str, default=None, help="Directory of calibration RGB images (COCO val or PC camera captures)")
    ap.add_argument("--calib-samples", type=int, default=64)
    ap.add_argument("--synthetic-calib", action="store_true", help="Use synthetic calibration data (fast verification)")
    ap.add_argument("--compile-stedgeai", action="store_true", help="Run stedgeai 4.0 to generate STM32N6 C + NPU blob")
    ap.add_argument("--sync-firmware", action="store_true", help="Copy robot_calib.h into stm32n6_app/App/ and NPU C files to st_ai_output_rtdetr_n6/")
    ap.add_argument("--variant", type=str, default=None, choices=["nano", "small", "base"])
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.checkpoint and os.path.isfile(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if "config" in ckpt:
            cfg["model"] = ckpt["config"]["model"]
        class_names = ckpt.get("class_names")
    else:
        ckpt = None
        class_names = None

    if args.variant:
        cfg["model"]["variant"] = args.variant

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_size = int(cfg["model"]["img_size"])

    model = build_rtdetr_n6_depth(cfg, export_mode=True).eval()
    if ckpt is not None:
        sd = ckpt.get("ema", ckpt.get("model", ckpt))
        model.load_state_dict(sd, strict=True)
        print(f"[INFO] Loaded weights from {args.checkpoint} (EMA={'ema' in ckpt})")
    else:
        print("[INFO] No checkpoint provided — exporting randomly initialized model for NPU verification.")

    # 1. Export FP32 ONNX
    fp32_path = out_dir / "rtdetr_n6_depth_fp32.onnx"
    dummy = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        opset_version=int(cfg.get("export", {}).get("opset", 13)),
        do_constant_folding=True,
        input_names=["images"],
        output_names=OUTPUT_NAMES,
        dynamo=False,
    )
    onnx.checker.check_model(str(fp32_path))
    print(f"[OK] Exported FP32 ONNX: {fp32_path} ({fp32_path.stat().st_size:,d} bytes)")

    # 2. Static INT8 QDQ Quantization (identical model for PC ORT & STM32N6 NPU!)
    int8_path = out_dir / "rtdetr_n6_depth_int8.onnx"
    if not args.synthetic_calib and args.calib_dir and os.path.isdir(args.calib_dir):
        imgs = sorted(
            [p for p in Path(args.calib_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )[: args.calib_samples]
        print(f"[INFO] Calibrating INT8 QDQ with {len(imgs)} images from {args.calib_dir}")
        reader = ImageFolderCalibReader(imgs, img_size)
    else:
        print(f"[INFO] Calibrating INT8 QDQ with {args.calib_samples} synthetic samples")
        reader = SyntheticCalibReader(args.calib_samples, img_size)

    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    print(f"[OK] Quantized INT8 QDQ ONNX: {int8_path} ({int8_path.stat().st_size:,d} bytes)")

    # 3. PC Parity check
    check_ort_parity(fp32_path, int8_path, img_size)

    # 4. Emit STM32N6 C calibration header
    projector = RobotArmProjector.from_config(cfg, class_names=class_names)
    calib_h = out_dir / "robot_calib.h"
    projector.export_c_header(str(calib_h))
    print(f"[OK] Emitted STM32N6 robot 3D calibration header: {calib_h}")

    # 5. Optional ST Edge AI 4.0 compilation for STM32N6 Neural-ART NPU
    repo_root = Path(__file__).resolve().parent.parent.parent
    stai_out = None
    if args.compile_stedgeai:
        ecfg = cfg.get("export", {})
        stedgeai_bin = ecfg.get("stedgeai_bin", "/home/pc/opt/ST/STEdgeAI_4.1/4.1/Utilities/linux/stedgeai")
        prof_default = f"allmems--O3@{repo_root / 'profiles' / 'neural_art_gen_npu.json'}"
        stai_out = compile_with_stedgeai(int8_path, stedgeai_bin, prof_default, out_dir, net_name="rtdetr_n6")

    if args.sync_firmware:
        shutil.copy2(calib_h, repo_root / "stm32n6_app" / "App" / "robot_calib.h")
        print(f"[SYNC] Copied robot_calib.h -> {repo_root / 'stm32n6_app' / 'App' / 'robot_calib.h'}")
        if stai_out and stai_out.exists():
            dst_stai = repo_root / "st_ai_output_rtdetr_n6"
            if dst_stai.exists():
                shutil.rmtree(dst_stai)
            shutil.copytree(stai_out, dst_stai)
            print(f"[SYNC] Copied NPU C output -> {dst_stai}")


if __name__ == "__main__":
    main()
