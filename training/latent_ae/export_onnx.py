"""
export_onnx.py — Android / ONNX Runtime Mobile Exporter for Latent AE Transformer.

Exports a stateless streaming step graph with explicit tensor I/O (zero dicts,
zero Python control flow, zero None inputs) so Android CameraX + ONNX Runtime
Mobile can feed `mem_t` back as `mem_prev` on each frame:

  Inputs:
    - frames:   [1, T, 3, H, W] float32 in [0, 1]
    - delta_t:  [1, T] float32 real inter-frame Δt (seconds)
    - mem_prev: [1, D, H5, W5] float32 (zeros on the first frame)

  Outputs:
    - mem_t:           [1, D, H5, W5] float32 (pass back as mem_prev next frame)
    - det_logits:      [1, Q, C+1] float32 (last class = background)
    - det_boxes:       [1, Q, 4] float32 normalized (cx, cy, w, h)
    - det_depth:       [1, Q, 2] float32 (depth_norm, log_sigma)
    - det_occ:         [1, Q, 1] float32 occlusion ratio in (0, 1)
    - depth_map:       [1, 1, H/4, W/4] float32 dense depth_norm in (0, 1)
    - depth_log_sigma: [1, 1, H/4, W/4] float32 dense log uncertainty

Also writes a JSON metadata sidecar (`*_meta.json`) for Android code generation,
optionally produces a dynamically quantized INT8 ONNX (`*_int8.onnx`), and
verifies numerical parity against PyTorch via ONNX Runtime.

Usage:
    python3 -m training.latent_ae.export_onnx \
        --checkpoint /workspace/runs/latent_ae/best.pt \
        --out-dir /workspace/runs/latent_ae/onnx \
        --clip-len 4 --quantize-int8 --verify
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from .model import LatentAutoEncoderTransformer


INPUT_NAMES = ["frames", "delta_t", "mem_prev"]
OUTPUT_NAMES = [
    "mem_t",
    "det_logits",
    "det_boxes",
    "det_depth",
    "det_occ",
    "depth_map",
    "depth_log_sigma",
]


class LatentAEOnnxWrapper(nn.Module):
    """Flat-tensor ONNX wrapper for streaming Android inference."""

    def __init__(self, model: LatentAutoEncoderTransformer):
        super().__init__()
        self.model = model

    def forward(
        self,
        frames: torch.Tensor,
        delta_t: torch.Tensor,
        mem_prev: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        out = self.model(
            frames=frames,
            delta_t=delta_t,
            valid_mask=None,
            mem_prev=mem_prev,
            mask_ratio=0.0,
            drop_memory_prob=0.0,
            mem_noise_std=0.0,
        )
        return (
            out["mem_t"],
            out["det_logits"],
            out["det_boxes"],
            out["det_depth"],
            out["det_occ"],
            out["depth_map"],
            out["depth_log_sigma"],
        )


def export_model(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    clip_len: int = 4,
    opset: int = 17,
    name: str = "latent_ae",
    quantize_int8: bool = False,
    verify: bool = True,
    class_names: list[str] | None = None,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fp32_path = out_path / f"{name}.onnx"
    meta_path = out_path / f"{name}_meta.json"

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_kwargs = ckpt.get("model_kwargs")
    if model_kwargs is None:
        raise KeyError("Checkpoint missing 'model_kwargs'; save using updated train.py")

    model = LatentAutoEncoderTransformer(**model_kwargs)
    model.load_state_dict(ckpt["model"])
    model.eval()
    wrapper = LatentAEOnnxWrapper(model).eval()

    img_size = int(model.img_size)
    d_model = int(model.d_model)
    s5_hw = int(model.s5_hw)
    depth_hw = img_size // 4

    frames = torch.rand(1, clip_len, 3, img_size, img_size, dtype=torch.float32)
    delta_t = torch.full((1, clip_len), 1.0 / 30.0, dtype=torch.float32)
    mem_prev = torch.zeros(1, d_model, s5_hw, s5_hw, dtype=torch.float32)

    # Prefer legacy TorchScript exporter (dynamo=False) for maximum onnxruntime-android compatibility
    export_kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
    )
    try:
        torch.onnx.export(wrapper, (frames, delta_t, mem_prev), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (frames, delta_t, mem_prev), str(fp32_path), **export_kwargs)

    print(f"[ONNX] Exported FP32 model -> {fp32_path} ({fp32_path.stat().st_size / 1e6:.2f} MB)")

    import onnx
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)
    print(f"[ONNX] Graph check passed (opset={opset})")

    int8_path = None
    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
            int8_path = out_path / f"{name}_int8.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QInt8,
            )
            print(f"[ONNX] Exported INT8 dynamic model -> {int8_path} ({int8_path.stat().st_size / 1e6:.2f} MB)")
        except Exception as exc:
            print(f"[ONNX][WARN] INT8 quantization skipped: {exc}")
            int8_path = None

    max_abs_diff = {}
    if verify:
        import onnxruntime as ort
        with torch.no_grad():
            pt_outs = wrapper(frames, delta_t, mem_prev)
        sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        ort_outs = sess.run(
            OUTPUT_NAMES,
            {
                "frames": frames.numpy(),
                "delta_t": delta_t.numpy(),
                "mem_prev": mem_prev.numpy(),
            },
        )
        for out_name, pt_t, ort_a in zip(OUTPUT_NAMES, pt_outs, ort_outs):
            diff = float(np.max(np.abs(pt_t.numpy() - ort_a)))
            max_abs_diff[out_name] = diff
        print(f"[ONNX] ORT vs PyTorch max abs diff: {max_abs_diff}")

    if class_names is None:
        class_names = ["sphere", "box", "cylinder"][: model.num_det_classes]
        while len(class_names) < model.num_det_classes:
            class_names.append(f"class_{len(class_names)}")

    meta = {
        "model_name": name,
        "onnx_fp32": fp32_path.name,
        "onnx_int8": int8_path.name if int8_path else None,
        "opset": opset,
        "img_size": img_size,
        "clip_len": clip_len,
        "d_model": d_model,
        "s5_hw": s5_hw,
        "depth_hw": depth_hw,
        "num_det_queries": int(model.num_det_queries),
        "num_det_classes": int(model.num_det_classes),
        "class_names": class_names,
        "max_depth_m": float(model.max_depth_m),
        "inputs": {
            "frames": [1, clip_len, 3, img_size, img_size],
            "delta_t": [1, clip_len],
            "mem_prev": [1, d_model, s5_hw, s5_hw],
        },
        "outputs": {
            "mem_t": [1, d_model, s5_hw, s5_hw],
            "det_logits": [1, int(model.num_det_queries), int(model.num_det_classes) + 1],
            "det_boxes": [1, int(model.num_det_queries), 4],
            "det_depth": [1, int(model.num_det_queries), 2],
            "det_occ": [1, int(model.num_det_queries), 1],
            "depth_map": [1, 1, depth_hw, depth_hw],
            "depth_log_sigma": [1, 1, depth_hw, depth_hw],
        },
        "verify_max_abs_diff": max_abs_diff,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ONNX] Saved Android metadata sidecar -> {meta_path}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Export Latent AE Transformer to ONNX for Android")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--clip-len", type=int, default=4)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--name", type=str, default="latent_ae")
    p.add_argument("--quantize-int8", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args()

    export_model(
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        clip_len=args.clip_len,
        opset=args.opset,
        name=args.name,
        quantize_int8=args.quantize_int8,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()
