#!/usr/bin/env python3
"""
infer_robot.py — Run RT-DETR-N6-Depth on an RGB image (PyTorch .pt or FP32/INT8 .onnx)
                 and output 3D robot arm grasp targets (XYZ, shape mask, grasp angle, grip width).

Usage:
  python3 training/rtdetr_n6/infer_robot.py \
      --config training/configs/rtdetr_n6_coco_depth.yaml \
      --model build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx \
      --image path/to/tabletop.jpg \
      --out-vis /tmp/robot_targets.png
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml
from PIL import Image, ImageDraw

from dataset import get_class_names
from model import build_rtdetr_n6_depth
from robot_geometry import RobotArmProjector


def run_inference(model_path: str, cfg: dict, img_arr: np.ndarray):
    if model_path.endswith(".onnx"):
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        outs = sess.run(None, {"images": img_arr})
        if len(outs) == 6:
            return (*outs, None)
        return (*outs[:4], None, None, None)

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if "config" in ckpt:
        cfg["model"] = ckpt["config"]["model"]
    model = build_rtdetr_n6_depth(cfg, export_mode=True).eval()
    model.load_state_dict(ckpt.get("ema", ckpt.get("model", ckpt)))
    with torch.no_grad():
        outs = model(torch.from_numpy(img_arr))
    return (*(o.numpy() for o in outs), ckpt.get("class_names"))


def main() -> None:
    ap = argparse.ArgumentParser(description="RT-DETR-N6-Depth 3D Robot Arm Target Inference")
    ap.add_argument("--config", type=str, default="training/configs/rtdetr_n6_coco_depth.yaml")
    ap.add_argument("--model", type=str, required=True, help="Path to .pt checkpoint or .onnx model")
    ap.add_argument("--image", type=str, required=True, help="Input RGB image path")
    ap.add_argument("--score-thresh", type=float, default=0.35)
    ap.add_argument("--out-vis", type=str, default=None, help="Optional output annotated PNG path")
    ap.add_argument("--out-json", type=str, default=None, help="Optional JSON file with 3D robot targets")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    img_size = int(cfg["model"]["img_size"])
    pil_orig = Image.open(args.image).convert("RGB")
    pil_net = pil_orig.resize((img_size, img_size), Image.BILINEAR)
    img_arr = (np.array(pil_net, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

    cls_logits, boxes, obj_depth, depth_map, mask_coeffs, mask_protos, ckpt_classes = run_inference(
        args.model, cfg, img_arr
    )
    class_names = ckpt_classes or get_class_names(cfg.get("data", {}).get("robot_subset", False))
    projector = RobotArmProjector.from_config(cfg, class_names=class_names)

    dets = projector.decode(
        cls_logits,
        boxes,
        obj_depth,
        depth_map,
        mask_coeffs=mask_coeffs,
        mask_protos=mask_protos,
        score_thresh=args.score_thresh,
        keep_masks=bool(args.out_vis),
    )
    print(f"\nDetected {len(dets)} 3D robot arm targets (score >= {args.score_thresh}):")
    for idx, d in enumerate(dets):
        xb, yb, zb = d.xyz_base_m
        xc, yc, zc = d.xyz_cam_m
        print(
            f"  [{idx}] {d.class_name:14s} score={d.score:.2f} | "
            f"Z={d.depth_m:.3f}m (+/-{d.depth_sigma_m:.3f}m) | "
            f"ANGLE={d.grasp_angle_deg:+5.1f}deg GRIP={d.grip_width_m*100:4.1f}cm | "
            f"BASE=({xb:+.3f}, {yb:+.3f}, {zb:+.3f})m | CAM=({xc:+.3f}, {yc:+.3f}, {zc:+.3f})m"
        )

    if args.out_json:
        serializable = []
        for d in dets:
            rec = asdict(d)
            rec.pop("mask_64", None)
            serializable.append(rec)
        with open(args.out_json, "w") as f:
            json.dump(serializable, f, indent=2)
        print(f"[OK] Saved 3D target JSON -> {args.out_json}")

    if args.out_vis:
        rgb = np.array(pil_net, dtype=np.uint8)
        for d in dets:
            if d.mask_64 is not None and d.mask_64.any():
                m_up = np.array(
                    Image.fromarray(d.mask_64.astype(np.uint8) * 255).resize((img_size, img_size), Image.NEAREST)
                ) > 127
                rgb[m_up] = (rgb[m_up].astype(np.float32) * 0.55 + np.array([0, 220, 120]) * 0.45).astype(np.uint8)
        vis_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(vis_img)
        for d in dets:
            cx, cy, w, h = d.bbox_norm
            x1, y1 = int((cx - 0.5 * w) * img_size), int((cy - 0.5 * h) * img_size)
            x2, y2 = int((cx + 0.5 * w) * img_size), int((cy + 0.5 * h) * img_size)
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
            scx, scy = d.centroid_norm
            ang = math.radians(d.grasp_angle_deg)
            dx, dy = math.cos(ang) * 18.0, math.sin(ang) * 18.0
            draw.line([scx * img_size - dx, scy * img_size - dy, scx * img_size + dx, scy * img_size + dy], fill=(255, 60, 60), width=2)
            xb, yb, zb = d.xyz_base_m
            draw.text((max(2, x1 + 2), max(2, y1 + 2)), f"{d.class_name} Z={d.depth_m:.2f}m", fill=(255, 255, 0))
            draw.text((max(2, x1 + 2), max(12, y1 + 12)), f"({xb:+.2f},{yb:+.2f},{zb:+.2f}) {d.grasp_angle_deg:+.0f}d", fill=(0, 255, 255))
        vis_img.save(args.out_vis)
        print(f"[OK] Saved visualization -> {args.out_vis}")


if __name__ == "__main__":
    main()
