#!/usr/bin/env python3
"""
test_camera_pc.py — Live PC Webcam / Video Tester for RT-DETR-N6-Depth
                    (Tests PyTorch .pt, FP32 ONNX, and the EXACT SAME Quantized INT8 ONNX
                     that compiles to STM32N6 Neural-ART NPU!).

Features:
  1. Live PC USB webcam (`/dev/video0` via OpenCV or ffmpeg V4L2 fallback), video file,
     or single image/directory playback.
  2. Real-time visualization:
       - Left panel : RGB camera + 2D bounding boxes + translucent object shape masks
                      + red principal grasp axis (angle theta) + 3D robot base (X, Y, Z)
                      + gripper width (cm)
       - Right panel: Colorized live metric depth map
  3. Live FP32 vs INT8 quantized comparison (`--compare-fp32 ..._fp32.onnx`) printing
     real-time box/depth/mask drift between FP32 and the exact INT8 QDQ ONNX deployed to N6!
  4. Camera calibration capture mode: press `c` (or `--capture-calib DIR --max-frames N`)
     to record raw PC camera frames so `export_n6.py --calib-dir DIR` quantizes on your
     real robot workspace lighting & objects!

Interactive keys (OpenCV GUI window):
  q : quit
  m : toggle shape mask overlay
  s : save annotated snapshot + 3D JSON
  c : save raw frame to `--calib-out` for INT8 quantization

Usage:
  # Test quantized INT8 ONNX live on PC webcam 0:
  python3 training/rtdetr_n6/test_camera_pc.py \
      --config training/configs/rtdetr_n6_coco_depth.yaml \
      --model build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx \
      --source 0

  # Headless test (saves 10 annotated frames + JSON from /dev/video0 without GUI):
  python3 training/rtdetr_n6/test_camera_pc.py \
      --model build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx \
      --source 0 --headless --max-frames 10 --save-dir /tmp/pc_cam_test
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import yaml
from PIL import Image, ImageDraw

from dataset import get_class_names
from model import build_rtdetr_n6_depth
from robot_geometry import RobotArmProjector, RobotDetection3D

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class ModelRunner:
    """Uniform runner for .pt, FP32 .onnx, or Static INT8 QDQ .onnx."""

    def __init__(self, model_path: str, cfg: dict):
        self.model_path = model_path
        self.is_onnx = model_path.endswith(".onnx")
        self.class_names = None
        if self.is_onnx:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            self.sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self.model = None
        else:
            ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
            if "config" in ckpt:
                cfg["model"] = ckpt["config"]["model"]
            self.class_names = ckpt.get("class_names")
            self.model = build_rtdetr_n6_depth(cfg, export_mode=True).eval()
            self.model.load_state_dict(ckpt.get("ema", ckpt.get("model", ckpt)))
            self.sess = None

    def infer(self, img_nchw: np.ndarray):
        if self.is_onnx:
            outs = self.sess.run(None, {"images": img_nchw})
            if len(outs) == 6:
                return tuple(outs)
            return (*outs[:4], None, None)
        with torch.no_grad():
            outs = self.model(torch.from_numpy(img_nchw))
        return tuple(o.numpy() for o in outs)


def frame_stream(source: str, width: int = 640, height: int = 480) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames [H, W, 3] from webcam index, video file, image, or directory."""
    p = Path(source)
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        yield np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
        return
    if p.is_dir():
        for img_p in sorted(p.iterdir()):
            if img_p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                yield np.array(Image.open(img_p).convert("RGB"), dtype=np.uint8)
        return

    if HAS_CV2:
        src = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera/video source: {source}")
        if isinstance(src, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                yield frame_bgr[:, :, ::-1].copy()
        finally:
            cap.release()
        return

    # Pure-Linux fallback via ffmpeg V4L2 when opencv-python is not installed
    if source.isdigit() and shutil.which("ffmpeg"):
        dev = f"/dev/video{source}"
        cmd = [
            "ffmpeg", "-loglevel", "error",
            "-f", "v4l2", "-video_size", f"{width}x{height}", "-i", dev,
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        frame_bytes = width * height * 3
        try:
            while True:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                yield np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
        finally:
            proc.terminate()
            proc.wait()
        return

    raise RuntimeError(
        "No camera backend available. Install OpenCV (`pip install opencv-python`) "
        "or pass an image/directory path to --source."
    )


def colorize_depth(depth_norm_2d: np.ndarray, out_size: int) -> np.ndarray:
    """False-color depth map (near=red/yellow, far=blue) -> [out_size, out_size, 3] uint8."""
    d_u8 = (np.clip(depth_norm_2d, 0.0, 1.0) * 255.0).astype(np.uint8)
    r = np.clip(255 - d_u8 * 1.4, 0, 255).astype(np.uint8)
    g = np.clip(255 - np.abs(d_u8.astype(np.int16) - 128) * 2, 0, 255).astype(np.uint8)
    b = d_u8
    rgb = np.stack([r, g, b], axis=-1)
    return np.array(Image.fromarray(rgb).resize((out_size, out_size), Image.NEAREST), dtype=np.uint8)


def render_overlay(
    rgb_net: np.ndarray,
    depth_map: np.ndarray,
    dets: List[RobotDetection3D],
    fps: float,
    model_tag: str,
    show_masks: bool = True,
    display_size: int = 384,
) -> np.ndarray:
    """Render side-by-side [RGB + Boxes + Shape Masks + 3D XYZ | Colorized Depth] uint8 canvas."""
    rgb_up = np.array(Image.fromarray(rgb_net).resize((display_size, display_size), Image.BILINEAR), dtype=np.uint8)
    palette = [(0, 220, 120), (255, 160, 0), (0, 180, 255), (220, 80, 255), (255, 80, 80)]

    if show_masks:
        for idx, d in enumerate(dets):
            if d.mask_64 is not None and d.mask_64.any():
                m_up = np.array(
                    Image.fromarray(d.mask_64.astype(np.uint8) * 255).resize((display_size, display_size), Image.NEAREST)
                ) > 127
                col = np.array(palette[idx % len(palette)], dtype=np.float32)
                rgb_up[m_up] = (rgb_up[m_up].astype(np.float32) * 0.55 + col * 0.45).astype(np.uint8)

    pil_left = Image.fromarray(rgb_up)
    draw = ImageDraw.Draw(pil_left)
    for idx, d in enumerate(dets):
        col = palette[idx % len(palette)]
        cx, cy, w, h = d.bbox_norm
        x1, y1 = int((cx - 0.5 * w) * display_size), int((cy - 0.5 * h) * display_size)
        x2, y2 = int((cx + 0.5 * w) * display_size), int((cy + 0.5 * h) * display_size)
        draw.rectangle([x1, y1, x2, y2], outline=col, width=2)

        # Principal grasp orientation line through exact shape centroid
        scx, scy = d.centroid_norm
        ang = math.radians(d.grasp_angle_deg)
        dx, dy = math.cos(ang) * 24.0, math.sin(ang) * 24.0
        draw.line([scx * display_size - dx, scy * display_size - dy, scx * display_size + dx, scy * display_size + dy], fill=(255, 40, 40), width=2)
        draw.ellipse([scx * display_size - 3, scy * display_size - 3, scx * display_size + 3, scy * display_size + 3], fill=(255, 255, 0))

        xb, yb, zb = d.xyz_base_m
        draw.text((max(2, x1 + 2), max(2, y1 + 2)), f"{d.class_name} {d.score:.2f} Z={d.depth_m:.2f}m", fill=(255, 255, 0))
        draw.text((max(2, x1 + 2), max(14, y1 + 14)), f"B({xb:+.2f},{yb:+.2f},{zb:+.2f}) {d.grasp_angle_deg:+.0f}d W={d.grip_width_m*100:.1f}cm", fill=(0, 255, 255))

    draw.rectangle([0, 0, display_size, 18], fill=(0, 0, 0))
    draw.text((4, 3), f"{model_tag} | {fps:.1f} FPS | dets={len(dets)}", fill=(255, 255, 255))

    d2d = depth_map[0, 0] if depth_map.ndim == 4 else depth_map[0]
    right = colorize_depth(d2d, display_size)
    return np.concatenate([np.array(pil_left, dtype=np.uint8), right], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live PC Camera Tester for RT-DETR-N6-Depth (FP32 / INT8 ONNX / PyTorch)")
    ap.add_argument("--config", type=str, default="training/configs/rtdetr_n6_coco_depth.yaml")
    ap.add_argument("--model", type=str, required=True, help="Path to .onnx (INT8 or FP32) or .pt checkpoint")
    ap.add_argument("--compare-fp32", type=str, default=None, help="Optional FP32 ONNX path for live INT8 vs FP32 drift telemetry")
    ap.add_argument("--source", type=str, default="0", help="Webcam index (0), video path, image, or folder")
    ap.add_argument("--score-thresh", type=float, default=0.35)
    ap.add_argument("--headless", action="store_true", help="Do not open GUI window (save frames if --save-dir set)")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    ap.add_argument("--save-dir", type=str, default=None, help="Save annotated frames + 3D JSON here")
    ap.add_argument("--calib-out", type=str, default=None, help="Directory to save raw camera frames for INT8 calibration")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    runner = ModelRunner(args.model, cfg)
    ref_runner = ModelRunner(args.compare_fp32, cfg) if args.compare_fp32 else None
    img_size = int(cfg["model"]["img_size"])
    class_names = runner.class_names or get_class_names(cfg.get("data", {}).get("robot_subset", False))
    projector = RobotArmProjector.from_config(cfg, class_names=class_names)

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    calib_dir = Path(args.calib_out) if args.calib_out else None
    if calib_dir:
        calib_dir.mkdir(parents=True, exist_ok=True)

    model_tag = Path(args.model).name
    show_masks = True
    use_gui = HAS_CV2 and (not args.headless)
    frame_idx = 0
    calib_idx = 0

    print(f"[INFO] Running {model_tag} on source='{args.source}' (GUI={use_gui}, img_size={img_size})")
    if use_gui:
        print("[KEYS] q=quit | m=toggle shape mask | s=save snapshot | c=save calibration frame")

    for frame_rgb in frame_stream(args.source):
        t0 = time.perf_counter()
        pil_net = Image.fromarray(frame_rgb).resize((img_size, img_size), Image.BILINEAR)
        rgb_net = np.array(pil_net, dtype=np.uint8)
        inp = (rgb_net.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        cls_l, boxes, obj_d, dmap, m_coeff, m_proto = runner.infer(inp)
        dets = projector.decode(
            cls_l, boxes, obj_d, dmap,
            mask_coeffs=m_coeff, mask_protos=m_proto,
            score_thresh=args.score_thresh,
            keep_masks=True,
        )
        dt = time.perf_counter() - t0
        fps = 1.0 / max(1e-6, dt)

        drift_str = ""
        if ref_runner is not None:
            r_outs = ref_runner.infer(inp)
            b_mae = float(np.mean(np.abs(boxes - r_outs[1])))
            d_mae = float(np.mean(np.abs(dmap - r_outs[3]))) * projector.max_depth_m
            drift_str = f" | INT8-vs-FP32 box_MAE={b_mae:.4f} depth_MAE={d_mae*100:.2f}cm"

        top_str = ""
        if dets:
            d0 = dets[0]
            xb, yb, zb = d0.xyz_base_m
            top_str = (
                f" | TOP: {d0.class_name}({d0.score:.2f}) Z={d0.depth_m:.2f}m "
                f"BASE=({xb:+.2f},{yb:+.2f},{zb:+.2f})m ANG={d0.grasp_angle_deg:+.0f}deg GRIP={d0.grip_width_m*100:.1f}cm"
            )
        print(f"[F{frame_idx:04d}] {fps:5.1f} FPS | dets={len(dets):2d}{top_str}{drift_str}", flush=True)

        canvas = render_overlay(rgb_net, dmap, dets, fps, model_tag, show_masks=show_masks)

        if save_dir is not None:
            Image.fromarray(canvas).save(save_dir / f"frame_{frame_idx:04d}.png")
            recs = [{k: v for k, v in asdict(d).items() if k != "mask_64"} for d in dets]
            with open(save_dir / f"frame_{frame_idx:04d}.json", "w") as jf:
                json.dump(recs, jf, indent=2)

        if calib_dir is not None and not use_gui:
            Image.fromarray(frame_rgb).save(calib_dir / f"calib_{calib_idx:04d}.png")
            calib_idx += 1

        if use_gui:
            cv2.imshow("RT-DETR-N6-Depth (PC Camera Test)", canvas[:, :, ::-1])
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m"):
                show_masks = not show_masks
            elif key == ord("s"):
                snap_dir = save_dir or Path("snapshots_pc")
                snap_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(canvas).save(snap_dir / f"snap_{frame_idx:04d}.png")
                print(f"[SNAP] Saved {snap_dir / f'snap_{frame_idx:04d}.png'}")
            elif key == ord("c"):
                cdir = calib_dir or Path("calib_pc_camera")
                cdir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame_rgb).save(cdir / f"calib_{calib_idx:04d}.png")
                print(f"[CALIB] Saved {cdir / f'calib_{calib_idx:04d}.png'}")
                calib_idx += 1

        frame_idx += 1
        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break

    if use_gui:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
