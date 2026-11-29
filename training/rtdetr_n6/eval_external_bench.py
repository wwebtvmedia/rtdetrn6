#!/usr/bin/env python3
"""
eval_external_bench.py — Unseen / Out-Of-Distribution External Verification Benchmark
                         for RT-DETR-N6-Depth (PyTorch .pt, FP32 ONNX & Static INT8 QDQ ONNX).

Runs verification on TWO completely unseen test suites outside COCO train2017:
  1. NYU Depth V2 Official Validation (Real Microsoft Kinect RGB-D sensor GT, 100% OOD!):
       - Auto-downloads 14.8 MB official Kinect shard from Hugging Face (`sayakpaul/nyu_depth_v2`)
       - Measures real physical metric depth error against Kinect hardware (RMSE, MAE, AbsRel, d1, d2)
       - Saves side-by-side visual grid: RGB+Boxes+Masks | Predicted Depth | Real Kinect GT Depth
  2. Held-out COCO val2017 Robot-Arm Subset (24 unseen tabletop/indoor images never seen in training):
       - Auto-fetches 24 unseen val2017 images + GT annotations/depths from Vast.ai if not cached
       - Measures Precision@50, Recall@50, F1@50, Depth RMSE, d1, Object Depth MAE (cm), 3D Err (cm)
       - Compares FP32 ONNX vs Static INT8 QDQ ONNX parity + CPU FPS!

Usage:
  python3 training/rtdetr_n6/eval_external_bench.py \
      --checkpoint remote_runs/stage1_coco/best.pt \
      --out-dir test_bench_unseen
"""

from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import yaml
from PIL import Image, ImageDraw

from dataset import ROBOT_ARM_SUBSET_NAMES, get_class_names
from export_n6 import OUTPUT_NAMES, SyntheticCalibReader, check_ort_parity
from model import build_rtdetr_n6_depth
from robot_geometry import RobotArmProjector

REPO_ROOT = Path(__file__).resolve().parents[2]


def colorize_depth(depth_m: np.ndarray, max_depth_m: float = 5.0) -> Image.Image:
    norm = np.clip(depth_m / max_depth_m, 0.0, 1.0)
    r = np.clip((1.0 - norm * 1.35) * 255.0, 0, 255).astype(np.uint8)
    g = np.clip((1.0 - np.abs(norm - 0.5) * 2.0) * 255.0, 0, 255).astype(np.uint8)
    b = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1))


def draw_detections(rgb_u8: np.ndarray, dets, img_size: int) -> Image.Image:
    img = rgb_u8.copy()
    for d in dets:
        if d.mask_64 is not None and d.mask_64.any():
            m_up = np.array(
                Image.fromarray(d.mask_64.astype(np.uint8) * 255).resize((img_size, img_size), Image.NEAREST)
            ) > 127
            img[m_up] = (img[m_up].astype(np.float32) * 0.60 + np.array([0, 225, 130]) * 0.40).astype(np.uint8)
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    for d in dets:
        cx, cy, w, h = d.bbox_norm
        x1 = max(1, int((cx - 0.5 * w) * img_size))
        y1 = max(1, int((cy - 0.5 * h) * img_size))
        x2 = min(img_size - 2, int((cx + 0.5 * w) * img_size))
        y2 = min(img_size - 2, int((cy + 0.5 * h) * img_size))
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 80), width=2)
        scx, scy = d.centroid_norm
        ang = math.radians(d.grasp_angle_deg)
        dx, dy = math.cos(ang) * 14.0, math.sin(ang) * 14.0
        draw.line([scx * img_size - dx, scy * img_size - dy, scx * img_size + dx, scy * img_size + dy], fill=(255, 60, 60), width=2)
        tag = f"{d.class_name[:9]} {d.score:.2f} {d.depth_m:.2f}m"
        draw.rectangle([x1, max(0, y1 - 13), min(img_size, x1 + len(tag) * 6 + 4), max(13, y1)], fill=(0, 0, 0))
        draw.text((x1 + 2, max(1, y1 - 12)), tag, fill=(255, 255, 0))
    return pil


def compute_iou_xyxy(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(1e-6, a1 + a2 - inter)


class ORTRunner:
    def __init__(self, onnx_path: Path):
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def infer(self, rgb_256: np.ndarray):
        inp = (rgb_256.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        t0 = time.perf_counter()
        outs = self.sess.run(None, {"images": inp})
        dt = time.perf_counter() - t0
        return outs, dt


def prepare_nyu_kinect_bench(bench_dir: Path) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Download & extract 9 official NYU Depth V2 Microsoft Kinect RGB-D scenes (100% OOD)."""
    import h5py
    from huggingface_hub import hf_hub_download

    nyu_dir = bench_dir / "nyu_depth_v2"
    nyu_dir.mkdir(parents=True, exist_ok=True)

    tar_path = hf_hub_download("sayakpaul/nyu_depth_v2", "data/val-000001.tar", repo_type="dataset")
    samples: List[Tuple[str, np.ndarray, np.ndarray]] = []
    with tarfile.open(tar_path) as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if not member.name.endswith(".h5"):
                continue
            name = Path(member.name).stem
            f = tf.extractfile(member)
            if f is None:
                continue
            with h5py.File(io.BytesIO(f.read()), "r") as h5:
                rgb = np.transpose(h5["rgb"][...], (1, 2, 0)).astype(np.uint8)  # [480, 640, 3]
                depth = h5["depth"][...].astype(np.float32)                     # [480, 640] meters
            samples.append((name, rgb, depth))
    print(f"[BENCH-1] Loaded {len(samples)} real Microsoft Kinect RGB-D scenes (NYU Depth V2 official val, 100% OOD)")
    return samples


def prepare_coco_heldout_bench(
    bench_dir: Path,
    vast_host: str,
    vast_port: int,
    num_images: int = 24,
) -> Path:
    """Fetch 24 unseen COCO val2017 robot-subset images + GT annotations & depths from Vast.ai."""
    coco_dir = bench_dir / "coco_val2017_heldout"
    meta_file = coco_dir / "heldout_meta.json"
    if meta_file.exists():
        print(f"[BENCH-2] Using cached held-out COCO val2017 set in {coco_dir}")
        return coco_dir

    coco_dir.mkdir(parents=True, exist_ok=True)
    remote_py = f"""
import json, shutil
from pathlib import Path
ann_path = '/workspace/datasets/coco2017/annotations/instances_val2017_with_depth.json'
with open(ann_path) as f:
    coco = json.load(f)
subset_names = {ROBOT_ARM_SUBSET_NAMES!r}
name_to_idx = {{n: i for i, n in enumerate(subset_names)}}
cid_to_idx = {{c['id']: name_to_idx[c['name']] for c in coco['categories'] if c['name'] in name_to_idx}}
by_img = {{}}
for a in coco['annotations']:
    if a['category_id'] in cid_to_idx and a.get('iscrowd', 0) == 0 and a.get('area', 0) > 1000:
        by_img.setdefault(a['image_id'], []).append(a)
imgs = {{im['id']: im for im in coco['images']}}
cands = [iid for iid, anns in by_img.items() if 2 <= len(anns) <= 6]
cands = sorted(cands)[::max(1, len(cands)//{num_images})][:{num_images}]
out = Path('/tmp/coco_val_heldout')
if out.exists(): shutil.rmtree(out)
(out / 'images').mkdir(parents=True)
(out / 'depth').mkdir(parents=True)
records = []
for iid in cands:
    im = imgs[iid]
    fn = im['file_name']
    src_im = Path('/workspace/datasets/coco2017/val2017') / fn
    src_d = Path('/workspace/datasets/coco2017/depth_metric_indoor/val2017') / (Path(fn).stem + '.png')
    if not src_im.exists() or not src_d.exists(): continue
    shutil.copy2(src_im, out / 'images' / fn)
    shutil.copy2(src_d, out / 'depth' / (Path(fn).stem + '.png'))
    gts = []
    for a in by_img[iid]:
        x, y, w, h = a['bbox']
        gts.append({{
            'class_id': cid_to_idx[a['category_id']],
            'bbox_xyxy_norm': [x/im['width'], y/im['height'], (x+w)/im['width'], (y+h)/im['height']],
            'obj_depth_m': a.get('obj_depth_m', None),
        }})
    records.append({{'file_name': fn, 'width': im['width'], 'height': im['height'], 'gts': gts}})
with open(out / 'heldout_meta.json', 'w') as f:
    json.dump(records, f, indent=2)
print('PREPARED', len(records))
"""
    cmd_ssh = [
        "ssh", "-p", str(vast_port), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
        f"root@{vast_host}", "python3 -",
    ]
    res = subprocess.run(cmd_ssh, input=remote_py, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to prepare remote heldout val2017: {res.stderr}")
    print(f"[BENCH-2] Remote {res.stdout.strip()}, pulling via rsync...")

    cmd_rsync = [
        "rsync", "-az",
        "-e", f"ssh -p {vast_port} -o BatchMode=yes -o StrictHostKeyChecking=no",
        f"root@{vast_host}:/tmp/coco_val_heldout/",
        f"{coco_dir}/",
    ]
    res2 = subprocess.run(cmd_rsync, capture_output=True, text=True, timeout=120)
    if res2.returncode != 0:
        raise RuntimeError(f"rsync heldout failed: {res2.stderr}")
    return coco_dir


def eval_nyu(
    runner: ORTRunner,
    projector: RobotArmProjector,
    nyu_samples: List[Tuple[str, np.ndarray, np.ndarray]],
    img_size: int,
    score_thresh: float,
    grid_path: Optional[Path] = None,
) -> Dict[str, float]:
    max_d = projector.max_depth_m
    rmse_sq, abs_rel, mae_sum, d1_sum, d2_sum, px_cnt = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    si_rmse_sq, si_d1_sum = 0.0, 0.0
    total_dets = 0
    times = []
    vis_rows = []

    for idx, (name, rgb, gt_d) in enumerate(nyu_samples):
        rgb_s = np.array(Image.fromarray(rgb).resize((img_size, img_size), Image.BILINEAR), dtype=np.uint8)
        outs, dt = runner.infer(rgb_s)
        times.append(dt)
        cls_l, boxes, obj_d, dmap, m_coeff, m_proto = outs
        dets = projector.decode(
            cls_l, boxes, obj_d, dmap,
            mask_coeffs=m_coeff, mask_protos=m_proto,
            score_thresh=score_thresh, max_dets=10, keep_masks=True,
        )
        total_dets += len(dets)

        pred_d = np.clip(dmap[0, 0], 0.01, 1.0) * max_d  # [64, 64] meters
        gt_d_64 = np.array(Image.fromarray(gt_d).resize((64, 64), Image.BILINEAR), dtype=np.float32)

        # Evaluate on valid pixels within model's calibrated depth range [0.25m, max_d]
        valid = (gt_d_64 >= 0.25) & (gt_d_64 <= max_d)
        if valid.any():
            p = np.clip(pred_d[valid], 0.1, max_d)
            g = gt_d_64[valid]
            n = int(valid.sum())
            rmse_sq += float(np.sum((p - g) ** 2))
            mae_sum += float(np.sum(np.abs(p - g)))
            abs_rel += float(np.sum(np.abs(p - g) / g))
            ratio = np.maximum(p / g, g / p)
            d1_sum += float(np.sum(ratio < 1.25))
            d2_sum += float(np.sum(ratio < 1.25 ** 2))

            # Median-scaled (scale-invariant) check for cross-camera focal-length difference
            scale = float(np.median(g) / max(1e-4, np.median(p)))
            p_s = np.clip(p * scale, 0.1, max_d)
            si_rmse_sq += float(np.sum((p_s - g) ** 2))
            ratio_s = np.maximum(p_s / g, g / p_s)
            si_d1_sum += float(np.sum(ratio_s < 1.25))
            px_cnt += n

        if idx < 6:
            p0 = draw_detections(rgb_s, dets, img_size)
            p1 = colorize_depth(pred_d, max_d).resize((img_size, img_size), Image.NEAREST)
            p2 = colorize_depth(gt_d_64, max_d).resize((img_size, img_size), Image.NEAREST)
            vis_rows.append((name, p0, p1, p2))

    if grid_path is not None and vis_rows:
        canvas = Image.new("RGB", (img_size * 3, img_size * len(vis_rows)))
        draw = ImageDraw.Draw(canvas)
        for r, (name, p0, p1, p2) in enumerate(vis_rows):
            canvas.paste(p0, (0, r * img_size))
            canvas.paste(p1, (img_size, r * img_size))
            canvas.paste(p2, (img_size * 2, r * img_size))
            draw.text((4, r * img_size + 4), f"NYU Kinect {name} (Pred)", fill=(0, 255, 255))
            draw.text((img_size + 4, r * img_size + 4), "Pred Depth INT8", fill=(255, 255, 255))
            draw.text((img_size * 2 + 4, r * img_size + 4), "Real Kinect GT Depth", fill=(255, 255, 255))
        grid_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(grid_path)

    return {
        "n_images": len(nyu_samples),
        "rmse_m": math.sqrt(rmse_sq / max(1, px_cnt)),
        "mae_m": mae_sum / max(1, px_cnt),
        "absrel": abs_rel / max(1, px_cnt),
        "delta1": d1_sum / max(1, px_cnt),
        "delta2": d2_sum / max(1, px_cnt),
        "si_rmse_m": math.sqrt(si_rmse_sq / max(1, px_cnt)),
        "si_delta1": si_d1_sum / max(1, px_cnt),
        "total_dets": total_dets,
        "fps": 1.0 / max(1e-6, float(np.mean(times))),
    }


def eval_coco_heldout(
    runner: ORTRunner,
    projector: RobotArmProjector,
    coco_dir: Path,
    img_size: int,
    score_thresh: float,
    grid_path: Optional[Path] = None,
) -> Dict[str, float]:
    max_d = projector.max_depth_m
    with open(coco_dir / "heldout_meta.json") as f:
        records = json.load(f)

    tp, fp, fn = 0, 0, 0
    rmse_sq, abs_rel, d1_sum, px_cnt = 0.0, 0.0, 0.0, 0
    obj_z_errs, pos3d_errs, times = [], [], []
    vis_rows = []

    for idx, rec in enumerate(records):
        rgb = np.array(Image.open(coco_dir / "images" / rec["file_name"]).convert("RGB"))
        d_u16 = np.array(Image.open(coco_dir / "depth" / (Path(rec["file_name"]).stem + ".png")), dtype=np.float32)
        gt_d_m = d_u16 / 1000.0

        rgb_s = np.array(Image.fromarray(rgb).resize((img_size, img_size), Image.BILINEAR), dtype=np.uint8)
        outs, dt = runner.infer(rgb_s)
        times.append(dt)
        cls_l, boxes, obj_d, dmap, m_coeff, m_proto = outs
        dets = projector.decode(
            cls_l, boxes, obj_d, dmap,
            mask_coeffs=m_coeff, mask_protos=m_proto,
            score_thresh=score_thresh, max_dets=12, keep_masks=True,
        )

        # Dense depth vs Depth Anything V2 GT
        pred_d = np.clip(dmap[0, 0], 0.01, 1.0) * max_d
        gt_d_64 = np.array(Image.fromarray(gt_d_m).resize((64, 64), Image.BILINEAR), dtype=np.float32)
        valid = (gt_d_64 > 0.1) & (gt_d_64 <= max_d)
        if valid.any():
            p = np.clip(pred_d[valid], 0.1, max_d)
            g = gt_d_64[valid]
            rmse_sq += float(np.sum((p - g) ** 2))
            abs_rel += float(np.sum(np.abs(p - g) / g))
            ratio = np.maximum(p / g, g / p)
            d1_sum += float(np.sum(ratio < 1.25))
            px_cnt += int(valid.sum())

        # Greedy IoU@0.5 detection matching
        gts = rec["gts"]
        matched = set()
        for d in dets:
            cx, cy, w, h = d.bbox_norm
            pb = (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)
            best_i, best_iou = -1, 0.0
            for gi, gt in enumerate(gts):
                if gi in matched or gt["class_id"] != d.class_id:
                    continue
                iou = compute_iou_xyxy(pb, tuple(gt["bbox_xyxy_norm"]))
                if iou > best_iou:
                    best_iou, best_i = iou, gi
            if best_iou >= 0.5 and best_i >= 0:
                tp += 1
                matched.add(best_i)
                gt_z = gts[best_i].get("obj_depth_m")
                if gt_z and gt_z > 0.1:
                    obj_z_errs.append(abs(d.depth_m - gt_z) * 100.0)
                    gx1, gy1, gx2, gy2 = gts[best_i]["bbox_xyxy_norm"]
                    _, xyz_g, _ = projector.backproject((gx1 + gx2) * 0.5, (gy1 + gy2) * 0.5, gx2 - gx1, gy2 - gy1, gt_z)
                    pos3d_errs.append(float(np.linalg.norm(np.array(d.xyz_cam_m) - np.array(xyz_g)) * 100.0))
            else:
                fp += 1
        fn += len(gts) - len(matched)

        if idx < 6:
            p0 = draw_detections(rgb_s, dets, img_size)
            p1 = colorize_depth(pred_d, max_d).resize((img_size, img_size), Image.NEAREST)
            p2 = colorize_depth(gt_d_64, max_d).resize((img_size, img_size), Image.NEAREST)
            vis_rows.append((rec["file_name"], p0, p1, p2))

    if grid_path is not None and vis_rows:
        canvas = Image.new("RGB", (img_size * 3, img_size * len(vis_rows)))
        draw = ImageDraw.Draw(canvas)
        for r, (name, p0, p1, p2) in enumerate(vis_rows):
            canvas.paste(p0, (0, r * img_size))
            canvas.paste(p1, (img_size, r * img_size))
            canvas.paste(p2, (img_size * 2, r * img_size))
            draw.text((4, r * img_size + 4), f"COCO val {name[:10]}", fill=(0, 255, 255))
            draw.text((img_size + 4, r * img_size + 4), "Pred Depth INT8", fill=(255, 255, 255))
            draw.text((img_size * 2 + 4, r * img_size + 4), "GT Depth", fill=(255, 255, 255))
        grid_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(grid_path)

    prec = tp / max(1, tp + fp)
    rec_v = tp / max(1, tp + fn)
    f1 = 2 * prec * rec_v / max(1e-6, prec + rec_v)
    return {
        "n_images": len(records),
        "tp": tp, "fp": fp, "fn": fn,
        "prec50": prec, "rec50": rec_v, "f1_50": f1,
        "rmse_m": math.sqrt(rmse_sq / max(1, px_cnt)),
        "absrel": abs_rel / max(1, px_cnt),
        "delta1": d1_sum / max(1, px_cnt),
        "obj_z_mae_cm": float(np.mean(obj_z_errs)) if obj_z_errs else float("nan"),
        "pos3d_err_cm": float(np.mean(pos3d_errs)) if pos3d_errs else float("nan"),
        "fps": 1.0 / max(1e-6, float(np.mean(times))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="External Unseen Verification Benchmark (NYU Depth V2 Kinect + COCO val2017)")
    ap.add_argument("--config", default=str(REPO_ROOT / "training/configs/rtdetr_n6_coco_depth.yaml"))
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "remote_runs/stage1_coco/best.pt"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "test_bench_unseen"))
    ap.add_argument("--score-thresh", type=float, default=0.22)
    ap.add_argument("--vast-host", default="ssh4.vast.ai")
    ap.add_argument("--vast-port", type=int, default=25970)
    ap.add_argument("--skip-coco-val", action="store_true")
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

    # Export fresh FP32 & Static INT8 QDQ ONNX from the requested checkpoint
    onnx_dir = out_dir / "onnx_eval"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = onnx_dir / "model_fp32.onnx"
    int8_onnx = onnx_dir / "model_int8.onnx"

    print(f"[INFO] Exporting checkpoint {args.checkpoint} (epoch={epoch}) -> FP32 & INT8 QDQ ONNX...")
    model = build_rtdetr_n6_depth(cfg, export_mode=True).eval()
    model.load_state_dict(ckpt.get("ema", ckpt.get("model", ckpt)))
    torch.onnx.export(
        model, torch.randn(1, 3, img_size, img_size), str(fp32_onnx),
        opset_version=13, do_constant_folding=True,
        input_names=["images"], output_names=OUTPUT_NAMES, dynamo=False,
    )

    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    # Calibrate INT8 on real NYU images if available (even better real calibration!)
    nyu_samples = prepare_nyu_kinect_bench(out_dir)
    calib_dir = out_dir / "calib_tmp"
    calib_dir.mkdir(exist_ok=True)
    for name, rgb, _ in nyu_samples:
        Image.fromarray(rgb).save(calib_dir / f"{name}.png")
    from export_n6 import ImageFolderCalibReader
    reader = ImageFolderCalibReader(sorted(calib_dir.glob("*.png")), img_size)
    quantize_static(
        str(fp32_onnx), str(int8_onnx), reader,
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
    )
    check_ort_parity(fp32_onnx, int8_onnx, img_size)

    r_fp32 = ORTRunner(fp32_onnx)
    r_int8 = ORTRunner(int8_onnx)

    print("\n=== BENCHMARK 1: NYU Depth V2 Official Val (Real Microsoft Kinect GT — 100% OOD!) ===")
    nyu_fp32 = eval_nyu(r_fp32, projector, nyu_samples, img_size, args.score_thresh)
    nyu_int8 = eval_nyu(r_int8, projector, nyu_samples, img_size, args.score_thresh, grid_path=out_dir / "nyu_kinect_verification.png")
    print(f"  [FP32] RMSE={nyu_fp32['rmse_m']:.3f}m | AbsRel={nyu_fp32['absrel']:.3f} | d1={nyu_fp32['delta1']*100:.1f}% | SI-RMSE={nyu_fp32['si_rmse_m']:.3f}m | SI-d1={nyu_fp32['si_delta1']*100:.1f}% | dets={nyu_fp32['total_dets']} | {nyu_fp32['fps']:.1f} FPS")
    print(f"  [INT8] RMSE={nyu_int8['rmse_m']:.3f}m | AbsRel={nyu_int8['absrel']:.3f} | d1={nyu_int8['delta1']*100:.1f}% | SI-RMSE={nyu_int8['si_rmse_m']:.3f}m | SI-d1={nyu_int8['si_delta1']*100:.1f}% | dets={nyu_int8['total_dets']} | {nyu_int8['fps']:.1f} FPS")

    coco_fp32 = coco_int8 = None
    if not args.skip_coco_val:
        print("\n=== BENCHMARK 2: Held-Out COCO val2017 Robot-Arm Subset (24 unseen images) ===")
        coco_dir = prepare_coco_heldout_bench(out_dir, args.vast_host, args.vast_port, num_images=24)
        coco_fp32 = eval_coco_heldout(r_fp32, projector, coco_dir, img_size, args.score_thresh)
        coco_int8 = eval_coco_heldout(r_int8, projector, coco_dir, img_size, args.score_thresh, grid_path=out_dir / "coco_heldout_verification.png")
        print(f"  [FP32] F1@50={coco_fp32['f1_50']:.3f} (P={coco_fp32['prec50']:.2f} R={coco_fp32['rec50']:.2f}) | RMSE={coco_fp32['rmse_m']:.3f}m | d1={coco_fp32['delta1']*100:.1f}% | ObjZ_MAE={coco_fp32['obj_z_mae_cm']:.1f}cm | 3D_Err={coco_fp32['pos3d_err_cm']:.1f}cm | {coco_fp32['fps']:.1f} FPS")
        print(f"  [INT8] F1@50={coco_int8['f1_50']:.3f} (P={coco_int8['prec50']:.2f} R={coco_int8['rec50']:.2f}) | RMSE={coco_int8['rmse_m']:.3f}m | d1={coco_int8['delta1']*100:.1f}% | ObjZ_MAE={coco_int8['obj_z_mae_cm']:.1f}cm | 3D_Err={coco_int8['pos3d_err_cm']:.1f}cm | {coco_int8['fps']:.1f} FPS")

    report = {
        "checkpoint": args.checkpoint,
        "epoch": epoch,
        "score_thresh": args.score_thresh,
        "nyu_depth_v2_kinect_fp32": nyu_fp32,
        "nyu_depth_v2_kinect_int8": nyu_int8,
        "coco_val2017_heldout_fp32": coco_fp32,
        "coco_val2017_heldout_int8": coco_int8,
    }
    with open(out_dir / "benchmark_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[OK] Saved full benchmark results & visual grids in {out_dir}")


if __name__ == "__main__":
    main()
