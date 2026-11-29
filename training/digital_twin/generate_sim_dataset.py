#!/usr/bin/env python3
"""
generate_sim_dataset.py — Generate COCO-Compatible Eye-in-Hand Robot Arm RGB-D Dataset.

Sweeps the simulated 7-DOF robot arm (with wrist-mounted eye-in-hand camera) across
domain-randomized tabletop scenes and saves:
  - <out>/train2017/sim_XXXXXX.png
  - <out>/val2017/sim_XXXXXX.png
  - <out>/depth_metric_exact/train2017/sim_XXXXXX.png  (16-bit mm TRUE metric depth!)
  - <out>/depth_metric_exact/val2017/sim_XXXXXX.png
  - <out>/annotations/instances_train2017_with_depth.json (exact boxes, polygon masks, depth_m, T_base_cam!)
  - <out>/annotations/instances_val2017_with_depth.json

Because this matches the EXACT format of our COCO 2017 + Depth dataset, Stage-2 fine-tuning
runs directly with `training/rtdetr_n6/train.py --resume <coco_best.pt>`!

Usage:
  python3 training/digital_twin/generate_sim_dataset.py \
      --out /workspace/datasets/robot_digital_twin \
      --num-train 3000 --num-val 300 --backend auto
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from robot_arm_env import EyeInHandRobotArmEnv, ROBOT_ARM_SUBSET_NAMES


def mask_to_polygon_bbox(mask: np.ndarray) -> Tuple[List[float], List[List[float]]]:
    """Convert a binary [H, W] object mask to COCO bbox [x,y,w,h] + boundary contour polygon."""
    ys, xs = np.nonzero(mask)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bbox = [float(x1), float(y1), float(x2 - x1 + 1), float(y2 - y1 + 1)]

    # Extract ordered perimeter contour via polar angle sorting around centroid (compact & fast)
    # Use boundary pixels only so polygon closely traces the exact object shape!
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    edge = mask & (~eroded)
    eys, exs = np.nonzero(edge)
    if exs.size < 6:
        poly = [float(x1), float(y1), float(x2), float(y1), float(x2), float(y2), float(x1), float(y2)]
        return bbox, [poly]

    cx, cy = float(exs.mean()), float(eys.mean())
    angles = np.arctan2(eys - cy, exs - cx)
    order = np.argsort(angles)
    # Subsample to <= 32 vertices so JSON stays compact & fast to load
    step = max(1, order.size // 32)
    sel = order[::step]
    poly: List[float] = []
    for idx in sel:
        poly.append(float(exs[idx]))
        poly.append(float(eys[idx]))
    if len(poly) < 6:
        poly = [float(x1), float(y1), float(x2), float(y1), float(x2), float(y2), float(x1), float(y2)]
    return bbox, [poly]


def generate_split(
    env: EyeInHandRobotArmEnv,
    out_root: Path,
    split: str,
    num_frames: int,
    views_per_scene: int = 5,
    seed_offset: int = 0,
) -> None:
    img_dir = out_root / split
    dep_dir = out_root / "depth_metric_exact" / split
    ann_dir = out_root / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    dep_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    categories = [{"id": i + 1, "name": name, "supercategory": "robot_object"} for i, name in enumerate(ROBOT_ARM_SUBSET_NAMES)]
    images_meta: List[dict] = []
    annotations_meta: List[dict] = []
    ann_id = 1
    rng = np.random.default_rng(1000 + seed_offset)

    pbar = tqdm(range(num_frames), desc=f"Simulating Eye-in-Hand [{split}]")
    for idx in pbar:
        if idx % views_per_scene == 0:
            env.reset_scene()

        # Sample realistic eye-in-hand wrist camera approach pose:
        # High overview (0.65-0.85m), mid approach (0.38-0.65m), or close pre-grasp (0.22-0.38m)
        mode = idx % 3
        if mode == 0:
            ee_z = float(rng.uniform(0.58, 0.82))
            ee_x = float(rng.uniform(0.32, 0.52))
            ee_y = float(rng.uniform(-0.14, 0.14))
        elif mode == 1:
            ee_z = float(rng.uniform(0.36, 0.58))
            ee_x = float(rng.uniform(0.34, 0.58))
            ee_y = float(rng.uniform(-0.18, 0.18))
        else:
            # Close-up approach looking near one of the spawned objects
            objs = list(env.objects.values())
            tgt = objs[int(rng.integers(0, len(objs)))]
            ee_x = float(np.clip(tgt.pos_base[0] + rng.uniform(-0.08, 0.08), 0.28, 0.65))
            ee_y = float(np.clip(tgt.pos_base[1] + rng.uniform(-0.08, 0.08), -0.24, 0.24))
            ee_z = float(rng.uniform(0.24, 0.42))

        yaw = float(rng.uniform(-0.8, 0.8))
        pitch = float(rng.uniform(-0.22, 0.22))
        env.move_ee_to((ee_x, ee_y, ee_z), yaw_rad=yaw, pitch_rad=pitch)

        target_hint = np.array([
            float(np.clip(ee_x + rng.uniform(-0.04, 0.10), 0.32, 0.68)),
            float(np.clip(ee_y + rng.uniform(-0.06, 0.06), -0.22, 0.22)),
            0.03,
        ])
        frame = env.capture_wrist_camera(target_hint=target_hint, domain_rand=True)

        # Extract exact visible objects from pixel-perfect segmentation map
        frame_anns: List[dict] = []
        for oid, obj in env.objects.items():
            mask = frame.seg_ids == oid
            area = int(mask.sum())
            if area < 25:
                continue
            bbox, poly = mask_to_polygon_bbox(mask)
            vals = frame.depth_m[mask]
            valid = vals[(vals >= env.near_m) & (vals <= env.far_m)]
            if valid.size < 4:
                continue
            z_med = float(np.median(valid))
            frame_anns.append(
                {
                    "id": ann_id,
                    "image_id": idx + 1,
                    "category_id": obj.class_id + 1,
                    "bbox": bbox,
                    "area": float(area),
                    "segmentation": poly,
                    "iscrowd": 0,
                    "depth_m": round(z_med, 4),
                    "xyz_base_m": [round(float(v), 4) for v in obj.pos_base],
                    "yaw_deg": round(math.degrees(obj.yaw_rad), 2),
                }
            )
            ann_id += 1

        if not frame_anns:
            continue

        fname = f"sim_{idx:06d}.png"
        Image.fromarray(frame.rgb).save(img_dir / fname)
        depth_mm = np.clip(frame.depth_m * 1000.0, 0.0, 65535.0).round().astype(np.uint16)
        Image.fromarray(depth_mm, mode="I;16").save(dep_dir / fname)

        images_meta.append(
            {
                "id": idx + 1,
                "file_name": fname,
                "width": env.img_w,
                "height": env.img_h,
                "T_base_cam": [[round(float(x), 6) for x in row] for row in frame.T_base_cam],
                "ee_pos_base": list(frame.ee_pos_base),
                "joint_angles_rad": [round(float(q), 5) for q in frame.joint_angles],
            }
        )
        annotations_meta.extend(frame_anns)

    out_json = ann_dir / f"instances_{split}_with_depth.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "info": {
                    "description": "STM32N6 Eye-in-Hand Robot Arm Digital Twin RGB-D Dataset",
                    "backend": "pybullet" if env.use_pybullet else "analytic",
                },
                "images": images_meta,
                "annotations": annotations_meta,
                "categories": categories,
            },
            f,
        )
    print(f"[OK] {split}: {len(images_meta)} eye-in-hand frames, {len(annotations_meta)} objects -> {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Eye-in-Hand Robot Arm Digital Twin RGB-D dataset")
    ap.add_argument("--out", type=str, default="/workspace/datasets/robot_digital_twin")
    ap.add_argument("--num-train", type=int, default=3000)
    ap.add_argument("--num-val", type=int, default=300)
    ap.add_argument("--img-w", type=int, default=320)
    ap.add_argument("--img-h", type=int, default=240)
    ap.add_argument("--backend", choices=["auto", "pybullet", "analytic"], default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    env = EyeInHandRobotArmEnv(img_w=args.img_w, img_h=args.img_h, backend=args.backend, gui=False, seed=args.seed)
    print(f"[INFO] Eye-in-Hand Robot Arm Simulator backend: {'pybullet (Franka Panda 7-DOF)' if env.use_pybullet else 'analytic (3D Pinhole)'}")
    try:
        out_root = Path(args.out)
        generate_split(env, out_root, "train2017", args.num_train, seed_offset=0)
        generate_split(env, out_root, "val2017", args.num_val, seed_offset=10000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
