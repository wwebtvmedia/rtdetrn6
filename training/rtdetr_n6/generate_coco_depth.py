#!/usr/bin/env python3
"""
generate_coco_depth.py — Generate Metric Depth Pseudo-Labels for COCO 2017 on Vast.ai.

Because COCO 2017 provides 2D bounding boxes and instance segmentation masks but
NO depth maps, this script runs a metric monocular depth teacher model
(Depth Anything V2 Metric Indoor, trained on Hypersim in true meters) over COCO
images and saves:
  1. 16-bit PNG depth maps in millimeters (`uint16 = depth_m * 1000`) under:
       <depth_root>/<split>/<image_stem>.png
  2. An enriched COCO annotation JSON (`instances_<split>_with_depth.json`) where
     every object annotation gets a `depth_m` field computed as the **median depth
     inside the exact COCO instance segmentation polygon mask** (preventing
     background wall/table bleed into object depth!).

Performance on Vast.ai:
  - RTX 4090 / A100 (batch=32, fp16, Small teacher): ~150-250 img/s (~8-12 min for all 118k COCO train2017)
  - RTX 3090 / 3060 (batch=16, fp16, Small teacher): ~60-120 img/s (~18-30 min, or use --robot-subset to process only tabletop-object images!)

Usage:
  python3 training/rtdetr_n6/generate_coco_depth.py \
      --coco-root /workspace/datasets/coco2017 \
      --depth-root /workspace/datasets/coco2017/depth_metric_indoor \
      --splits val2017 train2017 \
      --batch-size 32
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dataset import ROBOT_ARM_SUBSET_NAMES


TEACHER_MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
}


class RawImageListDataset(Dataset):
    def __init__(self, img_dir: Path, img_infos: List[dict], out_dir: Path, processor):
        self.img_dir = img_dir
        self.out_dir = out_dir
        self.processor = processor
        # Only process images whose depth PNG doesn't exist yet (resumable!)
        self.pending = [
            info for info in img_infos
            if not (out_dir / f"{Path(info['file_name']).stem}.png").exists()
        ]

    def __len__(self) -> int:
        return len(self.pending)

    def __getitem__(self, idx: int):
        info = self.pending[idx]
        img = Image.open(self.img_dir / info["file_name"]).convert("RGB")
        w, h = img.size
        # Fixed 518x518 (exact 37x14 DINOv2 patch multiple) so all COCO aspect ratios batch cleanly
        img_sq = img.resize((518, 518), Image.BILINEAR)
        inputs = self.processor(
            images=img_sq,
            size={"height": 518, "width": 518},
            keep_aspect_ratio=False,
            return_tensors="pt",
        )
        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "file_name": info["file_name"],
            "width": w,
            "height": h,
        }


def compute_object_depth_with_masks(
    coco: dict,
    depth_dir: Path,
    out_json: Path,
    min_depth_m: float = 0.10,
    max_depth_m: float = 10.0,
) -> None:
    """Compute exact mask-median (or core-box-median) metric depth per COCO annotation."""
    try:
        from pycocotools import mask as mask_utils
        has_pycoco = True
    except ImportError:
        has_pycoco = False
        print("[WARN] pycocotools not installed; falling back to inner-50% bbox median depth.")

    img_by_id = {im["id"]: im for im in coco["images"]}
    anns_by_img: Dict[int, List[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    filled = 0
    total = 0
    for img_id, anns in tqdm(anns_by_img.items(), desc="Extracting object mask depths"):
        info = img_by_id[img_id]
        dpath = depth_dir / f"{Path(info['file_name']).stem}.png"
        if not dpath.exists():
            continue
        depth_m = np.array(Image.open(dpath), dtype=np.float32) / 1000.0
        H, W = depth_m.shape[:2]
        orig_h, orig_w = int(info["height"]), int(info["width"])
        if (H, W) != (orig_h, orig_w):
            depth_m = np.array(Image.fromarray(depth_m, mode="F").resize((orig_w, orig_h), Image.BILINEAR), dtype=np.float32)
            H, W = orig_h, orig_w

        for ann in anns:
            total += 1
            if ann.get("iscrowd", 0):
                continue
            vals = None
            seg = ann.get("segmentation")
            if has_pycoco and seg:
                try:
                    if isinstance(seg, list):
                        rles = mask_utils.frPyObjects(seg, H, W)
                        rle = mask_utils.merge(rles)
                    elif isinstance(seg, dict) and isinstance(seg.get("counts"), list):
                        rle = mask_utils.frPyObjects(seg, H, W)
                    else:
                        rle = seg
                    m = mask_utils.decode(rle).astype(bool)
                    vals = depth_m[m]
                except Exception:
                    vals = None

            if vals is None or vals.size < 4:
                x, y, w, h = ann["bbox"]
                x1 = int(np.clip(x + 0.25 * w, 0, W - 1))
                x2 = int(np.clip(x + 0.75 * w, x1 + 1, W))
                y1 = int(np.clip(y + 0.25 * h, 0, H - 1))
                y2 = int(np.clip(y + 0.75 * h, y1 + 1, H))
                vals = depth_m[y1:y2, x1:x2].reshape(-1)

            valid = vals[(vals >= min_depth_m) & (vals <= max_depth_m)]
            if valid.size > 0:
                ann["depth_m"] = round(float(np.median(valid)), 4)
                filled += 1
            else:
                ann["depth_m"] = None

    with open(out_json, "w") as f:
        json.dump(coco, f)
    print(f"[OK] Saved {out_json} ({filled}/{total} annotations have metric object depth)")


@torch.no_grad()
def run_split(
    coco_root: Path,
    depth_root: Path,
    split: str,
    model,
    processor,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    robot_subset: bool,
    save_size: int,
) -> None:
    ann_path = coco_root / "annotations" / f"instances_{split}.json"
    with open(ann_path, "r") as f:
        coco = json.load(f)

    if robot_subset:
        allowed_cat_ids = {c["id"] for c in coco["categories"] if c["name"] in set(ROBOT_ARM_SUBSET_NAMES)}
        used_img_ids = {a["image_id"] for a in coco["annotations"] if a["category_id"] in allowed_cat_ids}
        img_infos = [im for im in coco["images"] if im["id"] in used_img_ids]
        print(f"[{split}] Robot-arm subset selected {len(img_infos)}/{len(coco['images'])} images.")
    else:
        img_infos = coco["images"]

    out_dir = depth_root / split
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = RawImageListDataset(coco_root / split, img_infos, out_dir, processor)
    print(f"[{split}] Pending images to run depth teacher on: {len(ds)} (already done: {len(img_infos) - len(ds)})")

    if len(ds) > 0:
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        use_amp = device.type == "cuda"
        for batch in tqdm(loader, desc=f"DepthAnythingV2 [{split}]"):
            pv = batch["pixel_values"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(pixel_values=pv).predicted_depth  # [B, H', W'] in meters

            pred = pred.float().unsqueeze(1)  # [B, 1, H', W']
            # Save compact fixed-size 16-bit PNG millimeter maps (fast disk I/O during training)
            pred_small = F.interpolate(pred, size=(save_size, save_size), mode="bilinear", align_corners=False)
            pred_mm = (pred_small.squeeze(1).clamp(0.0, 65.535) * 1000.0).round().to(torch.uint16).cpu().numpy()

            for i, fname in enumerate(batch["file_name"]):
                stem = Path(fname).stem
                Image.fromarray(pred_mm[i], mode="I;16").save(out_dir / f"{stem}.png")

    # Enrich annotation JSON with exact mask-median depth_m per object
    out_json = coco_root / "annotations" / f"instances_{split}_with_depth.json"
    compute_object_depth_with_masks(coco, out_dir, out_json)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Metric Depth maps for COCO 2017 via Depth Anything V2")
    ap.add_argument("--coco-root", type=str, default="/workspace/datasets/coco2017")
    ap.add_argument("--depth-root", type=str, default="/workspace/datasets/coco2017/depth_metric_indoor")
    ap.add_argument("--splits", nargs="+", default=["val2017", "train2017"])
    ap.add_argument("--teacher", choices=["small", "base", "large"], default="small")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--save-size", type=int, default=256, help="Saved depth PNG resolution (saves space & I/O)")
    ap.add_argument("--robot-subset", action="store_true", help="Only process COCO images containing robot-arm classes")
    args = ap.parse_args()

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_id = TEACHER_MODELS[args.teacher]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Loading metric depth teacher: {model_id} on {device}")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

    coco_root = Path(args.coco_root)
    depth_root = Path(args.depth_root)

    for split in args.splits:
        run_split(
            coco_root=coco_root,
            depth_root=depth_root,
            split=split,
            model=model,
            processor=processor,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            robot_subset=args.robot_subset,
            save_size=args.save_size,
        )


if __name__ == "__main__":
    main()
