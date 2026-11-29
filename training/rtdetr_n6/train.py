#!/usr/bin/env python3
"""
train.py — Vast.ai & Local Trainer for RT-DETR-N6-Depth (COCO 2017 + Metric Depth).

Features:
  - Mixed-precision AMP (bf16/fp16) + gradient clipping + EMA model tracking
  - CosineAnnealingLR with linear warmup and lower backbone learning rate
  - Validation metrics:
      * Detection AP@0.5 / mean matched IoU
      * Dense Depth AbsRel, RMSE (m), delta < 1.25
      * Per-object metric depth MAE (cm) & 3D robot-frame position error (cm)
  - Visual sample grids (RGB + 2D boxes + depth heatmap + 3D XYZ overlay)
  - Supports `--synthetic` flag for instant zero-download local smoke tests!

Usage (Vast.ai GPU):
  python3 training/rtdetr_n6/train.py --config training/configs/rtdetr_n6_coco_depth.yaml

Usage (Local smoke test without COCO download):
  python3 training/rtdetr_n6/train.py --config training/configs/rtdetr_n6_coco_depth.yaml \
      --synthetic --epochs 2 --batch-size 4 --output-dir /tmp/rtdetr_smoke
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

# Avoid EMFILE ("Too many open files") in Docker/Vast.ai DataLoader workers when
# passing per-image target dicts with 7+ tensors across batch_size=64.
try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except RuntimeError:
    pass
try:
    import resource
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, _hard), _hard))
except Exception:
    pass

from dataset import (
    COCODepthDataset,
    SyntheticCOCODepthDataset,
    collate_coco_depth,
    get_class_names,
)
from losses import RTDETRDepthCriterion, box_cxcywh_to_xyxy, box_iou_matrix
from model import RTDETRN6Depth, build_rtdetr_n6_depth
from robot_geometry import RobotArmProjector


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_scheduler(optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(
    model: RTDETRN6Depth,
    loader: DataLoader,
    criterion: RTDETRDepthCriterion,
    projector: RobotArmProjector,
    device: torch.device,
    max_depth_m: float,
    score_thresh: float = 0.25,
) -> Dict[str, float]:
    model.eval()
    loss_sums: Dict[str, float] = {}
    n_batches = 0

    abs_rel_sum, rmse_sq_sum, delta1_sum, depth_px_cnt = 0.0, 0.0, 0.0, 0
    obj_z_err_cm: List[float] = []
    pos_3d_err_cm: List[float] = []
    tp_50, fp_50, fn_50 = 0, 0, 0

    for images, targets, gt_depths, gt_masks in loader:
        images = images.to(device, non_blocking=True)
        gt_depths = gt_depths.to(device, non_blocking=True)
        gt_masks = gt_masks.to(device, non_blocking=True)
        targets_dev = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        outputs = model(images)
        _, metrics = criterion(outputs, targets_dev, gt_depths, gt_masks)
        for k, v in metrics.items():
            loss_sums[k] = loss_sums.get(k, 0.0) + v
        n_batches += 1

        # Dense depth metrics in meters
        pred_d_m = outputs["depth_map"].clamp(1e-3, 1.0) * max_depth_m
        gt_d_m = gt_depths.clamp(1e-3, 1.0) * max_depth_m
        valid = gt_masks & (gt_d_m > 0.1)
        if valid.any():
            p = pred_d_m[valid]
            g = gt_d_m[valid]
            abs_rel_sum += float((torch.abs(p - g) / g).sum().item())
            rmse_sq_sum += float(((p - g) ** 2).sum().item())
            ratio = torch.max(p / g, g / p)
            delta1_sum += float((ratio < 1.25).float().sum().item())
            depth_px_cnt += int(g.numel())

        # Per-object detection + depth + 3D position error
        probs = outputs["pred_logits"].sigmoid()
        scores, pred_labels = probs.max(dim=-1)
        pred_boxes = outputs["pred_boxes"]
        pred_obj_z_m = outputs["pred_depth"][:, :, 0] * max_depth_m

        for b in range(images.shape[0]):
            gt_b = targets_dev[b]["boxes"]
            gt_l = targets_dev[b]["labels"]
            gt_z_m = targets_dev[b]["obj_depths"] * max_depth_m
            gt_zv = targets_dev[b]["obj_depth_valid"]

            keep = scores[b] >= score_thresh
            pb = pred_boxes[b][keep]
            pl = pred_labels[b][keep]
            ps = scores[b][keep]
            pz = pred_obj_z_m[b][keep]

            if gt_b.numel() == 0:
                fp_50 += int(pb.shape[0])
                continue
            if pb.numel() == 0:
                fn_50 += int(gt_b.shape[0])
                continue

            order = torch.argsort(ps, descending=True)
            pb, pl, pz = pb[order], pl[order], pz[order]
            iou_mat, _ = box_iou_matrix(box_cxcywh_to_xyxy(pb), box_cxcywh_to_xyxy(gt_b))
            matched_gt = set()

            for i in range(pb.shape[0]):
                best_j = int(torch.argmax(iou_mat[i]).item())
                best_iou = float(iou_mat[i, best_j].item())
                if best_iou >= 0.5 and int(pl[i].item()) == int(gt_l[best_j].item()) and best_j not in matched_gt:
                    tp_50 += 1
                    matched_gt.add(best_j)
                    if bool(gt_zv[best_j].item()):
                        zm_pred = float(pz[i].item())
                        zm_gt = float(gt_z_m[best_j].item())
                        obj_z_err_cm.append(abs(zm_pred - zm_gt) * 100.0)
                        _, xyz_p, _ = projector.backproject(*pb[i].cpu().tolist(), zm_pred)
                        _, xyz_g, _ = projector.backproject(*gt_b[best_j].cpu().tolist(), zm_gt)
                        dist_cm = float(np.linalg.norm(np.array(xyz_p) - np.array(xyz_g)) * 100.0)
                        pos_3d_err_cm.append(dist_cm)
                else:
                    fp_50 += 1
            fn_50 += int(gt_b.shape[0] - len(matched_gt))

    prec = tp_50 / max(1, tp_50 + fp_50)
    rec = tp_50 / max(1, tp_50 + fn_50)
    f1_50 = 2.0 * prec * rec / max(1e-6, prec + rec)

    res = {f"val_{k}": v / max(1, n_batches) for k, v in loss_sums.items()}
    res.update(
        {
            "val_prec50": prec,
            "val_rec50": rec,
            "val_f1_50": f1_50,
            "val_depth_absrel": abs_rel_sum / max(1, depth_px_cnt),
            "val_depth_rmse_m": math.sqrt(rmse_sq_sum / max(1, depth_px_cnt)),
            "val_depth_delta1": delta1_sum / max(1, depth_px_cnt),
            "val_obj_depth_mae_cm": float(np.mean(obj_z_err_cm)) if obj_z_err_cm else 0.0,
            "val_pos3d_err_cm": float(np.mean(pos_3d_err_cm)) if pos_3d_err_cm else 0.0,
        }
    )
    return res


@torch.no_grad()
def save_visual_grid(
    model: RTDETRN6Depth,
    dataset,
    projector: RobotArmProjector,
    device: torch.device,
    out_path: Path,
    num_samples: int = 4,
) -> None:
    """Save side-by-side RGB+3D boxes | Predicted Depth | GT Depth verification PNG."""
    model.eval()
    n = min(num_samples, len(dataset))
    S = projector.img_size
    canvas = Image.new("RGB", (S * 3, S * n))

    for row in range(n):
        img_t, _, gt_d, _ = dataset[row]
        out = model(img_t.unsqueeze(0).to(device))
        dets = projector.decode(
            out["pred_logits"][0].cpu().numpy(),
            out["pred_boxes"][0].cpu().numpy(),
            out["pred_depth"][0].cpu().numpy(),
            out["depth_map"][0].cpu().numpy(),
            mask_coeffs=out["pred_mask_coeffs"][0].cpu().numpy(),
            mask_protos=out["mask_protos"][0].cpu().numpy(),
            score_thresh=0.30,
            max_dets=8,
            keep_masks=True,
        )

        # Panel 0: RGB + translucent shape masks + predicted boxes + grasp axis + Z depth
        rgb = (img_t.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        for d in dets:
            if d.mask_64 is not None and d.mask_64.any():
                m_up = np.array(
                    Image.fromarray(d.mask_64.astype(np.uint8) * 255).resize((S, S), Image.NEAREST)
                ) > 127
                rgb[m_up] = (rgb[m_up].astype(np.float32) * 0.55 + np.array([0, 220, 120]) * 0.45).astype(np.uint8)
        pil_rgb = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_rgb)
        for d in dets:
            cx, cy, w, h = d.bbox_norm
            x1, y1 = int((cx - 0.5 * w) * S), int((cy - 0.5 * h) * S)
            x2, y2 = int((cx + 0.5 * w) * S), int((cy + 0.5 * h) * S)
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
            # Grasp principal axis line through shape centroid
            scx, scy = d.centroid_norm
            ang = math.radians(d.grasp_angle_deg)
            dx, dy = math.cos(ang) * 18.0, math.sin(ang) * 18.0
            draw.line([scx * S - dx, scy * S - dy, scx * S + dx, scy * S + dy], fill=(255, 60, 60), width=2)
            draw.text((max(2, x1 + 2), max(2, y1 + 2)), f"{d.class_name[:8]} {d.depth_m:.2f}m", fill=(255, 255, 0))

        # Panel 1 & 2: Predicted depth & GT depth colorized
        def colorize(d_arr: np.ndarray) -> Image.Image:
            d_u8 = (np.clip(d_arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            # Simple turbo-like false color: near=red/yellow, far=blue
            r = np.clip(255 - d_u8 * 1.4, 0, 255).astype(np.uint8)
            g = np.clip(255 - np.abs(d_u8.astype(np.int16) - 128) * 2, 0, 255).astype(np.uint8)
            b = d_u8
            return Image.fromarray(np.stack([r, g, b], axis=-1)).resize((S, S), Image.NEAREST)

        pred_d_img = colorize(out["depth_map"][0, 0].cpu().numpy())
        gt_d_img = colorize(gt_d[0].numpy())

        canvas.paste(pil_rgb, (0, row * S))
        canvas.paste(pred_d_img, (S, row * S))
        canvas.paste(gt_d_img, (S * 2, row * S))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train RT-DETR-N6-Depth on COCO 2017 + Metric Depth")
    ap.add_argument("--config", type=str, default="training/configs/rtdetr_n6_coco_depth.yaml")
    ap.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume epoch & optimizer")
    ap.add_argument("--init-weights", type=str, default=None, help="Initialize model weights from Stage-1 checkpoint (resets epoch/optimizer for fine-tuning)")
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--variant", type=str, default=None, choices=["nano", "small", "base"])
    ap.add_argument("--robot-subset", action="store_true", help="Filter COCO to 20 tabletop robot-arm classes")
    ap.add_argument("--synthetic", action="store_true", help="Use synthetic dataset for fast local smoke test")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.output_dir:
        cfg["train"]["output_dir"] = args.output_dir
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.variant:
        cfg["model"]["variant"] = args.variant
    if args.robot_subset:
        cfg["data"]["robot_subset"] = True
        cfg["model"]["num_classes"] = 20

    seed_everything(int(cfg.get("seed", 42)))
    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples").mkdir(exist_ok=True)
    with open(out_dir / "resolved_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | Experiment: {cfg['experiment_name']} | Output: {out_dir}")

    # Datasets
    mcfg = cfg["model"]
    dcfg = cfg["data"]
    tcfg = cfg["train"]

    if args.synthetic:
        print("[INFO] Using SyntheticCOCODepthDataset (smoke test mode)")
        train_ds = SyntheticCOCODepthDataset(
            num_samples=32, img_size=mcfg["img_size"], num_classes=mcfg["num_classes"], max_depth_m=mcfg["max_depth_m"]
        )
        val_ds = SyntheticCOCODepthDataset(
            num_samples=16, img_size=mcfg["img_size"], num_classes=mcfg["num_classes"], max_depth_m=mcfg["max_depth_m"]
        )
        class_names = get_class_names(dcfg.get("robot_subset", False))
        num_workers = 0
    else:
        coco_root = Path(dcfg["coco_root"])
        # Prefer depth-enriched JSON if generated by generate_coco_depth.py
        train_ann = dcfg["train_ann"]
        val_ann = dcfg["val_ann"]
        if (coco_root / "annotations/instances_train2017_with_depth.json").exists():
            train_ann = "annotations/instances_train2017_with_depth.json"
        if (coco_root / "annotations/instances_val2017_with_depth.json").exists():
            val_ann = "annotations/instances_val2017_with_depth.json"

        train_ds = COCODepthDataset(
            coco_root=str(coco_root),
            ann_file=train_ann,
            split="train2017",
            depth_root=dcfg.get("depth_root"),
            img_size=mcfg["img_size"],
            max_depth_m=mcfg["max_depth_m"],
            min_depth_m=mcfg["min_depth_m"],
            robot_subset=dcfg.get("robot_subset", False),
            augment=True,
        )
        val_ds = COCODepthDataset(
            coco_root=str(coco_root),
            ann_file=val_ann,
            split="val2017",
            depth_root=dcfg.get("depth_root"),
            img_size=mcfg["img_size"],
            max_depth_m=mcfg["max_depth_m"],
            min_depth_m=mcfg["min_depth_m"],
            robot_subset=dcfg.get("robot_subset", False),
            augment=False,
        )
        class_names = train_ds.class_names
        cfg["model"]["num_classes"] = len(class_names)
        num_workers = int(dcfg.get("num_workers", 4))

    train_loader = DataLoader(
        train_ds,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_coco_depth,
        drop_last=len(train_ds) >= int(tcfg["batch_size"]),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(tcfg["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_coco_depth,
    )

    # Model, EMA, Loss, Projector
    model = build_rtdetr_n6_depth(cfg, export_mode=False).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] RTDETRN6Depth ({mcfg['variant']}): {n_params:,d} params ({n_params/1e6:.2f}M) | "
          f"img={mcfg['img_size']} | queries={model.num_queries} | classes={mcfg['num_classes']}")

    ema = ModelEMA(model, decay=float(tcfg.get("ema_decay", 0.999)))
    projector = RobotArmProjector.from_config(cfg, class_names=class_names)
    lcfg = cfg["loss"]
    criterion = RTDETRDepthCriterion(
        num_classes=int(mcfg["num_classes"]),
        max_depth_m=float(mcfg["max_depth_m"]),
        matcher_cls=float(lcfg["matcher_cls"]),
        matcher_bbox=float(lcfg["matcher_bbox"]),
        matcher_giou=float(lcfg["matcher_giou"]),
        matcher_depth=float(lcfg["matcher_depth"]),
        weight_vfl=float(lcfg["weight_vfl"]),
        weight_bbox=float(lcfg["weight_bbox"]),
        weight_giou=float(lcfg["weight_giou"]),
        weight_obj_depth=float(lcfg["weight_obj_depth"]),
        weight_dense_depth=float(lcfg["weight_dense_depth"]),
        weight_mask=float(lcfg.get("weight_mask", 2.0)),
        aux_weight=float(lcfg["aux_weight"]),
    )

    # Optimizer with lower backbone LR (standard DETR/RT-DETR recipe)
    base_lr = float(tcfg["lr"])
    bb_mult = float(tcfg.get("backbone_lr_mult", 0.25))
    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": base_lr * bb_mult},
            {"params": other_params, "lr": base_lr},
        ],
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
    )

    epochs = int(tcfg["epochs"])
    grad_accum = int(tcfg.get("grad_accum_steps", 1))
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(tcfg.get("warmup_epochs", 3)) * steps_per_epoch
    min_lr_ratio = float(tcfg.get("min_lr", 1e-6)) / max(1e-9, base_lr)
    scheduler = build_scheduler(optimizer, total_steps, warmup_steps, min_lr_ratio)

    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (tcfg.get("amp_dtype", "bf16") == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_epoch = 0
    global_step = 0
    best_score = -1e9

    if args.init_weights and os.path.isfile(args.init_weights):
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        src_sd = ckpt.get("ema", ckpt.get("model", ckpt))
        dst_sd = model.state_dict()
        loaded = {}
        skipped = []
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                loaded[k] = v
            else:
                skipped.append(k)
        model.load_state_dict(loaded, strict=False)
        ema.ema.load_state_dict(model.state_dict())
        print(f"[INIT-WEIGHTS] Loaded {len(loaded)}/{len(dst_sd)} tensors from {args.init_weights} (skipped={len(skipped)})")

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_score = float(ckpt.get("best_score", -1e9))
        print(f"[RESUME] Loaded {args.resume} (resuming at epoch {start_epoch}, best_score={best_score:.4f})")

    metrics_log = out_dir / "metrics.jsonl"

    for epoch in range(start_epoch, epochs):
        model.train()
        t0 = time.time()
        running: Dict[str, float] = {}
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (images, targets, gt_depths, gt_masks) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            gt_depths = gt_depths.to(device, non_blocking=True)
            gt_masks = gt_masks.to(device, non_blocking=True)
            targets_dev = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(images)
                loss, step_metrics = criterion(outputs, targets_dev, gt_depths, gt_masks)
                loss_scaled = loss / grad_accum

            scaler.scale(loss_scaled).backward()

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("clip_grad_norm", 1.0)))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                ema.update(model, global_step)

            for k, v in step_metrics.items():
                running[k] = running.get(k, 0.0) + v
            n_batches += 1

        dt = time.time() - t0
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[1]["lr"],
            "sec": round(dt, 2),
        }
        for k, v in running.items():
            row[k] = round(v / max(1, n_batches), 5)

        do_eval = ((epoch + 1) % int(tcfg.get("eval_every", 2)) == 0) or (epoch == epochs - 1)
        if do_eval:
            val_metrics = evaluate(ema.ema, val_loader, criterion, projector, device, float(mcfg["max_depth_m"]))
            row.update({k: round(v, 5) for k, v in val_metrics.items()})
            # Composite score: reward F1@50 and delta1 accuracy, penalize RMSE
            score = val_metrics["val_f1_50"] + 0.5 * val_metrics["val_depth_delta1"] - 0.1 * val_metrics["val_depth_rmse_m"]
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "best_score": best_score,
                        "config": cfg,
                        "class_names": class_names,
                        "model": model.state_dict(),
                        "ema": ema.ema.state_dict(),
                    },
                    out_dir / "best.pt",
                )
                print(f"  [BEST] Saved best.pt (score={best_score:.4f}, F1@50={val_metrics['val_f1_50']:.3f}, "
                      f"RMSE={val_metrics['val_depth_rmse_m']:.3f}m, 3D_err={val_metrics['val_pos3d_err_cm']:.1f}cm)")

        if ((epoch + 1) % int(tcfg.get("vis_every", 2)) == 0) or (epoch == epochs - 1):
            save_visual_grid(ema.ema, val_ds, projector, device, out_dir / "samples" / f"ep{epoch:03d}.png")

        # Always persist latest.pt for seamless Vast.ai spot-instance resume
        ckpt_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_score": best_score,
            "config": cfg,
            "class_names": class_names,
            "model": model.state_dict(),
            "ema": ema.ema.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        torch.save(ckpt_payload, out_dir / "latest.pt")
        if (epoch + 1) % int(tcfg.get("save_every", 5)) == 0:
            torch.save(ckpt_payload, out_dir / f"epoch_{epoch:03d}.pt")

        with open(metrics_log, "a") as mf:
            mf.write(json.dumps(row) + "\n")

        print(
            f"[EP {epoch:03d}/{epochs:03d}] {dt:5.1f}s | lr={row['lr']:.2e} | "
            f"tot={row['loss_total']:.3f} (vfl={row['loss_vfl']:.3f} box={row['loss_bbox']:.3f} "
            f"giou={row['loss_giou']:.3f} msk={row['loss_mask']:.3f} zd={row['loss_obj_depth']:.3f} dd={row['loss_dense_depth']:.3f})"
            + (
                f" || F1@50={row['val_f1_50']:.3f} RMSE={row['val_depth_rmse_m']:.3f}m "
                f"d1={row['val_depth_delta1']:.3f} 3D={row['val_pos3d_err_cm']:.1f}cm"
                if do_eval
                else ""
            ),
            flush=True,
        )

    print(f"[DONE] Training finished. Best checkpoint: {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
