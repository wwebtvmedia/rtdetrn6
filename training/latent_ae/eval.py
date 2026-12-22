"""
eval.py — Strict Held-Out Evaluation for Latent Auto-Encoder Transformer.

Reports:
  - Dense Metric Depth: RMSE (m), MAE (m), delta1 (<1.25), mean sigma (m)
  - Automatic Object Detection: Precision, Recall, F1@IoU50, mean IoU
  - Per-Object Metric Depth & Occlusion: obj_depth_mae_m, occ_mae
  - Statistical Uncertainty Calibration: Pearson corr(pred_sigma, |depth_err|)

Usage:
    python3 -m training.latent_ae.eval \
        --checkpoint /workspace/runs/latent_ae/best.pt \
        --data-dir /workspace/datasets/raytrace_npz \
        --split test \
        --out-json /workspace/runs/latent_ae/metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import StaircaseVideoDataset, strict_video_split
from .losses import box_cxcywh_to_xyxy, generalized_box_iou
from .model import LatentAutoEncoderTransformer


def _pearson(a: List[float], b: List[float]) -> float:
    if len(a) < 2:
        return 0.0
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.std() < 1e-8 or xb.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(xa, xb)[0, 1])


@torch.no_grad()
def evaluate(
    model: LatentAutoEncoderTransformer,
    loader: DataLoader,
    device: torch.device,
    score_thresh: float = 0.5,
    iou_thresh: float = 0.5,
) -> Dict[str, float]:
    model.eval()
    max_d = model.max_depth_m

    d_sq_sum, d_abs_sum, d_d1_sum, d_count = 0.0, 0.0, 0, 0
    d_sigma_sum = 0.0

    tp, fp, fn = 0, 0, 0
    matched_ious: List[float] = []
    obj_d_errs: List[float] = []
    obj_d_sigs: List[float] = []
    occ_errs: List[float] = []

    for batch in loader:
        frames = batch["frames"].to(device)
        delta_t = batch.get("delta_t")
        valid_mask = batch.get("valid_mask")
        if delta_t is not None:
            delta_t = delta_t.to(device)
        if valid_mask is not None:
            valid_mask = valid_mask.to(device)

        out = model(frames, delta_t=delta_t, valid_mask=valid_mask, mask_ratio=0.0)

        # Dense depth metrics
        if "depth_last" in batch:
            gt_d = batch["depth_last"].to(device)
            pred_d = out["depth_map"]
            if gt_d.shape[-2:] != pred_d.shape[-2:]:
                gt_d = F.interpolate(gt_d, size=pred_d.shape[-2:], mode="bilinear", align_corners=False)
            mask = (gt_d > 1e-4) & (gt_d < 1.0)
            if mask.any():
                pm = pred_d[mask].clamp(1e-4, 1.0) * max_d
                gm = gt_d[mask].clamp(1e-4, 1.0) * max_d
                diff = pm - gm
                d_sq_sum += float((diff ** 2).sum().item())
                d_abs_sum += float(diff.abs().sum().item())
                ratio = torch.maximum(pm / gm, gm / pm)
                d_d1_sum += int((ratio < 1.25).sum().item())
                d_count += int(mask.sum().item())
                if "depth_log_sigma" in out:
                    sig_m = torch.exp(out["depth_log_sigma"][mask].clamp(-4.0, 2.0)) * max_d
                    d_sigma_sum += float(sig_m.sum().item())

        # Detection + object depth + uncertainty + occlusion metrics
        if "det_boxes" in batch and "det_logits" in out:
            bsz = frames.shape[0]
            probs = out["det_logits"].softmax(dim=-1)
            bg_idx = probs.shape[-1] - 1
            fg_probs = probs[..., :-1]
            scores, pred_cls = fg_probs.max(dim=-1)

            for b in range(bsz):
                gt_v = batch["det_valid"][b].bool().to(device)
                gt_b = batch["det_boxes"][b, gt_v].to(device)
                gt_c = batch["det_classes"][b, gt_v].to(device)
                gt_z = batch["det_depths"][b, gt_v].to(device)
                gt_o = batch["det_occlusion"][b, gt_v].to(device)

                keep = (scores[b] >= score_thresh) & (pred_cls[b] < bg_idx)
                pb = out["det_boxes"][b, keep]
                pc = pred_cls[b, keep]
                ps = scores[b, keep]
                pz = out["det_depth"][b, keep, 0]
                plog_s = out["det_depth"][b, keep, 1]
                po = out["det_occ"][b, keep, 0]

                if gt_b.shape[0] == 0:
                    fp += int(pb.shape[0])
                    continue
                if pb.shape[0] == 0:
                    fn += int(gt_b.shape[0])
                    continue

                # Compute plain IoU matrix
                b1 = box_cxcywh_to_xyxy(pb)
                b2 = box_cxcywh_to_xyxy(gt_b)
                lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
                rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
                wh = (rb - lt).clamp(min=0)
                inter = wh[..., 0] * wh[..., 1]
                a1 = (b1[:, 2] - b1[:, 0]).clamp(min=0) * (b1[:, 3] - b1[:, 1]).clamp(min=0)
                a2 = (b2[:, 2] - b2[:, 0]).clamp(min=0) * (b2[:, 3] - b2[:, 1]).clamp(min=0)
                iou_mat = inter / (a1[:, None] + a2[None, :] - inter + 1e-6)

                # Greedy score-sorted matching
                order = torch.argsort(ps, descending=True)
                matched_gt = set()
                for pi in order.tolist():
                    best_g, best_iou = -1, iou_thresh
                    for gi in range(gt_b.shape[0]):
                        if gi in matched_gt:
                            continue
                        if int(pc[pi].item()) != int(gt_c[gi].item()):
                            continue
                        val = float(iou_mat[pi, gi].item())
                        if val >= best_iou:
                            best_iou = val
                            best_g = gi
                    if best_g >= 0:
                        tp += 1
                        matched_gt.add(best_g)
                        matched_ious.append(best_iou)
                        err_m = abs(float(pz[pi].item()) - float(gt_z[best_g].item())) * max_d
                        sig_m = math.exp(float(plog_s[pi].item())) * max_d
                        obj_d_errs.append(err_m)
                        obj_d_sigs.append(sig_m)
                        occ_errs.append(abs(float(po[pi].item()) - float(gt_o[best_g].item())))
                    else:
                        fp += 1
                fn += gt_b.shape[0] - len(matched_gt)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-8, prec + rec)

    return {
        "depth_rmse_m": math.sqrt(d_sq_sum / max(1, d_count)),
        "depth_mae_m": d_abs_sum / max(1, d_count),
        "depth_delta1": d_d1_sum / max(1, d_count),
        "depth_mean_sigma_m": d_sigma_sum / max(1, d_count),
        "det_precision": prec,
        "det_recall": rec,
        "det_f1_50": f1,
        "det_mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "obj_depth_mae_m": float(np.mean(obj_d_errs)) if obj_d_errs else 0.0,
        "obj_occ_mae": float(np.mean(occ_errs)) if occ_errs else 0.0,
        "uncertainty_error_corr": _pearson(obj_d_sigs, obj_d_errs),
        "det_tp": tp,
        "det_fp": fp,
        "det_fn": fn,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Latent AE Transformer on held-out video split")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--split", choices=["val", "test", "all"], default="test")
    p.add_argument("--clip-len", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--score-thresh", type=float, default=0.5)
    p.add_argument("--iou-thresh", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_kwargs = ckpt.get("model_kwargs")
    if model_kwargs is None:
        raise KeyError("Checkpoint missing 'model_kwargs'; re-save with updated train.py")

    model = LatentAutoEncoderTransformer(**model_kwargs).to(device)
    model.load_state_dict(ckpt["model"])

    npz_files = sorted(Path(args.data_dir).glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {args.data_dir}")
    by_id = {f.stem: f for f in npz_files}
    _, val_ids, test_ids = strict_video_split(list(by_id.keys()), train_ratio=0.7, val_ratio=0.15, seed=args.seed)
    if args.split == "val":
        chosen_ids = val_ids
    elif args.split == "test":
        chosen_ids = test_ids if test_ids else val_ids
    else:
        chosen_ids = sorted(by_id.keys())

    ds = StaircaseVideoDataset([by_id[i] for i in chosen_ids], clip_len=args.clip_len, stride=args.clip_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    print(f"[EVAL] split={args.split} | videos={len(chosen_ids)} | clips={len(ds)} | device={device}")

    metrics = evaluate(model, loader, device, score_thresh=args.score_thresh, iou_thresh=args.iou_thresh)
    print(json.dumps(metrics, indent=2))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[EVAL] Saved metrics -> {out_p}")


if __name__ == "__main__":
    main()
