"""
losses.py — Anti-static-background losses for Latent Auto-Encoder Transformer.

Components:
  1. Masked latent reconstruction: cosine + L1 computed ONLY on masked tokens
     (avoids trivial copying of the static staircase background).
  2. Motion-weighted temporal consistency: overweights spatial zones where
     |frame_t - frame_{t-1}| or exact optical flow (from 3D ray-tracing) is strong
     (arms, legs, jumps).
  3. Auxiliary metric depth reconstruction (64x64): L1 + scale-invariant log loss.
  4. Priority task loss: keypoint coords L1 + heatmap MSE + gesture CE + count SmoothL1.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_latent_recon_loss(
    recon_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    token_mask: torch.Tensor,
    cosine_weight: float = 1.0,
    l1_weight: float = 1.0,
) -> torch.Tensor:
    """
    Compute cosine + L1 reconstruction loss ONLY on masked tokens.

    Args:
        recon_tokens:  [B, T, N_s, D]
        target_tokens: [B, T, N_s, D] (stop-grad EMA targets)
        token_mask:    [B, T, N_s] bool (True = masked)
    """
    if not token_mask.any():
        return recon_tokens.sum() * 0.0

    pred = recon_tokens[token_mask]
    tgt = target_tokens[token_mask].detach()

    l1 = F.l1_loss(pred, tgt)
    cos = 1.0 - F.cosine_similarity(pred, tgt, dim=-1, eps=1e-6).mean()
    return cosine_weight * cos + l1_weight * l1


def compute_motion_weights(
    frame_curr: torch.Tensor,
    frame_prev: torch.Tensor,
    target_hw: tuple[int, int],
    optical_flow: Optional[torch.Tensor] = None,
    alpha: float = 4.0,
    min_weight: float = 1.0,
) -> torch.Tensor:
    """
    Build motion emphasis map [B, 1, H_t, W_t] from pixel diff or optical flow.
    """
    if optical_flow is not None:
        # optical_flow: [B, 2, H, W] -> magnitude
        mag = torch.sqrt((optical_flow ** 2).sum(dim=1, keepdim=True) + 1e-8)
    else:
        mag = (frame_curr - frame_prev).abs().mean(dim=1, keepdim=True)

    mag_small = F.interpolate(mag, size=target_hw, mode="area")
    # Normalize per sample so slow/fast clips both focus on moving regions
    norm = mag_small / (mag_small.amax(dim=(2, 3), keepdim=True) + 1e-5)
    return min_weight + alpha * norm.detach()


def motion_weighted_temporal_loss(
    feat_curr: torch.Tensor,
    feat_prev: torch.Tensor,
    frame_curr: torch.Tensor,
    frame_prev: torch.Tensor,
    optical_flow: Optional[torch.Tensor] = None,
    alpha: float = 4.0,
) -> torch.Tensor:
    """
    Temporal consistency loss on latent maps [B, C, H, W], weighted toward
    moving regions (|frame_t - frame_{t-1}| or optical flow magnitude).
    """
    weights = compute_motion_weights(
        frame_curr=frame_curr,
        frame_prev=frame_prev,
        target_hw=feat_curr.shape[-2:],
        optical_flow=optical_flow,
        alpha=alpha,
        min_weight=1.0,
    )
    diff = F.smooth_l1_loss(feat_curr, feat_prev.detach(), reduction="none").mean(dim=1, keepdim=True)
    return (diff * weights).sum() / (weights.sum() + 1e-6)


def depth_reconstruction_loss(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    silog_weight: float = 0.5,
) -> torch.Tensor:
    """
    Metric depth loss at decoder resolution (e.g. 64x64).
    pred_depth / gt_depth are normalized in (0, 1).
    """
    if gt_depth.shape[-2:] != pred_depth.shape[-2:]:
        gt_depth = F.interpolate(gt_depth, size=pred_depth.shape[-2:], mode="bilinear", align_corners=False)

    if valid_mask is None:
        mask = (gt_depth > 1e-4) & (gt_depth < 1.0)
    else:
        mask = valid_mask.bool()
        if mask.shape[-2:] != pred_depth.shape[-2:]:
            mask = F.interpolate(mask.float(), size=pred_depth.shape[-2:], mode="nearest").bool()

    if not mask.any():
        return pred_depth.sum() * 0.0

    p = pred_depth[mask].clamp(1e-4, 1.0)
    g = gt_depth[mask].clamp(1e-4, 1.0)

    l1 = F.l1_loss(p, g)
    log_diff = torch.log(p) - torch.log(g)
    silog = torch.sqrt((log_diff ** 2).mean() - 0.5 * (log_diff.mean() ** 2) + 1e-6)
    return l1 + silog_weight * silog


def make_gaussian_heatmaps(
    kp_coords: torch.Tensor,
    height: int,
    width: int,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Generate target heatmaps [B, K, H, W] from normalized coords [B, K, 2]."""
    bsz, k, _ = kp_coords.shape
    ys = torch.linspace(0.5 / height, 1.0 - 0.5 / height, height, device=kp_coords.device)
    xs = torch.linspace(0.5 / width, 1.0 - 0.5 / width, width, device=kp_coords.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    cx = kp_coords[..., 0].view(bsz, k, 1, 1) * width
    cy = kp_coords[..., 1].view(bsz, k, 1, 1) * height
    dist2 = (gx.view(1, 1, height, width) * width - cx) ** 2 + (
        gy.view(1, 1, height, width) * height - cy
    ) ** 2
    return torch.exp(-dist2 / (2.0 * sigma * sigma))


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise GIoU matrix [N, M] for boxes in normalized xyxy format.
    """
    area1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0))
    area2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0))

    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-6
    iou = inter / union

    c_lt = torch.minimum(boxes1[:, None, :2], boxes2[None, :, :2])
    c_rb = torch.maximum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    c_wh = (c_rb - c_lt).clamp(min=0)
    c_area = c_wh[..., 0] * c_wh[..., 1] + 1e-6
    return iou - (c_area - union) / c_area


def _hungarian_match(cost: torch.Tensor) -> tuple[list[int], list[int]]:
    """Optimal bipartite assignment using scipy if installed, else greedy fallback."""
    cost_np = cost.detach().cpu().numpy()
    try:
        from scipy.optimize import linear_sum_assignment
        ri, ci = linear_sum_assignment(cost_np)
        return ri.tolist(), ci.tolist()
    except Exception:
        n_q, n_g = cost_np.shape
        used_q, used_g = set(), set()
        ri, ci = [], []
        flat = cost_np.reshape(-1).argsort()
        for idx in flat:
            q = int(idx // n_g)
            g = int(idx % n_g)
            if q in used_q or g in used_g:
                continue
            ri.append(q)
            ci.append(g)
            used_q.add(q)
            used_g.add(g)
            if len(ri) == min(n_q, n_g):
                break
        return ri, ci


def laplacian_depth_uncertainty_loss(
    pred_z: torch.Tensor,
    log_sigma: torch.Tensor,
    gt_z: torch.Tensor,
) -> torch.Tensor:
    """
    Heteroscedastic Laplacian NLL for statistical depth uncertainty learning:
        L = sqrt(2) * |z_pred - z_gt| * exp(-log_sigma) + log_sigma
    Automatically learns higher sigma on occluded, distant, or fast-moving objects.
    """
    ls = log_sigma.clamp(-4.0, 2.0)
    err = (pred_z - gt_z).abs()
    return (1.41421356 * err * torch.exp(-ls) + ls).mean()


def detection_depth_occlusion_loss(
    det_logits: torch.Tensor,
    det_boxes: torch.Tensor,
    det_depth: torch.Tensor,
    det_occ: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_classes: torch.Tensor,
    gt_depths: torch.Tensor,
    gt_occlusion: torch.Tensor,
    gt_valid: torch.Tensor,
    eos_coef: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """
    Hungarian-matched set prediction loss for automatic object detection,
    metric depth + uncertainty (Laplacian NLL), and occlusion prediction.
    """
    bsz, num_q, num_cls_plus_bg = det_logits.shape
    bg_cls = num_cls_plus_bg - 1
    device = det_logits.device
    zero = det_logits.sum() * 0.0

    cls_weight = torch.ones(num_cls_plus_bg, device=device)
    cls_weight[bg_cls] = eos_coef

    target_classes = torch.full((bsz, num_q), bg_cls, dtype=torch.long, device=device)
    box_l1_terms = []
    giou_terms = []
    depth_terms = []
    occ_terms = []

    for b in range(bsz):
        valid_b = gt_valid[b].bool()
        if not valid_b.any():
            continue
        gb = gt_boxes[b, valid_b]
        gc = gt_classes[b, valid_b].long().clamp(0, bg_cls - 1)
        gd = gt_depths[b, valid_b]
        go = gt_occlusion[b, valid_b]

        pb = det_boxes[b]
        probs = det_logits[b].softmax(dim=-1)
        cost_cls = -probs[:, gc]
        cost_l1 = torch.cdist(pb, gb, p=1)
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(pb), box_cxcywh_to_xyxy(gb))
        cost = 1.0 * cost_cls + 5.0 * cost_l1 + 2.0 * cost_giou

        qi, gi = _hungarian_match(cost)
        qi_t = torch.tensor(qi, dtype=torch.long, device=device)
        gi_t = torch.tensor(gi, dtype=torch.long, device=device)

        target_classes[b, qi_t] = gc[gi_t]
        box_l1_terms.append(F.l1_loss(pb[qi_t], gb[gi_t]))
        giou_diag = generalized_box_iou(
            box_cxcywh_to_xyxy(pb[qi_t]), box_cxcywh_to_xyxy(gb[gi_t])
        ).diag()
        giou_terms.append((1.0 - giou_diag).mean())
        depth_terms.append(
            laplacian_depth_uncertainty_loss(
                det_depth[b, qi_t, 0], det_depth[b, qi_t, 1], gd[gi_t]
            )
        )
        occ_terms.append(F.smooth_l1_loss(det_occ[b, qi_t, 0], go[gi_t]))

    loss_cls = F.cross_entropy(det_logits.transpose(1, 2), target_classes, weight=cls_weight)
    loss_box = torch.stack(box_l1_terms).mean() if box_l1_terms else zero
    loss_giou = torch.stack(giou_terms).mean() if giou_terms else zero
    loss_obj_d = torch.stack(depth_terms).mean() if depth_terms else zero
    loss_occ = torch.stack(occ_terms).mean() if occ_terms else zero

    return {
        "det_cls": loss_cls,
        "det_box": loss_box,
        "det_giou": loss_giou,
        "det_depth": loss_obj_d,
        "det_occ": loss_occ,
    }


class LatentAELoss(nn.Module):
    """Combined multi-task loss with stage-configurable weights."""

    def __init__(
        self,
        w_mae: float = 1.0,
        w_depth: float = 0.5,
        w_depth_nll: float = 0.25,
        w_motion: float = 0.5,
        w_kp_coord: float = 2.0,
        w_kp_hm: float = 1.0,
        w_gesture: float = 1.0,
        w_count: float = 0.5,
        w_det_cls: float = 1.5,
        w_det_box: float = 5.0,
        w_det_giou: float = 2.0,
        w_det_depth: float = 1.0,
        w_det_occ: float = 1.0,
        motion_alpha: float = 4.0,
    ):
        super().__init__()
        self.w_mae = w_mae
        self.w_depth = w_depth
        self.w_depth_nll = w_depth_nll
        self.w_motion = w_motion
        self.w_kp_coord = w_kp_coord
        self.w_kp_hm = w_kp_hm
        self.w_gesture = w_gesture
        self.w_count = w_count
        self.w_det_cls = w_det_cls
        self.w_det_box = w_det_box
        self.w_det_giou = w_det_giou
        self.w_det_depth = w_det_depth
        self.w_det_occ = w_det_occ
        self.motion_alpha = motion_alpha

    def forward_single(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        mode: str = "mae",
    ) -> Dict[str, torch.Tensor]:
        """
        Compute losses for a single forward() call (Pass 1 MAE or Pass 3 fine-tune).
        """
        device = outputs["z_t"].device
        zero = outputs["z_t"].sum() * 0.0
        losses: Dict[str, torch.Tensor] = {}

        # Masked latent reconstruction (Pass 1)
        if "recon_tokens" in outputs and "target_tokens" in outputs:
            losses["mae"] = masked_latent_recon_loss(
                outputs["recon_tokens"], outputs["target_tokens"], outputs["token_mask"]
            )
        else:
            losses["mae"] = zero

        # Auxiliary depth reconstruction (+ dense Laplacian uncertainty NLL)
        if "depth_last" in batch:
            losses["depth"] = depth_reconstruction_loss(
                outputs["depth_map"], batch["depth_last"], batch.get("depth_valid_last")
            )
            if "depth_log_sigma" in outputs:
                gt_d = batch["depth_last"]
                if gt_d.shape[-2:] != outputs["depth_map"].shape[-2:]:
                    gt_d = F.interpolate(gt_d, size=outputs["depth_map"].shape[-2:], mode="bilinear", align_corners=False)
                losses["depth_nll"] = laplacian_depth_uncertainty_loss(
                    outputs["depth_map"], outputs["depth_log_sigma"], gt_d
                )
            else:
                losses["depth_nll"] = zero
        else:
            losses["depth"] = zero
            losses["depth_nll"] = zero

        # Motion-weighted temporal consistency across last two frames
        frames = batch.get("frames")
        if frames is not None and frames.shape[1] >= 2 and "encoded_seq" in outputs:
            enc = outputs["encoded_seq"]
            bsz, _, n_s, d = enc.shape
            h5 = w5 = int(round(n_s ** 0.5))
            feat_curr = enc[:, -1].transpose(1, 2).reshape(bsz, d, h5, w5)
            feat_prev = enc[:, -2].transpose(1, 2).reshape(bsz, d, h5, w5)
            losses["motion"] = motion_weighted_temporal_loss(
                feat_curr=feat_curr,
                feat_prev=feat_prev,
                frame_curr=frames[:, -1],
                frame_prev=frames[:, -2],
                optical_flow=batch.get("flow_last"),
                alpha=self.motion_alpha,
            )
        else:
            losses["motion"] = zero

        # Priority task losses
        if "kp_coords" in batch:
            kp_gt = batch["kp_coords"].to(device)
            losses["kp_coord"] = F.l1_loss(outputs["kp_coords"], kp_gt)
            hm_gt = make_gaussian_heatmaps(
                kp_gt, outputs["kp_heatmaps"].shape[-2], outputs["kp_heatmaps"].shape[-1]
            )
            losses["kp_hm"] = F.mse_loss(outputs["kp_heatmaps"], hm_gt)
        else:
            losses["kp_coord"] = zero
            losses["kp_hm"] = zero

        if "gesture" in batch:
            losses["gesture"] = F.cross_entropy(outputs["gesture_logits"], batch["gesture"].to(device))
        else:
            losses["gesture"] = zero

        if "count" in batch:
            losses["count"] = F.smooth_l1_loss(
                outputs["count_pred"].squeeze(-1), batch["count"].to(device).float()
            )
        else:
            losses["count"] = zero

        # Automatic detection + depth uncertainty + occlusion (ray-traced scenes)
        if "det_boxes" in batch and "det_logits" in outputs:
            det_losses = detection_depth_occlusion_loss(
                det_logits=outputs["det_logits"],
                det_boxes=outputs["det_boxes"],
                det_depth=outputs["det_depth"],
                det_occ=outputs["det_occ"],
                gt_boxes=batch["det_boxes"].to(device),
                gt_classes=batch["det_classes"].to(device),
                gt_depths=batch["det_depths"].to(device),
                gt_occlusion=batch["det_occlusion"].to(device),
                gt_valid=batch["det_valid"].to(device),
            )
            losses.update(det_losses)
        else:
            for k in ("det_cls", "det_box", "det_giou", "det_depth", "det_occ"):
                losses[k] = zero

        det_total = (
            self.w_det_cls * losses["det_cls"]
            + self.w_det_box * losses["det_box"]
            + self.w_det_giou * losses["det_giou"]
            + self.w_det_depth * losses["det_depth"]
            + self.w_det_occ * losses["det_occ"]
        )

        if mode == "mae":
            total = (
                self.w_mae * losses["mae"]
                + self.w_depth * losses["depth"]
                + self.w_depth_nll * losses["depth_nll"]
                + self.w_motion * losses["motion"]
            )
        elif mode == "finetune":
            total = (
                det_total
                + self.w_kp_coord * losses["kp_coord"]
                + self.w_kp_hm * losses["kp_hm"]
                + self.w_gesture * losses["gesture"]
                + self.w_count * losses["count"]
                + 0.5 * self.w_depth * losses["depth"]
                + 0.5 * self.w_depth_nll * losses["depth_nll"]
                + 0.25 * self.w_motion * losses["motion"]
            )
        else:
            raise ValueError(f"Unknown loss mode: {mode}")

        losses["total"] = total
        return losses

    def forward_rollout(
        self,
        rollout_out: Dict[str, torch.Tensor],
        clip: torch.Tensor,
        depth_seq: Optional[torch.Tensor] = None,
        flow_seq: Optional[torch.Tensor] = None,
        kp_seq: Optional[torch.Tensor] = None,
        gesture_seq: Optional[torch.Tensor] = None,
        count_seq: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute anti-drift rollout loss across K = T unrolled steps (Pass 2)."""
        mem_seq = rollout_out["mem_seq"]
        t_steps = mem_seq.shape[1]
        zero = mem_seq.sum() * 0.0

        motion_terms = []
        depth_terms = []
        kp_terms = []
        gesture_terms = []
        count_terms = []

        for t in range(t_steps):
            if t > 0:
                flow_t = flow_seq[:, t] if flow_seq is not None else None
                motion_terms.append(
                    motion_weighted_temporal_loss(
                        mem_seq[:, t],
                        mem_seq[:, t - 1],
                        clip[:, t],
                        clip[:, t - 1],
                        optical_flow=flow_t,
                        alpha=self.motion_alpha,
                    )
                )
            if depth_seq is not None:
                depth_terms.append(
                    depth_reconstruction_loss(rollout_out["depth_seq"][:, t], depth_seq[:, t])
                )
            if kp_seq is not None:
                kp_terms.append(F.l1_loss(rollout_out["kp_coords_seq"][:, t], kp_seq[:, t]))
            if gesture_seq is not None:
                gesture_terms.append(
                    F.cross_entropy(rollout_out["gesture_logits_seq"][:, t], gesture_seq[:, t])
                )
            if count_seq is not None:
                count_terms.append(
                    F.smooth_l1_loss(rollout_out["count_pred_seq"][:, t].squeeze(-1), count_seq[:, t].float())
                )

        loss_motion = torch.stack(motion_terms).mean() if motion_terms else zero
        loss_depth = torch.stack(depth_terms).mean() if depth_terms else zero
        loss_kp = torch.stack(kp_terms).mean() if kp_terms else zero
        loss_gesture = torch.stack(gesture_terms).mean() if gesture_terms else zero
        loss_count = torch.stack(count_terms).mean() if count_terms else zero

        total = (
            self.w_motion * loss_motion
            + self.w_depth * loss_depth
            + 0.5 * self.w_kp_coord * loss_kp
            + 0.5 * self.w_gesture * loss_gesture
            + 0.5 * self.w_count * loss_count
        )
        return {
            "total": total,
            "motion": loss_motion,
            "depth": loss_depth,
            "kp_coord": loss_kp,
            "gesture": loss_gesture,
            "count": loss_count,
        }
