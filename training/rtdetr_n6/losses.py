"""
losses.py — Hungarian Bipartite Matcher & Multi-Task RT-DETR + Metric Depth Loss.

Implements:
  1. Box utilities (cxcywh <-> xyxy, IoU, GIoU)
  2. HungarianMatcher (one-to-one matching -> NMS-free DETR)
  3. IoU-aware Varifocal Loss (VFL) as used in RT-DETR
  4. L1 + GIoU bounding box localization loss
  5. MonoDETR-style Laplacian Uncertainty Loss for per-query metric depth (z, log_sigma)
  6. Dense Depth Map Loss: Scale-Invariant Log (SI-Log) + Metric L1 + Multi-scale Gradient
  7. Deep auxiliary supervision on all intermediate decoder layers
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5, (x2 - x1).clamp(min=0.0), (y2 - y1).clamp(min=0.0)], dim=-1)


def box_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pairwise IoU and union between xyxy boxes1 [N, 4] and boxes2 [M, 4]."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=1e-6)
    return iou, union


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise GIoU between xyxy boxes1 [N, 4] and boxes2 [M, 4]."""
    iou, union = box_iou_matrix(boxes1, boxes2)
    lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    enclosing_area = wh[:, :, 0] * wh[:, :, 1]
    return iou - (enclosing_area - union) / enclosing_area.clamp(min=1e-6)


class HungarianMatcher(nn.Module):
    """One-to-one bipartite matching between predicted queries and GT objects."""

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        cost_depth: float = 1.5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_depth = cost_depth
        self.alpha = focal_alpha
        self.gamma = focal_gamma

    @torch.no_grad()
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        bsz, num_queries, _ = outputs["pred_logits"].shape
        device = outputs["pred_logits"].device
        indices: List[Tuple[torch.Tensor, torch.Tensor]] = []

        out_prob = outputs["pred_logits"].sigmoid()     # [B, Q, C]
        out_bbox = outputs["pred_boxes"]                # [B, Q, 4]
        out_depth = outputs["pred_depth"][:, :, 0]      # [B, Q] normalized depth in (0, 1)

        for b in range(bsz):
            tgt_ids = targets[b]["labels"]
            tgt_bbox = targets[b]["boxes"]
            tgt_depth = targets[b]["obj_depths"]        # normalized in [0, 1]
            tgt_dvalid = targets[b]["obj_depth_valid"]  # bool mask

            if tgt_ids.numel() == 0:
                indices.append((
                    torch.empty(0, dtype=torch.int64, device=device),
                    torch.empty(0, dtype=torch.int64, device=device),
                ))
                continue

            # Focal classification cost
            prob = out_prob[b][:, tgt_ids]  # [Q, M]
            neg_cost = (1.0 - self.alpha) * (prob ** self.gamma) * (-(1.0 - prob + 1e-6).log())
            pos_cost = self.alpha * ((1.0 - prob) ** self.gamma) * (-(prob + 1e-6).log())
            cost_cls = pos_cost - neg_cost

            # L1 + GIoU box cost
            cost_bbox = torch.cdist(out_bbox[b], tgt_bbox, p=1)
            cost_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(out_bbox[b]),
                box_cxcywh_to_xyxy(tgt_bbox),
            )

            # Depth L1 cost (masked where GT depth is valid)
            d_diff = torch.abs(out_depth[b][:, None] - tgt_depth[None, :])
            cost_depth = d_diff * tgt_dvalid[None, :].float()

            C = (
                self.cost_class * cost_cls
                + self.cost_bbox * cost_bbox
                + self.cost_giou * cost_giou
                + self.cost_depth * cost_depth
            )
            C = C.nan_to_num(nan=1e4, posinf=1e4, neginf=-1e4).cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(C)
            indices.append((
                torch.as_tensor(row_ind, dtype=torch.int64, device=device),
                torch.as_tensor(col_ind, dtype=torch.int64, device=device),
            ))

        return indices


class RTDETRDepthCriterion(nn.Module):
    """Joint RT-DETR + Monocular Metric Depth Multi-Task Loss."""

    def __init__(
        self,
        num_classes: int = 80,
        max_depth_m: float = 10.0,
        matcher_cls: float = 2.0,
        matcher_bbox: float = 5.0,
        matcher_giou: float = 2.0,
        matcher_depth: float = 1.5,
        weight_vfl: float = 1.5,
        weight_bbox: float = 5.0,
        weight_giou: float = 2.0,
        weight_obj_depth: float = 2.5,
        weight_dense_depth: float = 2.0,
        weight_mask: float = 2.0,
        aux_weight: float = 0.5,
        vfl_alpha: float = 0.75,
        vfl_gamma: float = 2.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.max_depth_m = max_depth_m
        self.matcher = HungarianMatcher(
            cost_class=matcher_cls,
            cost_bbox=matcher_bbox,
            cost_giou=matcher_giou,
            cost_depth=matcher_depth,
        )
        self.weight_vfl = weight_vfl
        self.weight_bbox = weight_bbox
        self.weight_giou = weight_giou
        self.weight_obj_depth = weight_obj_depth
        self.weight_dense_depth = weight_dense_depth
        self.weight_mask = weight_mask
        self.aux_weight = aux_weight
        self.vfl_alpha = vfl_alpha
        self.vfl_gamma = vfl_gamma

    @staticmethod
    def _get_src_perm_idx(indices: List[Tuple[torch.Tensor, torch.Tensor]]):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _loss_det_layer(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        num_boxes: float,
    ) -> Dict[str, torch.Tensor]:
        device = outputs["pred_logits"].device
        indices = self.matcher(outputs, targets)
        idx = self._get_src_perm_idx(indices)

        # Matched predictions and targets
        src_boxes = outputs["pred_boxes"][idx]  # [M, 4]
        tgt_boxes = torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, indices)], dim=0)

        if src_boxes.numel() > 0:
            loss_l1 = F.l1_loss(src_boxes, tgt_boxes, reduction="sum") / num_boxes
            giou_mat = generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes))
            diag_giou = torch.diag(giou_mat)
            loss_giou = (1.0 - diag_giou).sum() / num_boxes
            ious = torch.diag(box_iou_matrix(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes))[0]).detach()
        else:
            loss_l1 = outputs["pred_boxes"].sum() * 0.0
            loss_giou = outputs["pred_boxes"].sum() * 0.0
            ious = torch.empty(0, device=device)

        # IoU-aware Varifocal Loss (RT-DETR VFL)
        src_logits = outputs["pred_logits"]  # [B, Q, C]
        target_score = torch.zeros_like(src_logits)
        target_classes_o = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)], dim=0)
        if target_classes_o.numel() > 0:
            target_score[idx[0], idx[1], target_classes_o] = ious.clamp(min=0.0, max=1.0).to(target_score.dtype)

        pred_prob = src_logits.sigmoid().detach()
        weight = self.vfl_alpha * pred_prob.pow(self.vfl_gamma) * (1.0 - (target_score > 0).float()) + target_score
        bce = F.binary_cross_entropy_with_logits(src_logits, target_score, reduction="none")
        loss_vfl = (bce * weight).sum() / num_boxes

        # MonoDETR Laplacian Uncertainty Loss on per-query depth
        src_depth = outputs["pred_depth"][idx]  # [M, 2]: (z_norm, log_sigma)
        tgt_depth = torch.cat([t["obj_depths"][j] for t, (_, j) in zip(targets, indices)], dim=0)
        tgt_valid = torch.cat([t["obj_depth_valid"][j] for t, (_, j) in zip(targets, indices)], dim=0)

        if tgt_valid.any():
            z_pred = src_depth[tgt_valid, 0]
            log_sigma = src_depth[tgt_valid, 1]
            z_gt = tgt_depth[tgt_valid]
            # Laplacian negative log-likelihood in normalized depth space + pure L1 anchor
            lap_loss = 1.41421356 * torch.exp(-log_sigma) * torch.abs(z_pred - z_gt) + log_sigma
            # Shift by +3.0 so loss stays non-negative (since log_sigma >= -3)
            loss_obj_depth = (lap_loss.mean() + 3.0) * 0.25 + F.smooth_l1_loss(z_pred, z_gt, beta=0.05)
        else:
            loss_obj_depth = outputs["pred_depth"].sum() * 0.0

        # Mask-RT-DETR prototype instance shape mask loss (BCE + Soft Dice)
        loss_mask = outputs["pred_boxes"].sum() * 0.0
        if "pred_mask_coeffs" in outputs and outputs.get("_mask_protos") is not None:
            protos = outputs["_mask_protos"]  # [B, P, Hm, Wm]
            mask_losses = []
            for b, (src_i, tgt_j) in enumerate(indices):
                if src_i.numel() == 0 or "obj_masks" not in targets[b]:
                    continue
                m_valid = targets[b].get("obj_mask_valid")
                if m_valid is not None:
                    keep_m = m_valid[tgt_j]
                    if not keep_m.any():
                        continue
                    src_i = src_i[keep_m]
                    tgt_j = tgt_j[keep_m]
                coeffs = outputs["pred_mask_coeffs"][b, src_i]      # [K, P]
                gt_m = targets[b]["obj_masks"][tgt_j].float()       # [K, Hm, Wm]
                pred_m_logits = torch.einsum("kp,phw->khw", coeffs, protos[b])
                bce_m = F.binary_cross_entropy_with_logits(pred_m_logits, gt_m)
                pred_m_prob = pred_m_logits.sigmoid()
                inter = (pred_m_prob * gt_m).sum(dim=(1, 2))
                denom = pred_m_prob.sum(dim=(1, 2)) + gt_m.sum(dim=(1, 2)) + 1e-5
                dice_m = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
                mask_losses.append(bce_m + dice_m)
            if mask_losses:
                loss_mask = torch.stack(mask_losses).mean()

        return {
            "loss_vfl": loss_vfl,
            "loss_bbox": loss_l1,
            "loss_giou": loss_giou,
            "loss_obj_depth": loss_obj_depth,
            "loss_mask": loss_mask,
        }

    def _loss_dense_depth(
        self,
        pred_depth_map: torch.Tensor,
        gt_depth_map: torch.Tensor,
        gt_depth_mask: torch.Tensor,
    ) -> torch.Tensor:
        """SI-Log + Metric L1 + Edge-Aware Gradient Loss on dense depth [B, 1, Hd, Wd]."""
        if gt_depth_map.shape[-2:] != pred_depth_map.shape[-2:]:
            gt_depth_map = F.interpolate(gt_depth_map, size=pred_depth_map.shape[-2:], mode="bilinear", align_corners=False)
            gt_depth_mask = F.interpolate(gt_depth_mask.float(), size=pred_depth_map.shape[-2:], mode="nearest") > 0.5

        valid = gt_depth_mask & (gt_depth_map > 1e-3)
        if not valid.any():
            return pred_depth_map.sum() * 0.0

        p = pred_depth_map.clamp(min=1e-3, max=1.0)
        g = gt_depth_map.clamp(min=1e-3, max=1.0)

        # Metric L1 loss
        l1 = F.l1_loss(p[valid], g[valid])

        # Scale-Invariant Log (SI-Log) loss (Eigen et al.)
        diff_log = torch.log(p[valid]) - torch.log(g[valid])
        silog = torch.sqrt((diff_log ** 2).mean() - 0.85 * (diff_log.mean() ** 2) + 1e-6)

        # Edge-aware spatial gradient loss (sharp object edges for grasping!)
        dx_p = torch.abs(p[:, :, :, :-1] - p[:, :, :, 1:])
        dx_g = torch.abs(g[:, :, :, :-1] - g[:, :, :, 1:])
        vx = valid[:, :, :, :-1] & valid[:, :, :, 1:]

        dy_p = torch.abs(p[:, :, :-1, :] - p[:, :, 1:, :])
        dy_g = torch.abs(g[:, :, :-1, :] - g[:, :, 1:, :])
        vy = valid[:, :, :-1, :] & valid[:, :, 1:, :]

        grad_loss = 0.0
        if vx.any():
            grad_loss = grad_loss + F.l1_loss(dx_p[vx], dx_g[vx])
        if vy.any():
            grad_loss = grad_loss + F.l1_loss(dy_p[vy], dy_g[vy])

        return l1 + 0.5 * silog + 0.5 * grad_loss

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        gt_depth_maps: torch.Tensor,
        gt_depth_masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        num_boxes = float(max(1, sum(len(t["labels"]) for t in targets)))

        protos = outputs.get("mask_protos")
        main_in = dict(outputs)
        main_in["_mask_protos"] = protos
        main_losses = self._loss_det_layer(main_in, targets, num_boxes)
        dense_depth_loss = self._loss_dense_depth(outputs["depth_map"], gt_depth_maps, gt_depth_masks)

        total = (
            self.weight_vfl * main_losses["loss_vfl"]
            + self.weight_bbox * main_losses["loss_bbox"]
            + self.weight_giou * main_losses["loss_giou"]
            + self.weight_obj_depth * main_losses["loss_obj_depth"]
            + self.weight_mask * main_losses["loss_mask"]
            + self.weight_dense_depth * dense_depth_loss
        )

        aux_total = total.new_tensor(0.0)
        for aux_out in outputs.get("aux_outputs", []):
            aux_in = dict(aux_out)
            aux_in["_mask_protos"] = protos
            aux_l = self._loss_det_layer(aux_in, targets, num_boxes)
            aux_total = aux_total + (
                self.weight_vfl * aux_l["loss_vfl"]
                + self.weight_bbox * aux_l["loss_bbox"]
                + self.weight_giou * aux_l["loss_giou"]
                + self.weight_obj_depth * aux_l["loss_obj_depth"]
                + self.weight_mask * aux_l["loss_mask"]
            )

        if outputs.get("aux_outputs"):
            total = total + self.aux_weight * (aux_total / len(outputs["aux_outputs"]))

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_vfl": float(main_losses["loss_vfl"].detach().item()),
            "loss_bbox": float(main_losses["loss_bbox"].detach().item()),
            "loss_giou": float(main_losses["loss_giou"].detach().item()),
            "loss_obj_depth": float(main_losses["loss_obj_depth"].detach().item()),
            "loss_mask": float(main_losses["loss_mask"].detach().item()),
            "loss_dense_depth": float(dense_depth_loss.detach().item()),
        }
        return total, metrics
