"""
model.py — Unconstrained Latent Auto-Encoder Transformer for Video Perception.

Designed without STM32N6 hardware constraints to preserve rich latent memory
[B, D, H5, W5] and focus learning on motion continuity across frames (e.g.
staircase gestures, left/right/both arms, jumps) using 3D ray-traced RGB+Depth.

Architecture:
  1. Shared CNN Encoder (reuses N6Backbone from training.rtdetr_n6.model)
     producing multi-scale maps S3 (H/8), S4 (H/16), S5 (H/32) across T frames.
  2. Latent Memory + Spatio-Temporal Auto-Encoder Transformer:
     - Projects S5 -> D-dim tokens with:
         * 2D sinusoidal positional encoding
         * continuous real Δt embedding
         * frame identity embedding
         * validity mask
     - Applies spatio-temporal self-attention with optional token/tube masking
       during MAE pre-training.
     - Updates recurrent latent memory without passing back through pixels:
         mem_t = g_t * mem_{t-1} + (1 - g_t) * z_t
  3. Decoupled Heads:
     - Task head (priority): keypoints (shoulders, elbows, wrists L/R), gesture
       logits (idle / left / right / both), and continuous count prediction.
     - Auxiliary AE head (train / debug): dense metric depth map (64x64 for 256 input)
       reusing DepthGuidedHead.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.rtdetr_n6.model import (
    DepthGuidedHead,
    N6Backbone,
    build_2d_sincos_pos_embed,
    conv_bn_act,
)


class TimeDeltaEmbedding(nn.Module):
    """Continuous sinusoidal + MLP embedding for real inter-frame Δt (seconds)."""

    def __init__(self, d_model: int, num_freqs: int = 16, max_period: float = 10.0):
        super().__init__()
        self.num_freqs = num_freqs
        freqs = torch.exp(
            torch.linspace(0.0, -math.log(max_period), num_freqs)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(num_freqs * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            delta_t: [B, T] real Δt values in seconds.
        Returns:
            emb: [B, T, d_model]
        """
        args = delta_t.unsqueeze(-1).float() * self.freqs * (2.0 * math.pi)
        sincos = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(sincos)


class RecurrentLatentGate(nn.Module):
    """
    Learned GRU/EMA-style spatial latent memory update:
        gate = sigmoid(Conv([mem_{t-1}, z_t]))
        mem_t = gate * mem_{t-1} + (1 - gate) * z_t

    Optionally applies random drop-memory and additive Gaussian noise during
    multi-step rollout training to prevent drift and force recovery.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Conv2d(d_model * 2, d_model, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(num_groups=min(8, d_model), num_channels=d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        # Mild refinement after gating (stays strictly in latent space)
        self.refine = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, d_model), num_channels=d_model),
            nn.GELU(),
        )

    def forward(
        self,
        mem_prev: Optional[torch.Tensor],
        z_t: torch.Tensor,
        drop_memory_prob: float = 0.0,
        mem_noise_std: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if mem_prev is None:
            return z_t, torch.zeros_like(z_t)

        if self.training and drop_memory_prob > 0.0:
            bsz = z_t.shape[0]
            keep = (torch.rand(bsz, 1, 1, 1, device=z_t.device) >= drop_memory_prob).to(z_t.dtype)
            mem_prev = mem_prev * keep

        if self.training and mem_noise_std > 0.0:
            mem_prev = mem_prev + torch.randn_like(mem_prev) * mem_noise_std

        gate = self.gate_net(torch.cat([mem_prev, z_t], dim=1))
        mem_t = gate * mem_prev + (1.0 - gate) * z_t
        mem_t = mem_t + 0.1 * self.refine(mem_t)
        return mem_t, gate


class TaskDecoupledHead(nn.Module):
    """
    Priority task head for staircase human motion analysis:
      - Keypoint heatmaps & soft-argmax normalized (x, y) coords
        (default 6 joints: L/R shoulder, L/R elbow, L/R wrist)
      - Gesture classification (default 4: idle, left_arm, right_arm, both_arms)
      - Continuous repetition / step count regression
    """

    def __init__(
        self,
        d_model: int,
        num_keypoints: int = 6,
        num_gestures: int = 4,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.num_gestures = num_gestures

        mid = max(64, d_model // 2)
        self.fuse_s3 = nn.Sequential(
            conv_bn_act(d_model, mid, k=3, s=1, act=True),
            conv_bn_act(mid, mid, k=3, s=1, act=True),
        )
        self.kp_conv = nn.Sequential(
            conv_bn_act(mid + d_model, mid, k=3, s=1, act=True),
            nn.Conv2d(mid, num_keypoints, kernel_size=1),
        )

        self.global_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
        )
        self.gesture_head = nn.Linear(d_model // 2, num_gestures)
        self.count_head = nn.Linear(d_model // 2, 1)

    @staticmethod
    def _soft_argmax_2d(heatmaps: torch.Tensor) -> torch.Tensor:
        """heatmaps [B, K, H, W] -> normalized coords [B, K, 2] in [0, 1]."""
        bsz, k, h, w = heatmaps.shape
        probs = F.softmax(heatmaps.flatten(2), dim=-1).view(bsz, k, h, w)
        ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=heatmaps.device, dtype=heatmaps.dtype)
        xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=heatmaps.device, dtype=heatmaps.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        exp_x = (probs * grid_x).sum(dim=(2, 3))
        exp_y = (probs * grid_y).sum(dim=(2, 3))
        return torch.stack([exp_x, exp_y], dim=-1)

    def forward(self, f3: torch.Tensor, mem_t: torch.Tensor) -> Dict[str, torch.Tensor]:
        mem_up = F.interpolate(mem_t, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        kp_feat = torch.cat([self.fuse_s3(f3), mem_up], dim=1)
        kp_heatmaps = self.kp_conv(kp_feat)
        kp_coords = self._soft_argmax_2d(kp_heatmaps)

        mem_avg = mem_t.mean(dim=(2, 3))
        mem_max = mem_t.amax(dim=(2, 3))
        g_feat = self.global_mlp(torch.cat([mem_avg, mem_max], dim=1))
        gesture_logits = self.gesture_head(g_feat)
        count_pred = F.softplus(self.count_head(g_feat))

        return {
            "kp_heatmaps": kp_heatmaps,
            "kp_coords": kp_coords,
            "gesture_logits": gesture_logits,
            "count_pred": count_pred,
        }


class DetectionDepthUncertaintyHead(nn.Module):
    """
    Automatic Object Detection + Metric Depth + Statistical Uncertainty + Occlusion
    head driven by learned object queries cross-attending to recurrent latent memory `mem_t`.

    Outputs:
      - det_logits: [B, Q, num_det_classes + 1] (last index = no-object / background)
      - det_boxes:  [B, Q, 4] normalized (cx, cy, w, h) in (0, 1)
      - det_depth:  [B, Q, 2] (depth_norm in (0, 1), log_sigma in [-4, 2])
      - det_occ:    [B, Q, 1] predicted occlusion ratio in (0, 1)
    """

    def __init__(
        self,
        d_model: int,
        num_queries: int = 16,
        num_det_classes: int = 3,
        num_heads: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.num_det_classes = num_det_classes
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.query_pos = nn.Embedding(num_queries, d_model)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.cls_head = nn.Linear(d_model, num_det_classes + 1)
        self.box_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 4),
        )
        self.depth_unc_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )
        self.occ_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, mem_t: torch.Tensor, pos_2d: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            mem_t:  [B, D, H5, W5] recurrent latent spatial memory
            pos_2d: [1, D, H5, W5] 2D sinusoidal positional encoding
        """
        bsz = mem_t.shape[0]
        mem_tok = (mem_t + pos_2d.to(mem_t.dtype)).flatten(2).transpose(1, 2)  # [B, N_s, D]
        q_idx = torch.arange(self.num_queries, device=mem_t.device)
        q = (self.query_embed(q_idx) + self.query_pos(q_idx)).unsqueeze(0).expand(bsz, -1, -1)

        out = self.norm(self.decoder(tgt=q, memory=mem_tok))
        det_logits = self.cls_head(out)
        det_boxes = torch.sigmoid(self.box_head(out))
        du = self.depth_unc_head(out)
        det_depth_z = torch.sigmoid(du[..., 0:1])
        det_depth_log_sigma = torch.clamp(du[..., 1:2], min=-4.0, max=2.0)
        det_depth = torch.cat([det_depth_z, det_depth_log_sigma], dim=-1)
        det_occ = torch.sigmoid(self.occ_head(out))

        return {
            "det_logits": det_logits,
            "det_boxes": det_boxes,
            "det_depth": det_depth,
            "det_occ": det_occ,
        }


class LatentAutoEncoderTransformer(nn.Module):
    """
    Shared N6Backbone + Spatio-Temporal Auto-Encoder Transformer + Recurrent
    Latent Memory Gate + Decoupled Task & Metric Depth Heads.
    """

    VARIANTS = {
        "nano": {"channels": (32, 64, 128, 192), "depths": (1, 2, 3, 2), "d_model": 128},
        "small": {"channels": (48, 96, 160, 256), "depths": (1, 2, 4, 2), "d_model": 192},
        "base": {"channels": (64, 128, 224, 320), "depths": (2, 3, 5, 3), "d_model": 256},
    }

    def __init__(
        self,
        variant: str = "small",
        img_size: int = 256,
        max_frames: int = 16,
        num_layers: int = 4,
        dec_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        num_keypoints: int = 6,
        num_gestures: int = 4,
        num_det_queries: int = 16,
        num_det_classes: int = 3,
        max_depth_m: float = 10.0,
        use_ema_target: bool = True,
    ):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Choose from {list(self.VARIANTS)}")
        assert img_size % 32 == 0, "img_size must be divisible by 32"

        cfg = self.VARIANTS[variant]
        self.variant = variant
        self.img_size = img_size
        self.s5_hw = img_size // 32
        self.num_spatial = self.s5_hw * self.s5_hw
        self.max_frames = max_frames
        self.d_model = cfg["d_model"]
        self.dec_layers = dec_layers
        self.num_det_queries = num_det_queries
        self.num_det_classes = num_det_classes
        self.max_depth_m = max_depth_m
        self.use_ema_target = use_ema_target

        # 1. Shared CNN Encoder
        self.backbone = N6Backbone(cfg["channels"], cfg["depths"])
        c3, c4, c5 = self.backbone.out_channels
        self.proj3 = conv_bn_act(c3, self.d_model, k=1, s=1, p=0, act=True)
        self.proj4 = conv_bn_act(c4, self.d_model, k=1, s=1, p=0, act=True)
        self.proj5 = nn.Conv2d(c5, self.d_model, kernel_size=1)
        self.proj5_norm = nn.LayerNorm(self.d_model)

        # Encoder spatio-temporal encodings: 2D position + temporal index (frame_id) + real Δt
        self.register_buffer(
            "pos_2d", build_2d_sincos_pos_embed(self.s5_hw, self.s5_hw, self.d_model)
        )
        self.dt_embed = TimeDeltaEmbedding(self.d_model)
        self.frame_id_embed = nn.Embedding(max_frames, self.d_model)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        nn.init.normal_(self.mask_token, std=0.02)

        # Decoder spatio-temporal encodings: dedicated 2D position + temporal index + Δt
        self.register_buffer(
            "dec_pos_2d", build_2d_sincos_pos_embed(self.s5_hw, self.s5_hw, self.d_model)
        )
        self.dec_dt_embed = TimeDeltaEmbedding(self.d_model)
        self.dec_frame_id_embed = nn.Embedding(max_frames, self.d_model)
        self.dec_mask_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        nn.init.normal_(self.dec_mask_token, std=0.02)
        self.enc_to_dec = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
        )

        # 2. Spatio-temporal Auto-Encoder Transformer (Encoder + Decoder)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=int(self.d_model * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=int(self.d_model * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=dec_layers
        )

        self.latent_recon_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
        )

        # Recurrent latent memory gate (GRU/EMA-style)
        self.memory_gate = RecurrentLatentGate(self.d_model)

        # 3. Decoupled heads
        self.task_head = TaskDecoupledHead(
            d_model=self.d_model,
            num_keypoints=num_keypoints,
            num_gestures=num_gestures,
        )
        self.det_head = DetectionDepthUncertaintyHead(
            d_model=self.d_model,
            num_queries=num_det_queries,
            num_det_classes=num_det_classes,
            num_heads=min(4, num_heads),
            num_layers=2,
        )
        self.depth_head = DepthGuidedHead(self.d_model)
        # Pixel-wise heteroscedastic depth uncertainty head (log sigma at 64x64)
        self.depth_sigma_head = nn.Sequential(
            conv_bn_act(self.d_model, max(32, self.d_model // 2), k=3, s=1, act=True),
            nn.Conv2d(max(32, self.d_model // 2), 1, kernel_size=1),
        )

        # Optional EMA target encoder for collapse-free masked latent targets
        if self.use_ema_target:
            self.ema_backbone = copy.deepcopy(self.backbone)
            self.ema_proj5 = copy.deepcopy(self.proj5)
            self.ema_proj5_norm = copy.deepcopy(self.proj5_norm)
            for p in (
                list(self.ema_backbone.parameters())
                + list(self.ema_proj5.parameters())
                + list(self.ema_proj5_norm.parameters())
            ):
                p.requires_grad_(False)
        else:
            self.ema_backbone = None
            self.ema_proj5 = None
            self.ema_proj5_norm = None

    @torch.no_grad()
    def update_ema_target(self, momentum: float = 0.996) -> None:
        if not self.use_ema_target:
            return
        pairs = [
            (self.backbone, self.ema_backbone),
            (self.proj5, self.ema_proj5),
            (self.proj5_norm, self.ema_proj5_norm),
        ]
        for online, target in pairs:
            for p_o, p_t in zip(online.parameters(), target.parameters()):
                p_t.data.mul_(momentum).add_(p_o.data, alpha=1.0 - momentum)

    def _encode_frames(
        self, frames: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode [B, T, 3, H, W] -> S3/S4/S5 projected maps with frame dim restored."""
        bsz, t_steps, c, h, w = frames.shape
        flat = frames.reshape(bsz * t_steps, c, h, w)
        s3, s4, s5 = self.backbone(flat)
        p3 = self.proj3(s3).view(bsz, t_steps, self.d_model, *s3.shape[-2:])
        p4 = self.proj4(s4).view(bsz, t_steps, self.d_model, *s4.shape[-2:])
        p5 = self.proj5(s5).view(bsz, t_steps, self.d_model, *s5.shape[-2:])
        return p3, p4, p5

    @torch.no_grad()
    def _encode_ema_targets(self, frames: torch.Tensor) -> torch.Tensor:
        """Compute stop-grad target tokens [B, T, H5*W5, D] for MAE latent loss."""
        if not self.use_ema_target:
            _, _, p5 = self._encode_frames(frames)
            tokens = p5.flatten(3).transpose(2, 3)  # [B, T, N_s, D]
            return self.proj5_norm(tokens)
        bsz, t_steps, c, h, w = frames.shape
        flat = frames.reshape(bsz * t_steps, c, h, w)
        _, _, s5 = self.ema_backbone(flat)
        p5 = self.ema_proj5(s5).view(bsz, t_steps, self.d_model, *s5.shape[-2:])
        tokens = p5.flatten(3).transpose(2, 3)
        return self.ema_proj5_norm(tokens)

    def _build_token_mask(
        self,
        bsz: int,
        t_steps: int,
        h5: int,
        w5: int,
        mask_ratio: float,
        tube_mask_prob: float,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Return boolean mask [B, T, H5*W5] where True = masked token.
        Mixes spatial tube masking (anti-static-background copying!) and
        random spatio-temporal masking.
        """
        n_s = h5 * w5
        if mask_ratio <= 0.0:
            return torch.zeros(bsz, t_steps, n_s, dtype=torch.bool, device=device)

        mask = torch.zeros(bsz, t_steps, n_s, dtype=torch.bool, device=device)
        k_mask = max(1, int(round(n_s * mask_ratio)))
        for b in range(bsz):
            if torch.rand(1).item() < tube_mask_prob:
                idx = torch.randperm(n_s, device=device)[:k_mask]
                mask[b, :, idx] = True
            else:
                total = t_steps * n_s
                k_total = max(1, int(round(total * mask_ratio)))
                idx = torch.randperm(total, device=device)[:k_total]
                mask[b].view(-1)[idx] = True
        return mask

    def _build_spatiotemporal_emb(
        self,
        bsz: int,
        t_steps: int,
        n_s: int,
        delta_t: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
        for_decoder: bool = False,
    ) -> torch.Tensor:
        """Build [B, T, N_s, D] = 2D position + temporal index + real Δt embedding."""
        if delta_t is None:
            delta_t = torch.full((bsz, t_steps), 1.0 / 30.0, device=device, dtype=dtype)
        dt_emb_mod = self.dec_dt_embed if for_decoder else self.dt_embed
        fid_emb_mod = self.dec_frame_id_embed if for_decoder else self.frame_id_embed
        pos_buf = self.dec_pos_2d if for_decoder else self.pos_2d

        dt_emb = dt_emb_mod(delta_t).unsqueeze(2).to(dtype)  # [B, T, 1, D]
        frame_ids = torch.arange(t_steps, device=device) % self.max_frames
        fid_emb = fid_emb_mod(frame_ids).view(1, t_steps, 1, self.d_model).to(dtype)
        pos_2d = pos_buf.flatten(2).transpose(1, 2).view(1, 1, n_s, self.d_model).to(dtype)
        return pos_2d + dt_emb + fid_emb

    def _tokenize(
        self,
        p5: torch.Tensor,
        delta_t: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor],
        token_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            p5: [B, T, D, H5, W5]
            delta_t: [B, T] real Δt (seconds)
            valid_mask: [B, T] bool, True = valid frame
            token_mask: [B, T, N_s] bool, True = masked token for MAE
        Returns:
            tokens_in: [B, T*N_s, D] (content + 2D pos + frame index + Δt)
            tokens_clean: [B, T*N_s, D] (pre-masking, normalized)
            key_padding_mask: [B, T*N_s] bool (True = ignore) or None
        """
        bsz, t_steps, d, h5, w5 = p5.shape
        n_s = h5 * w5

        st_emb = self._build_spatiotemporal_emb(
            bsz, t_steps, n_s, delta_t, p5.device, p5.dtype, for_decoder=False
        )
        tokens_clean = self.proj5_norm(p5.flatten(3).transpose(2, 3))  # [B, T, N_s, D]
        tokens = tokens_clean + st_emb

        if token_mask is not None and token_mask.any():
            m_tok = self.mask_token.unsqueeze(0).to(tokens.dtype)
            tokens = torch.where(token_mask.unsqueeze(-1), m_tok + st_emb, tokens)

        tokens_in = tokens.reshape(bsz, t_steps * n_s, d)
        key_padding_mask = None
        if valid_mask is not None:
            # Ensure at least one valid frame per batch item so attention never NaNs
            pad_frames = ~valid_mask.bool()
            all_pad = pad_frames.all(dim=1)
            if all_pad.any():
                pad_frames = pad_frames.clone()
                pad_frames[all_pad, -1] = False
            key_padding_mask = pad_frames.unsqueeze(-1).expand(bsz, t_steps, n_s).reshape(bsz, t_steps * n_s)

        return tokens_in, tokens_clean.reshape(bsz, t_steps * n_s, d), key_padding_mask

    def forward(
        self,
        frames: torch.Tensor,
        delta_t: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        mem_prev: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.0,
        tube_mask_prob: float = 0.5,
        drop_memory_prob: float = 0.0,
        mem_noise_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass over a history window of T frames [B, T, 3, H, W].
        Uses a full Spatio-Temporal Transformer Encoder-Decoder where BOTH
        encoder and decoder tokens carry 2D position + temporal index + real Δt.
        """
        bsz, t_steps, _, h, w = frames.shape
        p3, p4, p5 = self._encode_frames(frames)
        _, _, _, h5, w5 = p5.shape
        n_s = h5 * w5

        token_mask = self._build_token_mask(
            bsz, t_steps, h5, w5, mask_ratio, tube_mask_prob, frames.device
        )
        tokens_in, _, key_padding_mask = self._tokenize(
            p5, delta_t=delta_t, valid_mask=valid_mask, token_mask=token_mask
        )

        # Transformer Encoder
        enc_mem = self.transformer_encoder(tokens_in, src_key_padding_mask=key_padding_mask)
        encoded_seq = enc_mem.view(bsz, t_steps, n_s, self.d_model)

        # Transformer Decoder (with explicit 2D pos + temporal index + Δt in every token)
        dec_st_emb = self._build_spatiotemporal_emb(
            bsz, t_steps, n_s, delta_t, frames.device, enc_mem.dtype, for_decoder=True
        )
        dec_content = self.enc_to_dec(encoded_seq)
        if token_mask is not None and token_mask.any():
            dec_m_tok = self.dec_mask_token.unsqueeze(0).to(dec_content.dtype)
            dec_content = torch.where(token_mask.unsqueeze(-1), dec_m_tok, dec_content)
        dec_in = (dec_content + dec_st_emb).reshape(bsz, t_steps * n_s, self.d_model)

        decoded = self.transformer_decoder(
            tgt=dec_in,
            memory=enc_mem,
            tgt_key_padding_mask=key_padding_mask,
            memory_key_padding_mask=key_padding_mask,
        )
        decoded_seq = decoded.view(bsz, t_steps, n_s, self.d_model)

        # Current latent map z_t from last decoded frame tokens
        z_t = decoded_seq[:, -1].transpose(1, 2).reshape(bsz, self.d_model, h5, w5)
        mem_t, gate = self.memory_gate(
            mem_prev,
            z_t,
            drop_memory_prob=drop_memory_prob,
            mem_noise_std=mem_noise_std,
        )

        # Decoupled heads on latest frame features + updated memory
        f3_last = p3[:, -1]
        f4_last = p4[:, -1]
        task_out = self.task_head(f3_last, mem_t)
        det_out = self.det_head(mem_t, self.pos_2d)
        depth_map, depth_feat_s5 = self.depth_head(f3_last, f4_last, mem_t)
        depth_log_sigma = torch.clamp(
            F.interpolate(
                self.depth_sigma_head(depth_feat_s5),
                size=depth_map.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ),
            min=-4.0,
            max=2.0,
        )

        out: Dict[str, torch.Tensor] = {
            "z_t": z_t,
            "mem_t": mem_t,
            "gate": gate,
            "depth_map": depth_map,
            "depth_log_sigma": depth_log_sigma,
            "encoded_seq": encoded_seq,
            "decoded_seq": decoded_seq,
            "token_mask": token_mask,
            **task_out,
            **det_out,
        }

        if mask_ratio > 0.0:
            recon_tokens = self.latent_recon_head(decoded_seq)  # [B, T, N_s, D]
            target_tokens = self._encode_ema_targets(frames)    # [B, T, N_s, D]
            out["recon_tokens"] = recon_tokens
            out["target_tokens"] = target_tokens

        return out

    def forward_rollout(
        self,
        clip: torch.Tensor,
        delta_t: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        window_size: int = 4,
        drop_memory_prob: float = 0.1,
        mem_noise_std: float = 0.02,
    ) -> Dict[str, torch.Tensor]:
        """
        Multi-step rollout (anti-drift, Pass 2):
        Unrolls recurrent memory mem_t over K = T steps using sliding history.
        """
        bsz, t_steps = clip.shape[:2]
        mem = None
        zs, mems, depths, gates = [], [], [], []
        kp_coords_seq, gesture_seq, count_seq = [], [], []

        for t in range(t_steps):
            start = max(0, t - window_size + 1)
            sub_frames = clip[:, start : t + 1]
            sub_dt = delta_t[:, start : t + 1] if delta_t is not None else None
            sub_valid = valid_mask[:, start : t + 1] if valid_mask is not None else None

            step_out = self.forward(
                sub_frames,
                delta_t=sub_dt,
                valid_mask=sub_valid,
                mem_prev=mem,
                mask_ratio=0.0,
                drop_memory_prob=drop_memory_prob,
                mem_noise_std=mem_noise_std,
            )
            mem = step_out["mem_t"]
            zs.append(step_out["z_t"])
            mems.append(mem)
            depths.append(step_out["depth_map"])
            gates.append(step_out["gate"])
            kp_coords_seq.append(step_out["kp_coords"])
            gesture_seq.append(step_out["gesture_logits"])
            count_seq.append(step_out["count_pred"])

        return {
            "z_seq": torch.stack(zs, dim=1),
            "mem_seq": torch.stack(mems, dim=1),
            "depth_seq": torch.stack(depths, dim=1),
            "gate_seq": torch.stack(gates, dim=1),
            "kp_coords_seq": torch.stack(kp_coords_seq, dim=1),
            "gesture_logits_seq": torch.stack(gesture_seq, dim=1),
            "count_pred_seq": torch.stack(count_seq, dim=1),
        }
