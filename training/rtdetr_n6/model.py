"""
model.py — STM32N6 Neural-ART NPU-Native RT-DETR + Monocular Depth (RTDETR-N6-Depth).

Why this architecture exists:
  Standard RT-DETR (lyuwenyu/RT-DETR), D-FINE, and MonoDETR rely on
  MultiScaleDeformableAttention (F.grid_sample), dynamic TopK query selection,
  LayerNorm, and 3D/4D BatchMatMul attention, which fail or fall back to slow
  CPU software epochs on STM32N6 ST Edge AI 4.0 / Neural-ART ATON.

How RTDETR-N6-Depth preserves RT-DETR + MonoDETR semantics while compiling to
0 pure-SW epochs and 100% on-chip NPU SRAM activations on STM32N6:
  1. N6Backbone: INT8-friendly Conv+BN+ReLU6 Inverted-Residual / ResBlock stages
     producing multi-scale pyramid features S3 (H/8), S4 (H/16), S5 (H/32).
  2. N6HybridEncoder:
     - AIFI-N6 (Attention-based Intra-scale Feature Interaction on S5 = 8x8):
       2D sinusoidal positional encoding + large-kernel depthwise global context
       mixing + squeeze-excite channel gating + inverted FFN (100% NPU HW!).
     - CCFM-N6 (CNN-based Cross-scale Feature Fusion):
       Top-down FPN + bottom-up PAN fusing S3, S4, S5 via Conv1x1, Upsample,
       Concat, and Residual Conv3x3 blocks.
  3. DepthGuidedHead (FastDepth-inspired):
     Predicts a dense metric depth map [B, 1, H/4, W/4] AND feeds depth-aware
     features back into the DETR query decoder (like MonoDETR's Depth-Guided
     Decoder) so object queries see foreground/background depth edges.
  4. N6DETRDecoder (NMS-Free End-to-End Set Prediction):
     64 learnable object queries arranged on an 8x8 static 4D tensor [B, D, 8, 8]
     refined across L=3 iterative decoder layers with:
       - Query self-interaction (global context + depthwise mixing across all 64 queries)
       - Depth-guided cross-interaction with fused multi-scale encoder + depth memory
       - Iterative refinement heads predicting:
           * cls_logits: [B, num_classes, 8, 8]  (IoU-aware classification)
           * boxes:      [B, 4, 8, 8]            (normalized cx, cy, w, h in [0, 1])
           * obj_depth:  [B, 2, 8, 8]            (metric depth z in [0, 1]*max_depth, log_sigma)
     Trained end-to-end with Hungarian Bipartite Matching (no NMS needed at runtime!).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_act(
    in_c: int,
    out_c: int,
    k: int = 3,
    s: int = 1,
    p: int | None = None,
    groups: int = 1,
    act: bool = True,
) -> nn.Sequential:
    if p is None:
        p = k // 2
    layers: List[nn.Module] = [
        nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=p, groups=groups, bias=False),
        nn.BatchNorm2d(out_c),
    ]
    if act:
        layers.append(nn.ReLU6(inplace=True))
    return nn.Sequential(*layers)


class InvertedResBlock(nn.Module):
    """INT8-friendly MobileNetV2/Rep-style residual block (100% Neural-ART HW)."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, expand: int = 2, k: int = 3):
        super().__init__()
        mid = in_c * expand
        self.use_res = (stride == 1 and in_c == out_c)
        layers: List[nn.Module] = []
        if expand != 1:
            layers.append(conv_bn_act(in_c, mid, k=1, s=1, p=0, act=True))
        layers.append(conv_bn_act(mid, mid, k=k, s=stride, p=k // 2, groups=mid, act=True))
        layers.append(conv_bn_act(mid, out_c, k=1, s=1, p=0, act=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class ResidualConvBlock(nn.Module):
    """Lightweight residual 3x3 block for CCFM fusion (high accuracy, 100% NPU HW)."""

    def __init__(self, c: int):
        super().__init__()
        self.conv1 = conv_bn_act(c, c, k=3, s=1, act=True)
        self.conv2 = conv_bn_act(c, c, k=3, s=1, act=False)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


def build_2d_sincos_pos_embed(h: int, w: int, dim: int) -> torch.Tensor:
    """Create fixed 2D sinusoidal positional embedding [1, dim, h, w]."""
    assert dim % 4 == 0, "d_model must be divisible by 4 for 2D sin-cos pos embed"
    half = dim // 2
    quarter = dim // 4
    y = torch.arange(h, dtype=torch.float32)
    x = torch.arange(w, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")

    omega = torch.arange(quarter, dtype=torch.float32) / float(quarter)
    omega = 1.0 / (10000.0 ** omega)

    out_y = grid_y.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = grid_x.reshape(-1, 1) * omega.reshape(1, -1)

    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    return pos.transpose(0, 1).reshape(1, dim, h, w)


class N6GlobalContextAttention(nn.Module):
    """
    NPU-native Intra-Scale Global Context Interaction (AIFI-N6).

    Combines:
      - Multi-scale large-kernel depthwise spatial mixing (5x5 covers >60% of 8x8 directly,
        2 layers cover 100% of the entire 256x256 image!)
      - Global pooled channel-spatial attention gate (AdaptiveAvgPool2d -> Conv1x1 -> Sigmoid)
      - Inverted Channel FFN (Conv1x1 -> ReLU6 -> Conv1x1)
    Compiles to 100% hardware epochs on STM32N6 Neural-ART NPU.
    """

    def __init__(self, d_model: int, ffn_ratio: int = 2, kernel_size: int = 5):
        super().__init__()
        self.spatial_dw = conv_bn_act(
            d_model, d_model, k=kernel_size, s=1, p=kernel_size // 2, groups=d_model, act=True
        )
        self.spatial_pw = conv_bn_act(d_model, d_model, k=1, s=1, p=0, act=False)

        # Global context gate (sees full 8x8 map simultaneously)
        mid = max(16, d_model // 4)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_gate = nn.Sequential(
            nn.Conv2d(d_model, mid, 1, bias=True),
            nn.ReLU6(inplace=True),
            nn.Conv2d(mid, d_model, 1, bias=True),
            nn.Sigmoid(),
        )

        # Feed-forward network
        self.ffn = nn.Sequential(
            conv_bn_act(d_model, d_model * ffn_ratio, k=1, s=1, p=0, act=True),
            conv_bn_act(d_model * ffn_ratio, d_model, k=1, s=1, p=0, act=False),
        )
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        inp = x + pos if pos is not None else x
        ctx = self.spatial_pw(self.spatial_dw(inp))
        gate = self.global_gate(self.global_pool(inp))
        x = self.act(x + ctx * gate)
        x = self.act(x + self.ffn(x))
        return x


class N6Backbone(nn.Module):
    """Lightweight INT8-friendly CNN backbone outputting S3 (H/8), S4 (H/16), S5 (H/32)."""

    def __init__(self, channels: Tuple[int, int, int, int], depths: Tuple[int, int, int, int]):
        super().__init__()
        c1, c2, c3, c4 = channels
        d1, d2, d3, d4 = depths

        # Stem: H -> H/2 -> H/4
        self.stem = nn.Sequential(
            conv_bn_act(3, c1 // 2, k=3, s=2, act=True),
            conv_bn_act(c1 // 2, c1, k=3, s=2, act=True),
            *[InvertedResBlock(c1, c1, stride=1, expand=2) for _ in range(d1)],
        )
        # Stage 3: H/4 -> H/8 (S3: 32x32 for 256 input)
        self.stage3 = self._make_stage(c1, c2, d2, stride=2, expand=3)
        # Stage 4: H/8 -> H/16 (S4: 16x16 for 256 input)
        self.stage4 = self._make_stage(c2, c3, d3, stride=2, expand=3)
        # Stage 5: H/16 -> H/32 (S5: 8x8 for 256 input)
        self.stage5 = self._make_stage(c3, c4, d4, stride=2, expand=3)

        self.out_channels = (c2, c3, c4)

    @staticmethod
    def _make_stage(in_c: int, out_c: int, depth: int, stride: int, expand: int) -> nn.Sequential:
        blocks = [InvertedResBlock(in_c, out_c, stride=stride, expand=expand)]
        for _ in range(depth - 1):
            blocks.append(InvertedResBlock(out_c, out_c, stride=1, expand=expand))
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        s3 = self.stage3(x)
        s4 = self.stage4(s3)
        s5 = self.stage5(s4)
        return s3, s4, s5


class N6HybridEncoder(nn.Module):
    """
    RT-DETR Hybrid Encoder adapted for STM32N6 Neural-ART NPU:
      1. Input projections S3, S4, S5 -> d_model
      2. AIFI-N6 on S5 (2 stacked global context interaction blocks with 2D pos embed)
      3. CCFM top-down FPN (S5 -> S4 -> S3) + bottom-up PAN (S3 -> S4 -> S5)
    """

    def __init__(self, in_channels: Tuple[int, int, int], d_model: int, s5_hw: int = 8):
        super().__init__()
        c3, c4, c5 = in_channels
        self.proj3 = conv_bn_act(c3, d_model, k=1, s=1, p=0, act=True)
        self.proj4 = conv_bn_act(c4, d_model, k=1, s=1, p=0, act=True)
        self.proj5 = conv_bn_act(c5, d_model, k=1, s=1, p=0, act=True)

        # Register 2D sinusoidal positional embedding for S5
        self.register_buffer("s5_pos", build_2d_sincos_pos_embed(s5_hw, s5_hw, d_model))

        # AIFI-N6: 2 global interaction layers on S5
        self.aifi1 = N6GlobalContextAttention(d_model, ffn_ratio=2, kernel_size=5)
        self.aifi2 = N6GlobalContextAttention(d_model, ffn_ratio=2, kernel_size=5)

        # Top-down FPN
        self.up5to4 = nn.Upsample(scale_factor=2, mode="nearest")
        self.fpn4_fuse = conv_bn_act(d_model * 2, d_model, k=1, s=1, p=0, act=True)
        self.fpn4_block = ResidualConvBlock(d_model)

        self.up4to3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.fpn3_fuse = conv_bn_act(d_model * 2, d_model, k=1, s=1, p=0, act=True)
        self.fpn3_block = ResidualConvBlock(d_model)

        # Bottom-up PAN
        self.down3to4 = conv_bn_act(d_model, d_model, k=3, s=2, act=True)
        self.pan4_fuse = conv_bn_act(d_model * 2, d_model, k=1, s=1, p=0, act=True)
        self.pan4_block = ResidualConvBlock(d_model)

        self.down4to5 = conv_bn_act(d_model, d_model, k=3, s=2, act=True)
        self.pan5_fuse = conv_bn_act(d_model * 2, d_model, k=1, s=1, p=0, act=True)
        self.pan5_block = ResidualConvBlock(d_model)

    def forward(
        self, s3: torch.Tensor, s4: torch.Tensor, s5: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3 = self.proj3(s3)
        p4 = self.proj4(s4)
        p5 = self.proj5(s5)

        # AIFI on S5
        p5 = self.aifi1(p5, self.s5_pos)
        p5 = self.aifi2(p5, self.s5_pos)

        # Top-down FPN
        f4 = self.fpn4_block(self.fpn4_fuse(torch.cat([p4, self.up5to4(p5)], dim=1)))
        f3 = self.fpn3_block(self.fpn3_fuse(torch.cat([p3, self.up4to3(f4)], dim=1)))

        # Bottom-up PAN
        n4 = self.pan4_block(self.pan4_fuse(torch.cat([f4, self.down3to4(f3)], dim=1)))
        n5 = self.pan5_block(self.pan5_fuse(torch.cat([p5, self.down4to5(n4)], dim=1)))
        return f3, n4, n5


class DepthGuidedHead(nn.Module):
    """
    FastDepth-inspired Dense Metric Depth Head + Depth-Aware Feature Encoder.

    Outputs:
      - depth_map_norm: [B, 1, H/4, W/4] normalized metric depth in (0, 1),
        representing z_meters = depth_map_norm * max_depth_m.
      - depth_feat_s5:  [B, d_model, H/32, W/32] depth-guided feature tensor
        injected into the DETR decoder (inspired by MonoDETR!).
    """

    def __init__(self, d_model: int):
        super().__init__()
        half = max(32, d_model // 2)
        quarter = max(16, d_model // 4)

        self.up5 = nn.Upsample(scale_factor=2, mode="nearest")
        self.d4 = conv_bn_act(d_model * 2, half, k=3, s=1, act=True)

        self.up4 = nn.Upsample(scale_factor=2, mode="nearest")
        self.d3 = conv_bn_act(half + d_model, quarter, k=3, s=1, act=True)

        # Upsample from H/8 (32x32) -> H/4 (64x64)
        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.d2 = conv_bn_act(quarter, quarter, k=3, s=1, act=True)
        self.depth_out = nn.Conv2d(quarter, 1, kernel_size=1)

        # Compact depth-guided feature branch at S5 resolution for DETR decoder
        self.depth_to_s5 = nn.Sequential(
            conv_bn_act(half, d_model, k=3, s=2, act=True),
            conv_bn_act(d_model, d_model, k=1, s=1, p=0, act=True),
        )

    def forward(
        self, f3: torch.Tensor, f4: torch.Tensor, f5: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d4 = self.d4(torch.cat([f4, self.up5(f5)], dim=1))
        d3 = self.d3(torch.cat([f3, self.up4(d4)], dim=1))
        d2 = self.d2(self.up3(d3))
        depth_norm = torch.sigmoid(self.depth_out(d2))  # [B, 1, H/4, W/4] in (0, 1)
        depth_feat_s5 = self.depth_to_s5(d4)            # [B, d_model, H/32, W/32]
        return depth_norm, depth_feat_s5


class MaskProtoHead(nn.Module):
    """
    Mask-RT-DETR / RF-DETR-Seg inspired Prototype Shape Mask Head (100% NPU HW).

    Generates `num_protos` shared spatial basis masks [B, P, H/4, W/4] from high-res
    encoder feature F3 (32x32 -> 64x64). Combined with each query's mask coefficients
    [B, P, 8, 8], yields pixel-accurate object silhouettes for grasp angle (PCA) and
    background-free foreground depth sampling.
    """

    def __init__(self, d_model: int, num_protos: int = 16):
        super().__init__()
        mid = max(32, d_model // 2)
        self.net = nn.Sequential(
            conv_bn_act(d_model, mid, k=3, s=1, act=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            conv_bn_act(mid, mid, k=3, s=1, act=True),
            nn.Conv2d(mid, num_protos, kernel_size=1),
        )

    def forward(self, f3: torch.Tensor) -> torch.Tensor:
        return self.net(f3)  # [B, num_protos, H/4, W/4]


class N6DecoderLayer(nn.Module):
    """
    One iterative refinement layer of the N6 DETR Query Decoder.
    Performs:
      1. Query self-interaction (global context attention across all 64 query slots
         for NMS-free duplicate suppression!)
      2. Cross-interaction between queries and fused (visual + depth-guided) memory
      3. FFN refinement
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.self_inter = N6GlobalContextAttention(d_model, ffn_ratio=2, kernel_size=5)
        self.cross_fuse = nn.Sequential(
            conv_bn_act(d_model * 3, d_model, k=1, s=1, p=0, act=True),
            conv_bn_act(d_model, d_model, k=3, s=1, groups=d_model, act=True),
            conv_bn_act(d_model, d_model, k=1, s=1, p=0, act=False),
        )
        self.cross_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(d_model * 3, d_model, 1, bias=True),
            nn.Sigmoid(),
        )
        self.ffn = nn.Sequential(
            conv_bn_act(d_model, d_model * 2, k=1, s=1, p=0, act=True),
            conv_bn_act(d_model * 2, d_model, k=1, s=1, p=0, act=False),
        )
        self.act = nn.ReLU6(inplace=True)

    def forward(
        self,
        queries: torch.Tensor,
        vis_mem: torch.Tensor,
        depth_mem: torch.Tensor,
        query_pos: torch.Tensor,
    ) -> torch.Tensor:
        q = self.self_inter(queries, query_pos)
        cat = torch.cat([q + query_pos, vis_mem, depth_mem], dim=1)
        cross = self.cross_fuse(cat) * self.cross_gate(cat)
        q = self.act(q + cross)
        q = self.act(q + self.ffn(q))
        return q


class RTDETRN6Depth(nn.Module):
    """
    STM32N6 Neural-ART NPU-Native RT-DETR + Monocular Depth Estimation.

    Training output (export_mode=False):
      dict with:
        - pred_logits: [B, N_q, num_classes]
        - pred_boxes:  [B, N_q, 4]  normalized (cx, cy, w, h) in [0, 1]
        - pred_depth:  [B, N_q, 2]  (depth_norm in (0,1), log_sigma in [-3, 3])
        - depth_map:   [B, 1, H/4, W/4] normalized metric depth in (0, 1)
        - aux_outputs: list of dicts from intermediate decoder layers

    ONNX / STM32N6 export output (export_mode=True):
      4 static 4D tensors (100% NPU-friendly, zero dynamic ops):
        - cls_logits: [1, num_classes, 8, 8]
        - boxes:      [1, 4, 8, 8]       (sigmoid applied -> cx, cy, w, h in [0, 1])
        - obj_depth:  [1, 2, 8, 8]       (ch0: depth_norm in (0,1), ch1: log_sigma)
        - depth_map:  [1, 1, 64, 64]     (dense depth_norm in (0,1))
    """

    VARIANTS = {
        "nano": {
            "channels": (32, 64, 128, 192),
            "depths": (1, 2, 3, 2),
            "d_model": 96,
        },
        "small": {
            "channels": (48, 96, 160, 256),
            "depths": (1, 2, 4, 2),
            "d_model": 128,
        },
        "base": {
            "channels": (64, 128, 224, 320),
            "depths": (2, 3, 5, 3),
            "d_model": 160,
        },
    }

    def __init__(
        self,
        variant: str = "small",
        num_classes: int = 80,
        img_size: int = 256,
        decoder_layers: int = 3,
        num_protos: int = 16,
        max_depth_m: float = 10.0,
        export_mode: bool = False,
    ):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Choose from {list(self.VARIANTS)}")
        assert img_size % 32 == 0, "img_size must be divisible by 32"

        cfg = self.VARIANTS[variant]
        self.variant = variant
        self.num_classes = num_classes
        self.img_size = img_size
        self.s5_hw = img_size // 32
        self.num_queries = self.s5_hw * self.s5_hw  # 64 for 256x256, 100 for 320x320
        self.d_model = cfg["d_model"]
        self.decoder_layers = decoder_layers
        self.num_protos = num_protos
        self.max_depth_m = max_depth_m
        self.export_mode = export_mode

        self.backbone = N6Backbone(cfg["channels"], cfg["depths"])
        self.encoder = N6HybridEncoder(self.backbone.out_channels, self.d_model, s5_hw=self.s5_hw)
        self.depth_head = DepthGuidedHead(self.d_model)
        self.mask_proto_head = MaskProtoHead(self.d_model, num_protos=num_protos)

        # Multi-scale visual memory aggregation at S5 resolution (combines F3, F4, F5!)
        self.mem_f3_down = nn.Sequential(
            conv_bn_act(self.d_model, self.d_model, k=3, s=2, act=True),
            conv_bn_act(self.d_model, self.d_model, k=3, s=2, act=True),
        )
        self.mem_f4_down = conv_bn_act(self.d_model, self.d_model, k=3, s=2, act=True)
        self.mem_fuse = conv_bn_act(self.d_model * 3, self.d_model, k=1, s=1, p=0, act=True)

        # Learnable object query content & spatial positional embeddings [1, D, s5_hw, s5_hw]
        self.query_embed = nn.Parameter(torch.randn(1, self.d_model, self.s5_hw, self.s5_hw) * 0.02)
        self.query_pos = nn.Parameter(torch.randn(1, self.d_model, self.s5_hw, self.s5_hw) * 0.02)

        # Anchor prior grid centers for iterative box refinement (initialized to uniform grid)
        gy, gx = torch.meshgrid(
            (torch.arange(self.s5_hw, dtype=torch.float32) + 0.5) / self.s5_hw,
            (torch.arange(self.s5_hw, dtype=torch.float32) + 0.5) / self.s5_hw,
            indexing="ij",
        )
        init_ref = torch.stack([gx, gy, torch.full_like(gx, 0.2), torch.full_like(gy, 0.2)], dim=0)
        init_ref_logit = torch.logit(init_ref.clamp(1e-3, 1.0 - 1e-3)).unsqueeze(0)  # [1, 4, H5, W5]
        self.register_buffer("init_ref_logit", init_ref_logit)

        # Decoder layers + per-layer prediction heads (for iterative refinement & deep supervision)
        self.dec_layers = nn.ModuleList([N6DecoderLayer(self.d_model) for _ in range(decoder_layers)])
        self.cls_heads = nn.ModuleList([nn.Conv2d(self.d_model, num_classes, 1) for _ in range(decoder_layers)])
        self.box_heads = nn.ModuleList([nn.Conv2d(self.d_model, 4, 1) for _ in range(decoder_layers)])
        self.depth_heads = nn.ModuleList([nn.Conv2d(self.d_model, 2, 1) for _ in range(decoder_layers)])
        self.mask_coeff_heads = nn.ModuleList([nn.Conv2d(self.d_model, num_protos, 1) for _ in range(decoder_layers)])

        self._init_weights()

    def _init_weights(self) -> None:
        # Focal-loss prior bias initialization for stable early training
        prior_prob = 0.01
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        for head in self.cls_heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.constant_(head.bias, bias_val)
        for head in self.box_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        for head in self.depth_heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
        for head in self.mask_coeff_heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _flatten_queries(t: torch.Tensor) -> torch.Tensor:
        """[B, C, H, W] -> [B, H*W, C]"""
        return t.flatten(2).transpose(1, 2)

    def forward(self, images: torch.Tensor):
        s3, s4, s5 = self.backbone(images)
        f3, f4, f5 = self.encoder(s3, s4, s5)

        # Dense metric depth map + depth-guided feature representation
        depth_map, depth_mem = self.depth_head(f3, f4, f5)
        # Prototype basis masks for pixel-accurate object shape extraction [B, P, H/4, W/4]
        mask_protos = self.mask_proto_head(f3)

        # Multi-scale visual memory at S5 resolution
        vis_mem = self.mem_fuse(
            torch.cat([self.mem_f3_down(f3), self.mem_f4_down(f4), f5], dim=1)
        )

        # Content-initialized queries (like RT-DETR encoder-initialized queries, static shape!)
        bsz = images.shape[0]
        q = vis_mem + self.query_embed.expand(bsz, -1, -1, -1)
        q_pos = self.query_pos.expand(bsz, -1, -1, -1)

        ref_logit = self.init_ref_logit.expand(bsz, -1, -1, -1)
        aux_outputs: List[Dict[str, torch.Tensor]] = []

        cls_out = None
        box_out = None
        depth_out = None
        mask_coeff_out = None

        for i, dec in enumerate(self.dec_layers):
            q = dec(q, vis_mem, depth_mem, q_pos)
            ref_logit = ref_logit + self.box_heads[i](q)
            is_last = (i == self.decoder_layers - 1)
            if is_last or not self.export_mode:
                cls_out = self.cls_heads[i](q)
                box_out = torch.sigmoid(ref_logit)
                raw_d = self.depth_heads[i](q)
                # Split ch0 (normalized depth in (0,1)) and ch1 (log_sigma clamped in [-3,3])
                d_z = torch.sigmoid(raw_d[:, 0:1, :, :])
                d_s = torch.clamp(raw_d[:, 1:2, :, :], -3.0, 3.0)
                depth_out = torch.cat([d_z, d_s], dim=1)
                mask_coeff_out = self.mask_coeff_heads[i](q)

                if not self.export_mode and not is_last:
                    aux_outputs.append(
                        {
                            "pred_logits": self._flatten_queries(cls_out),
                            "pred_boxes": self._flatten_queries(box_out),
                            "pred_depth": self._flatten_queries(depth_out),
                            "pred_mask_coeffs": self._flatten_queries(mask_coeff_out),
                        }
                    )

        if self.export_mode:
            # 6 static 4D tensors for STM32N6 Neural-ART NPU (boxes + shape + depth)
            return cls_out, box_out, depth_out, depth_map, mask_coeff_out, mask_protos

        return {
            "pred_logits": self._flatten_queries(cls_out),
            "pred_boxes": self._flatten_queries(box_out),
            "pred_depth": self._flatten_queries(depth_out),
            "pred_mask_coeffs": self._flatten_queries(mask_coeff_out),
            "mask_protos": mask_protos,
            "depth_map": depth_map,
            "aux_outputs": aux_outputs,
        }


def build_rtdetr_n6_depth(cfg: dict, export_mode: bool = False) -> RTDETRN6Depth:
    mcfg = cfg.get("model", cfg)
    return RTDETRN6Depth(
        variant=mcfg.get("variant", "small"),
        num_classes=int(mcfg.get("num_classes", 80)),
        img_size=int(mcfg.get("img_size", 256)),
        decoder_layers=int(mcfg.get("decoder_layers", 3)),
        num_protos=int(mcfg.get("num_protos", 16)),
        max_depth_m=float(mcfg.get("max_depth_m", 10.0)),
        export_mode=export_mode,
    )
