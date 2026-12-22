"""
dataset.py — Sequence datasets with strict video-level splits.

Supports:
  1. StaircaseVideoDataset: loads ray-traced 3D or real staircase sequences stored
     as per-video `.npz` files containing:
       - frames:    [L, 3, H, W] float32 in [0, 1] (or uint8 HWC -> auto-converted)
       - delta_t:   [L] float32 seconds (optional, defaults to 1/30)
       - depth:     [L, 1, H_d, W_d] float32 normalized in (0, 1) (optional)
       - flow:      [L, 2, H, W] float32 optical flow (optional)
       - kp_coords: [L, K, 2] float32 normalized (x, y) in [0, 1] (optional)
       - gesture:   [L] int64 class id (optional)
       - count:     [L] float32 running count (optional)
  2. SyntheticRaySequenceDataset: lightweight procedural moving-arm + staircase
     depth sequence generator for smoke tests and verifying all 3 training passes.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def strict_video_split(
    video_ids: Sequence[str],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Strictly split at the VIDEO level so frames from the same video never leak
    across train / val / test splits.
    """
    unique_ids = sorted(set(video_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    n = len(unique_ids)
    n_train = max(1, int(round(n * train_ratio))) if n >= 1 else 0
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 2:
        n_train = max(1, n - n_val - (1 if n >= 3 else 0))

    train_ids = unique_ids[:n_train]
    val_ids = unique_ids[n_train : n_train + n_val]
    test_ids = unique_ids[n_train + n_val :]
    return train_ids, val_ids, test_ids


class StaircaseVideoDataset(Dataset):
    """Loads sliding clips of length `clip_len` from per-video `.npz` files."""

    def __init__(
        self,
        npz_paths: Sequence[str | Path],
        clip_len: int = 8,
        stride: int = 2,
    ):
        self.clip_len = clip_len
        self.stride = stride
        self.samples: List[Tuple[Path, int]] = []

        for p in npz_paths:
            path = Path(p)
            with np.load(path, mmap_mode="r") as data:
                num_frames = int(data["frames"].shape[0])
            if num_frames < clip_len:
                continue
            for start in range(0, num_frames - clip_len + 1, stride):
                self.samples.append((path, start))

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _to_chw_float(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.asarray(arr))
        if t.ndim == 4 and t.shape[-1] == 3 and t.shape[1] != 3:
            t = t.permute(0, 3, 1, 2)
        if t.dtype == torch.uint8:
            t = t.float() / 255.0
        return t.float()

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path, start = self.samples[idx]
        end = start + self.clip_len
        with np.load(path) as data:
            frames = self._to_chw_float(data["frames"][start:end])
            valid_mask = torch.ones(self.clip_len, dtype=torch.bool)
            if "delta_t" in data:
                delta_t = torch.from_numpy(data["delta_t"][start:end].astype(np.float32))
            else:
                delta_t = torch.full((self.clip_len,), 1.0 / 30.0, dtype=torch.float32)

            item: Dict[str, torch.Tensor] = {
                "frames": frames,
                "delta_t": delta_t,
                "valid_mask": valid_mask,
            }

            if "depth" in data:
                d = torch.from_numpy(data["depth"][start:end].astype(np.float32))
                if d.ndim == 3:
                    d = d.unsqueeze(1)
                item["depth_seq"] = d
                item["depth_last"] = d[-1]

            if "flow" in data:
                fl = torch.from_numpy(data["flow"][start:end].astype(np.float32))
                item["flow_seq"] = fl
                item["flow_last"] = fl[-1]

            if "kp_coords" in data:
                kp = torch.from_numpy(data["kp_coords"][start:end].astype(np.float32))
                item["kp_seq"] = kp
                item["kp_coords"] = kp[-1]

            if "gesture" in data:
                g = torch.from_numpy(data["gesture"][start:end].astype(np.int64))
                item["gesture_seq"] = g
                item["gesture"] = g[-1]

            if "count" in data:
                c = torch.from_numpy(data["count"][start:end].astype(np.float32))
                item["count_seq"] = c
                item["count"] = c[-1]

            # Optional 3D ray-traced dynamic detection, occlusion & robot camera pose
            for key in ("det_boxes", "det_depths", "det_occlusion", "cam_pos", "cam_rot"):
                if key in data:
                    arr = torch.from_numpy(data[key][start:end].astype(np.float32))
                    item[f"{key}_seq"] = arr
                    item[key] = arr[-1]
            if "det_classes" in data:
                cls = torch.from_numpy(data["det_classes"][start:end].astype(np.int64))
                item["det_classes_seq"] = cls
                item["det_classes"] = cls[-1]
            if "det_valid" in data:
                dv = torch.from_numpy(data["det_valid"][start:end].astype(bool))
                item["det_valid_seq"] = dv
                item["det_valid"] = dv[-1]

        return item


class SyntheticRaySequenceDataset(Dataset):
    """
    Procedural static-staircase + moving-arms RGB/Depth/Keypoints sequence
    generator for verifying the Latent AE Transformer pipeline end-to-end.
    """

    def __init__(
        self,
        num_samples: int = 16,
        clip_len: int = 8,
        img_size: int = 128,
        num_keypoints: int = 6,
        num_gestures: int = 4,
        seed: int = 0,
    ):
        self.num_samples = num_samples
        self.clip_len = clip_len
        self.img_size = img_size
        self.num_keypoints = num_keypoints
        self.num_gestures = num_gestures
        self.seed = seed

        # Fixed staircase background grid (RGB + metric depth)
        y = torch.linspace(0.0, 1.0, img_size).view(img_size, 1).expand(img_size, img_size)
        x = torch.linspace(0.0, 1.0, img_size).view(1, img_size).expand(img_size, img_size)
        steps = torch.floor(y * 8.0) / 8.0
        self.bg_depth = (0.35 + 0.55 * (1.0 - steps)).clamp(0.1, 0.99)
        bg_r = 0.25 + 0.15 * steps
        bg_g = 0.24 + 0.14 * steps
        bg_b = 0.28 + 0.10 * steps
        self.bg_rgb = torch.stack([bg_r, bg_g, bg_b], dim=0)  # [3, H, W]

        self.grid_y = y
        self.grid_x = x

    def __len__(self) -> int:
        return self.num_samples

    def _draw_dot(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        cx: float,
        cy: float,
        radius: float,
        color: Tuple[float, float, float],
        z_val: float,
    ) -> None:
        mask = ((self.grid_x - cx) ** 2 + (self.grid_y - cy) ** 2) <= (radius ** 2)
        for ch, val in enumerate(color):
            rgb[ch][mask] = val
        depth[mask] = z_val

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = random.Random(self.seed * 10000 + idx)
        gesture = rng.randint(0, self.num_gestures - 1)
        phase0 = rng.uniform(0.0, 2.0 * math.pi)
        base_dt = rng.uniform(0.025, 0.05)

        frames, depths, kps, gestures, counts, dts = [], [], [], [], [], []
        for t in range(self.clip_len):
            rgb = self.bg_rgb.clone()
            depth = self.bg_depth.clone()
            phase = phase0 + t * 0.45

            # Moving torso anchor on the stairs
            cx = 0.5 + 0.04 * math.sin(phase * 0.5)
            cy = 0.55 - 0.02 * t / max(1, self.clip_len - 1)

            left_lift = math.sin(phase) if gesture in (1, 3) else 0.0
            right_lift = math.sin(phase + (0.3 if gesture == 3 else 0.0)) if gesture in (2, 3) else 0.0

            # 6 keypoints: L/R shoulder, L/R elbow, L/R wrist
            pts = [
                (cx - 0.08, cy - 0.12),
                (cx + 0.08, cy - 0.12),
                (cx - 0.14, cy - 0.05 - 0.08 * left_lift),
                (cx + 0.14, cy - 0.05 - 0.08 * right_lift),
                (cx - 0.18, cy + 0.02 - 0.16 * left_lift),
                (cx + 0.18, cy + 0.02 - 0.16 * right_lift),
            ][: self.num_keypoints]

            # Draw body + joints
            self._draw_dot(rgb, depth, cx, cy, 0.06, (0.2, 0.5, 0.8), 0.30)
            for j, (px, py) in enumerate(pts):
                col = (0.95, 0.4, 0.2) if j % 2 == 0 else (0.2, 0.9, 0.4)
                self._draw_dot(rgb, depth, px, py, 0.025, col, 0.25)

            frames.append(rgb)
            depths.append(depth.unsqueeze(0))
            kps.append(torch.tensor(pts, dtype=torch.float32))
            gestures.append(gesture)
            counts.append(float(t) / max(1, self.clip_len - 1) if gesture != 0 else 0.0)
            dts.append(base_dt)

        depth_seq = torch.stack(depths, dim=0)
        kp_seq = torch.stack(kps, dim=0)
        gesture_seq = torch.tensor(gestures, dtype=torch.long)
        count_seq = torch.tensor(counts, dtype=torch.float32)

        return {
            "frames": torch.stack(frames, dim=0),
            "delta_t": torch.tensor(dts, dtype=torch.float32),
            "valid_mask": torch.ones(self.clip_len, dtype=torch.bool),
            "depth_seq": depth_seq,
            "depth_last": depth_seq[-1],
            "kp_seq": kp_seq,
            "kp_coords": kp_seq[-1],
            "gesture_seq": gesture_seq,
            "gesture": gesture_seq[-1],
            "count_seq": count_seq,
            "count": count_seq[-1],
        }
