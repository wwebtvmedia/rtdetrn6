"""
dataset.py — COCO 2017 + Instance Shape Masks + Metric Depth Dataset
             + SyntheticCOCODepthDataset for zero-download smoke testing.

Supervises ALL THREE robot-arm perception outputs simultaneously from COCO 2017:
  1. 2D Bounding Boxes & Classes (native COCO `bbox`, `category_id`)
  2. Pixel-Exact Object Shape Masks (native COCO `segmentation` polygons/RLE -> 64x64 binary mask!)
  3. Metric Depth Map + Per-Object Depth (Depth Anything V2 Metric Indoor 16-bit mm PNGs,
     or real calibrated RGB-D captures from Intel RealSense / OAK-D / ZED!)
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance
from torch.utils.data import Dataset

# Standard 80 COCO 2017 category names (0-indexed contiguous)
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

# 20 tabletop graspable COCO classes ideal for a desktop robot arm
ROBOT_ARM_SUBSET_NAMES = [
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "orange", "sports ball", "mouse", "remote",
    "keyboard", "cell phone", "book", "clock", "vase", "scissors", "toothbrush",
]


def get_class_names(robot_subset: bool = False) -> List[str]:
    return list(ROBOT_ARM_SUBSET_NAMES) if robot_subset else list(COCO_CLASSES)


def rasterize_coco_mask(ann: dict, orig_w: int, orig_h: int, mask_size: int) -> Tuple[np.ndarray, bool]:
    """Rasterize a COCO polygon or RLE segmentation mask directly to [mask_size, mask_size] float32."""
    seg = ann.get("segmentation")
    if not seg:
        return np.zeros((mask_size, mask_size), dtype=np.float32), False

    if isinstance(seg, list):
        # Fast pure-PIL polygon rasterization scaled directly to mask_size (no pycocotools required!)
        canvas = Image.new("L", (mask_size, mask_size), 0)
        draw = ImageDraw.Draw(canvas)
        sx = float(mask_size) / float(max(1, orig_w))
        sy = float(mask_size) / float(max(1, orig_h))
        drew = False
        for poly in seg:
            if not poly or len(poly) < 6:
                continue
            pts = [(poly[i] * sx, poly[i + 1] * sy) for i in range(0, len(poly) - 1, 2)]
            draw.polygon(pts, fill=1)
            drew = True
        arr = np.array(canvas, dtype=np.float32)
        return arr, bool(drew and arr.sum() > 0)

    # RLE segmentation fallback (uses pycocotools if available)
    try:
        from pycocotools import mask as mask_utils

        rle = mask_utils.frPyObjects(seg, orig_h, orig_w) if isinstance(seg.get("counts"), list) else seg
        m = mask_utils.decode(rle).astype(np.uint8)
        m_pil = Image.fromarray(m * 255, mode="L").resize((mask_size, mask_size), Image.NEAREST)
        arr = (np.array(m_pil, dtype=np.float32) > 127.0).astype(np.float32)
        return arr, bool(arr.sum() > 0)
    except Exception:
        return np.zeros((mask_size, mask_size), dtype=np.float32), False


class COCODepthDataset(Dataset):
    """COCO 2017 RGB + Instance Shape Masks + 16-bit Millimeter Depth PNG Dataset."""

    def __init__(
        self,
        coco_root: str,
        ann_file: str,
        split: str = "train2017",
        depth_root: Optional[str] = None,
        img_size: int = 256,
        max_depth_m: float = 10.0,
        min_depth_m: float = 0.10,
        robot_subset: bool = False,
        augment: bool = True,
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        self.coco_root = Path(coco_root)
        self.img_dir = self.coco_root / split
        self.depth_dir = Path(depth_root) / split if depth_root else None
        self.img_size = img_size
        self.depth_size = img_size // 4
        self.mask_size = img_size // 4
        self.max_depth_m = max_depth_m
        self.min_depth_m = min_depth_m
        self.augment = augment
        self.robot_subset = robot_subset

        ann_path = Path(ann_file)
        if not ann_path.is_absolute():
            ann_path = self.coco_root / ann_file
        with open(ann_path, "r") as f:
            coco = json.load(f)

        cats = sorted(coco["categories"], key=lambda c: c["id"])
        if robot_subset:
            allowed = set(ROBOT_ARM_SUBSET_NAMES)
            cats = [c for c in cats if c["name"] in allowed]
            name_to_idx = {n: i for i, n in enumerate(ROBOT_ARM_SUBSET_NAMES)}
            self.cat_id_to_label = {c["id"]: name_to_idx[c["name"]] for c in cats}
            self.class_names = list(ROBOT_ARM_SUBSET_NAMES)
        else:
            self.cat_id_to_label = {c["id"]: i for i, c in enumerate(cats)}
            self.class_names = [c["name"] for c in cats]

        img_to_anns: Dict[int, List[dict]] = {}
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            if ann["category_id"] not in self.cat_id_to_label:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 1.0 or h <= 1.0:
                continue
            img_to_anns.setdefault(ann["image_id"], []).append(ann)

        self.images: List[dict] = []
        self.anns: List[List[dict]] = []
        for img_info in coco["images"]:
            anns = img_to_anns.get(img_info["id"], [])
            if not anns:
                continue
            self.images.append(img_info)
            self.anns.append(anns)
            if max_samples is not None and len(self.images) >= max_samples:
                break

    def __len__(self) -> int:
        return len(self.images)

    def _load_depth_png(self, file_name: str, orig_w: int, orig_h: int) -> Tuple[np.ndarray, bool]:
        if self.depth_dir is None:
            return np.zeros((orig_h, orig_w), dtype=np.float32), False
        dpath = self.depth_dir / f"{Path(file_name).stem}.png"
        if not dpath.exists():
            return np.zeros((orig_h, orig_w), dtype=np.float32), False
        raw = np.array(Image.open(dpath), dtype=np.float32)
        return raw / 1000.0, True

    def _sample_object_depth_from_map(
        self, depth_m: np.ndarray, x: float, y: float, w: float, h: float
    ) -> Tuple[float, bool]:
        H, W = depth_m.shape[:2]
        x1 = int(np.clip(x + 0.25 * w, 0, W - 1))
        x2 = int(np.clip(x + 0.75 * w, x1 + 1, W))
        y1 = int(np.clip(y + 0.25 * h, 0, H - 1))
        y2 = int(np.clip(y + 0.75 * h, y1 + 1, H))
        patch = depth_m[y1:y2, x1:x2]
        valid = patch[(patch >= self.min_depth_m) & (patch <= self.max_depth_m)]
        if valid.size == 0:
            return 0.0, False
        return float(np.median(valid)), True

    def __getitem__(self, idx: int):
        info = self.images[idx]
        anns = self.anns[idx]
        img = Image.open(self.img_dir / info["file_name"]).convert("RGB")
        orig_w, orig_h = img.size

        depth_m, has_depth_map = self._load_depth_png(info["file_name"], orig_w, orig_h)
        if has_depth_map and depth_m.shape != (orig_h, orig_w):
            depth_m = np.array(
                Image.fromarray(depth_m, mode="F").resize((orig_w, orig_h), Image.BILINEAR),
                dtype=np.float32,
            )

        boxes: List[List[float]] = []
        labels: List[int] = []
        obj_depths: List[float] = []
        obj_dvalid: List[bool] = []
        obj_masks: List[np.ndarray] = []
        obj_mvalid: List[bool] = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            cx = (x + 0.5 * w) / orig_w
            cy = (y + 0.5 * h) / orig_h
            wn = w / orig_w
            hn = h / orig_h
            if wn <= 0.005 or hn <= 0.005:
                continue
            boxes.append([np.clip(cx, 0.0, 1.0), np.clip(cy, 0.0, 1.0), np.clip(wn, 0.005, 1.0), np.clip(hn, 0.005, 1.0)])
            labels.append(self.cat_id_to_label[ann["category_id"]])

            m_arr, m_ok = rasterize_coco_mask(ann, orig_w, orig_h, self.mask_size)
            obj_masks.append(m_arr)
            obj_mvalid.append(m_ok)

            if "depth_m" in ann and ann["depth_m"] is not None and self.min_depth_m <= ann["depth_m"] <= self.max_depth_m:
                obj_depths.append(float(ann["depth_m"]) / self.max_depth_m)
                obj_dvalid.append(True)
            elif has_depth_map:
                zm, ok = self._sample_object_depth_from_map(depth_m, x, y, w, h)
                obj_depths.append(zm / self.max_depth_m if ok else 0.0)
                obj_dvalid.append(ok)
            else:
                obj_depths.append(0.0)
                obj_dvalid.append(False)

        # Depth- & mask-consistent augmentations
        if self.augment:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                if has_depth_map:
                    depth_m = np.ascontiguousarray(depth_m[:, ::-1])
                for b in boxes:
                    b[0] = 1.0 - b[0]
                obj_masks = [np.ascontiguousarray(m[:, ::-1]) for m in obj_masks]

            if random.random() < 0.6:
                img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
                img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.25))
                img = ImageEnhance.Color(img).enhance(random.uniform(0.75, 1.25))

        img_resized = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        img_t = torch.from_numpy(np.array(img_resized, dtype=np.float32) / 255.0).permute(2, 0, 1)

        if has_depth_map:
            d_resized = np.array(
                Image.fromarray(depth_m, mode="F").resize((self.depth_size, self.depth_size), Image.BILINEAR),
                dtype=np.float32,
            )
            valid_mask = (d_resized >= self.min_depth_m) & (d_resized <= self.max_depth_m)
            depth_t = torch.from_numpy(np.clip(d_resized / self.max_depth_m, 0.0, 1.0)).unsqueeze(0)
            mask_t = torch.from_numpy(valid_mask).unsqueeze(0)
        else:
            depth_t = torch.zeros((1, self.depth_size, self.depth_size), dtype=torch.float32)
            mask_t = torch.zeros((1, self.depth_size, self.depth_size), dtype=torch.bool)

        target = {
            "image_id": torch.tensor(info["id"], dtype=torch.int64),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "obj_depths": torch.tensor(obj_depths, dtype=torch.float32) if obj_depths else torch.zeros((0,), dtype=torch.float32),
            "obj_depth_valid": torch.tensor(obj_dvalid, dtype=torch.bool) if obj_dvalid else torch.zeros((0,), dtype=torch.bool),
            "obj_masks": (
                torch.from_numpy(np.stack(obj_masks, axis=0))
                if obj_masks
                else torch.zeros((0, self.mask_size, self.mask_size), dtype=torch.float32)
            ),
            "obj_mask_valid": torch.tensor(obj_mvalid, dtype=torch.bool) if obj_mvalid else torch.zeros((0,), dtype=torch.bool),
        }
        return img_t, target, depth_t, mask_t


class SyntheticCOCODepthDataset(Dataset):
    """
    Zero-download synthetic tabletop RGB + Shape Masks (ellipses & rotated boxes)
    + Metric Depth dataset for local smoke testing and ONNX calibration sanity checks.
    """

    def __init__(self, num_samples: int = 64, img_size: int = 256, num_classes: int = 80, max_depth_m: float = 10.0):
        super().__init__()
        self.num_samples = num_samples
        self.img_size = img_size
        self.depth_size = img_size // 4
        self.mask_size = img_size // 4
        self.num_classes = num_classes
        self.max_depth_m = max_depth_m

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(idx + 1337)
        S = self.img_size
        D = self.depth_size
        yy = np.linspace(1.8, 0.6, D, dtype=np.float32)[:, None]
        depth_m = np.repeat(yy, D, axis=1)
        pil_rgb = Image.fromarray((rng.uniform(35, 65, size=(S, S, 3))).astype(np.uint8))
        draw_rgb = ImageDraw.Draw(pil_rgb)

        n_obj = int(rng.integers(1, 5))
        boxes, labels, obj_depths, obj_dvalid, obj_masks, obj_mvalid = [], [], [], [], [], []
        for _ in range(n_obj):
            w = float(rng.uniform(0.10, 0.28))
            h = float(rng.uniform(0.08, 0.24))
            cx = float(rng.uniform(0.18, 0.82))
            cy = float(rng.uniform(0.18, 0.82))
            angle = float(rng.uniform(-math.pi / 2, math.pi / 2))
            cls_id = int(rng.integers(0, self.num_classes))
            z_m = float(rng.uniform(0.35, 2.2))
            color = tuple(int(c) for c in rng.integers(110, 255, size=3))

            # Draw rotated rectangle or ellipse for rich shape diversity
            mask_pil = Image.new("L", (D, D), 0)
            draw_m = ImageDraw.Draw(mask_pil)
            if rng.random() < 0.5:
                # Rotated rectangle
                ca, sa = math.cos(angle), math.sin(angle)
                corners = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
                pts_rgb = [((cx + x * ca - y * sa) * S, (cy + x * sa + y * ca) * S) for x, y in corners]
                pts_m = [((cx + x * ca - y * sa) * D, (cy + x * sa + y * ca) * D) for x, y in corners]
                draw_rgb.polygon(pts_rgb, fill=color)
                draw_m.polygon(pts_m, fill=1)
                xs = [p[0] / S for p in pts_rgb]
                ys = [p[1] / S for p in pts_rgb]
                x1n, x2n = float(np.clip(min(xs), 0, 1)), float(np.clip(max(xs), 0, 1))
                y1n, y2n = float(np.clip(min(ys), 0, 1)), float(np.clip(max(ys), 0, 1))
            else:
                x1n, x2n = float(np.clip(cx - w / 2, 0, 1)), float(np.clip(cx + w / 2, 0, 1))
                y1n, y2n = float(np.clip(cy - h / 2, 0, 1)), float(np.clip(cy + h / 2, 0, 1))
                draw_rgb.ellipse([x1n * S, y1n * S, x2n * S, y2n * S], fill=color)
                draw_m.ellipse([x1n * D, y1n * D, x2n * D, y2n * D], fill=1)

            m_arr = np.array(mask_pil, dtype=np.float32)
            if m_arr.sum() < 2:
                continue
            depth_m[m_arr > 0.5] = z_m
            boxes.append([(x1n + x2n) * 0.5, (y1n + y2n) * 0.5, max(0.02, x2n - x1n), max(0.02, y2n - y1n)])
            labels.append(cls_id)
            obj_depths.append(z_m / self.max_depth_m)
            obj_dvalid.append(True)
            obj_masks.append(m_arr)
            obj_mvalid.append(True)

        img_t = torch.from_numpy(np.array(pil_rgb, dtype=np.float32) / 255.0).permute(2, 0, 1)
        depth_t = torch.from_numpy(np.clip(depth_m / self.max_depth_m, 0.0, 1.0)).unsqueeze(0)
        mask_t = torch.ones((1, D, D), dtype=torch.bool)
        target = {
            "image_id": torch.tensor(idx, dtype=torch.int64),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "obj_depths": torch.tensor(obj_depths, dtype=torch.float32) if obj_depths else torch.zeros((0,), dtype=torch.float32),
            "obj_depth_valid": torch.tensor(obj_dvalid, dtype=torch.bool) if obj_dvalid else torch.zeros((0,), dtype=torch.bool),
            "obj_masks": (
                torch.from_numpy(np.stack(obj_masks, axis=0))
                if obj_masks
                else torch.zeros((0, self.mask_size, self.mask_size), dtype=torch.float32)
            ),
            "obj_mask_valid": torch.tensor(obj_mvalid, dtype=torch.bool) if obj_mvalid else torch.zeros((0,), dtype=torch.bool),
        }
        return img_t, target, depth_t, mask_t


def collate_coco_depth(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    depths = torch.stack([b[2] for b in batch], dim=0)
    masks = torch.stack([b[3] for b in batch], dim=0)
    return images, targets, depths, masks
