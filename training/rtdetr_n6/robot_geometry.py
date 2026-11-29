"""
robot_geometry.py — 3D Position, Object Shape Mask, Orientation & Grasp Aperture
                    for a Robot Arm from RT-DETR-N6-Depth (6-output NPU graph).

Converts the 6 STM32N6 NPU output tensors:
  - cls_logits:  [C, H5, W5]
  - boxes:       [4, H5, W5]  (normalized cx, cy, w, h in [0, 1])
  - obj_depth:   [2, H5, W5]  (z_norm in (0, 1), log_sigma)
  - depth_map:   [1, Hd, Wd]  (dense z_norm in (0, 1))
  - mask_coeffs: [P, H5, W5]  (optional per-query prototype mask weights)
  - mask_protos: [P, Hd, Wd]  (optional shared prototype shape basis)

into calibrated 3D robot grasping targets:
  - Pixel-accurate binary shape mask (64x64) inside the bounding box
  - Exact mask centroid (cx_shape, cy_shape)
  - Grasp orientation angle `grasp_angle_deg` (principal axis via 2nd-order moments PCA)
  - Tight minor-axis gripper opening width `grip_width_m` in meters
  - Foreground-only object metric depth `depth_m` (masked median fused with query depth)
  - Camera-frame (X_c, Y_c, Z_c) & Robot-base-frame (X_base, Y_base, Z_base) in meters

Also emits `robot_calib.h` for STM32N6 C firmware so PC and MCU compute identical 3D poses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class CameraIntrinsics:
    raw_width: int = 640
    raw_height: int = 480
    fx: float = 600.0
    fy: float = 600.0
    cx: float = 320.0
    cy: float = 240.0

    def scaled_to(self, net_size: int) -> Tuple[float, float, float, float]:
        sx = float(net_size) / float(self.raw_width)
        sy = float(net_size) / float(self.raw_height)
        return self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy


@dataclass
class RobotDetection3D:
    class_id: int
    class_name: str
    score: float
    bbox_norm: Tuple[float, float, float, float]  # (cx, cy, w, h) in [0, 1]
    centroid_norm: Tuple[float, float]            # shape-mask centroid (cx, cy) in [0, 1]
    grasp_angle_deg: float                        # principal axis angle in [-90, +90] deg
    grip_width_m: float                           # minor-axis physical grasp width in meters
    depth_m: float
    depth_query_m: float
    depth_map_m: float
    depth_sigma_m: float
    xyz_cam_m: Tuple[float, float, float]
    xyz_base_m: Tuple[float, float, float]
    size_wh_m: Tuple[float, float]
    mask_area_ratio: float = 0.0
    mask_64: Optional[np.ndarray] = field(default=None, repr=False)


class RobotArmProjector:
    """Reconstructs object shape masks, fuses metric depth, and projects 3D grasp poses."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        T_base_cam: Optional[np.ndarray] = None,
        img_size: int = 256,
        max_depth_m: float = 10.0,
        min_depth_m: float = 0.10,
        class_names: Optional[List[str]] = None,
    ):
        self.intrinsics = intrinsics
        self.img_size = img_size
        self.max_depth_m = max_depth_m
        self.min_depth_m = min_depth_m
        self.class_names = class_names or [f"class_{i}" for i in range(80)]
        self.T_base_cam = (
            np.asarray(T_base_cam, dtype=np.float64)
            if T_base_cam is not None
            else np.eye(4, dtype=np.float64)
        )
        assert self.T_base_cam.shape == (4, 4), "T_base_cam must be a 4x4 homogeneous matrix"
        self.fx, self.fy, self.cx, self.cy = self.intrinsics.scaled_to(img_size)

    @classmethod
    def from_config(cls, cfg: dict, class_names: Optional[List[str]] = None) -> "RobotArmProjector":
        rc = cfg.get("robot_camera", {})
        mc = cfg.get("model", {})
        intr = CameraIntrinsics(
            raw_width=int(rc.get("raw_width", 640)),
            raw_height=int(rc.get("raw_height", 480)),
            fx=float(rc.get("fx", 600.0)),
            fy=float(rc.get("fy", 600.0)),
            cx=float(rc.get("cx", 320.0)),
            cy=float(rc.get("cy", 240.0)),
        )
        T = np.asarray(rc.get("T_base_cam", np.eye(4)), dtype=np.float64)
        return cls(
            intrinsics=intr,
            T_base_cam=T,
            img_size=int(mc.get("img_size", 256)),
            max_depth_m=float(mc.get("max_depth_m", 10.0)),
            min_depth_m=float(mc.get("min_depth_m", 0.10)),
            class_names=class_names,
        )

    @staticmethod
    def _reconstruct_shape_mask(
        coeff: np.ndarray,
        protos: np.ndarray,
        cx_n: float,
        cy_n: float,
        w_n: float,
        h_n: float,
        thresh: float = 0.5,
    ) -> np.ndarray:
        """Reconstruct binary [Hd, Wd] shape mask cropped to the predicted bounding box."""
        _, hd, wd = protos.shape
        logits = np.tensordot(coeff, protos, axes=(0, 0))  # [Hd, Wd]
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        x1 = int(np.clip((cx_n - 0.5 * w_n) * wd, 0, wd - 1))
        x2 = int(np.clip(math.ceil((cx_n + 0.5 * w_n) * wd), x1 + 1, wd))
        y1 = int(np.clip((cy_n - 0.5 * h_n) * hd, 0, hd - 1))
        y2 = int(np.clip(math.ceil((cy_n + 0.5 * h_n) * hd), y1 + 1, hd))
        mask = np.zeros((hd, wd), dtype=bool)
        mask[y1:y2, x1:x2] = prob[y1:y2, x1:x2] >= thresh
        return mask

    @staticmethod
    def _shape_pca(mask: np.ndarray, fallback_cx: float, fallback_cy: float, fallback_w: float, fallback_h: float):
        """Extract exact centroid, principal orientation angle (deg), and minor-axis span (normalized)."""
        ys, xs = np.nonzero(mask)
        hd, wd = mask.shape
        if xs.size < 4:
            angle = 0.0 if fallback_w >= fallback_h else 90.0
            return fallback_cx, fallback_cy, angle, min(fallback_w, fallback_h)

        xn = (xs.astype(np.float64) + 0.5) / float(wd)
        yn = (ys.astype(np.float64) + 0.5) / float(hd)
        mx, my = float(xn.mean()), float(yn.mean())
        dx, dy = xn - mx, yn - my
        mu20 = float(np.mean(dx * dx))
        mu02 = float(np.mean(dy * dy))
        mu11 = float(np.mean(dx * dy))

        # Principal axis orientation in [-90, +90] degrees
        theta_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        theta_deg = math.degrees(theta_rad)

        # Minor-axis extent (gripper jaw opening axis is perpendicular to principal axis!)
        nx, ny = -math.sin(theta_rad), math.cos(theta_rad)
        proj_minor = dx * nx + dy * ny
        # 5th-to-95th percentile robust grasp span in normalized image coordinates
        minor_span_n = float(np.percentile(proj_minor, 95) - np.percentile(proj_minor, 5))
        minor_span_n = max(minor_span_n, 1.0 / float(wd))
        return mx, my, theta_deg, minor_span_n

    def sample_depth_from_mask_or_box(
        self,
        depth_map_m: np.ndarray,
        cx_n: float,
        cy_n: float,
        w_n: float,
        h_n: float,
        shape_mask: Optional[np.ndarray] = None,
    ) -> float:
        """Foreground-only median depth inside shape mask (falls back to inner 50% box core)."""
        if shape_mask is not None and shape_mask.shape == depth_map_m.shape and shape_mask.sum() >= 4:
            vals = depth_map_m[shape_mask]
            valid = vals[(vals >= self.min_depth_m) & (vals <= self.max_depth_m)]
            if valid.size >= 4:
                return float(np.median(valid))

        hd, wd = depth_map_m.shape[-2], depth_map_m.shape[-1]
        x1 = int(np.clip((cx_n - 0.25 * w_n) * wd, 0, wd - 1))
        x2 = int(np.clip((cx_n + 0.25 * w_n) * wd, x1 + 1, wd))
        y1 = int(np.clip((cy_n - 0.25 * h_n) * hd, 0, hd - 1))
        y2 = int(np.clip((cy_n + 0.25 * h_n) * hd, y1 + 1, hd))
        patch = depth_map_m[y1:y2, x1:x2]
        valid = patch[(patch >= self.min_depth_m) & (patch <= self.max_depth_m)]
        if valid.size == 0:
            return float(
                np.clip(
                    depth_map_m[min(hd - 1, (y1 + y2) // 2), min(wd - 1, (x1 + x2) // 2)],
                    self.min_depth_m,
                    self.max_depth_m,
                )
            )
        return float(np.median(valid))

    def backproject(self, cx_n: float, cy_n: float, w_n: float, h_n: float, z_m: float):
        """Pinhole backprojection from normalized 2D point + metric depth -> 3D cam & robot base."""
        u = cx_n * self.img_size
        v = cy_n * self.img_size
        X_c = (u - self.cx) * z_m / self.fx
        Y_c = (v - self.cy) * z_m / self.fy
        Z_c = z_m

        p_cam = np.array([X_c, Y_c, Z_c, 1.0], dtype=np.float64)
        p_base = self.T_base_cam @ p_cam

        W_m = (w_n * self.img_size) * z_m / self.fx
        H_m = (h_n * self.img_size) * z_m / self.fy
        return (
            (float(X_c), float(Y_c), float(Z_c)),
            (float(p_base[0]), float(p_base[1]), float(p_base[2])),
            (float(W_m), float(H_m)),
        )

    def decode(
        self,
        cls_logits: np.ndarray,
        boxes: np.ndarray,
        obj_depth: np.ndarray,
        depth_map: np.ndarray,
        mask_coeffs: Optional[np.ndarray] = None,
        mask_protos: Optional[np.ndarray] = None,
        score_thresh: float = 0.35,
        max_dets: int = 16,
        keep_masks: bool = False,
    ) -> List[RobotDetection3D]:
        """Decode raw 4- or 6-tensor model outputs into 3D robot targets (NMS-free)."""
        if cls_logits.ndim == 4:
            cls_logits = cls_logits[0]
            boxes = boxes[0]
            obj_depth = obj_depth[0]
            depth_map = depth_map[0]
            if mask_coeffs is not None and mask_coeffs.ndim == 4:
                mask_coeffs = mask_coeffs[0]
            if mask_protos is not None and mask_protos.ndim == 4:
                mask_protos = mask_protos[0]

        if cls_logits.ndim == 3:
            cls_logits = cls_logits.reshape(cls_logits.shape[0], -1).T
            boxes = boxes.reshape(4, -1).T
            obj_depth = obj_depth.reshape(2, -1).T
            if mask_coeffs is not None and mask_coeffs.ndim == 3:
                mask_coeffs = mask_coeffs.reshape(mask_coeffs.shape[0], -1).T

        if depth_map.ndim == 3:
            depth_map = depth_map[0]
        depth_map_m = depth_map * self.max_depth_m

        probs = 1.0 / (1.0 + np.exp(-np.clip(cls_logits, -30.0, 30.0)))
        scores = probs.max(axis=-1)
        labels = probs.argmax(axis=-1)

        keep = np.where(scores >= score_thresh)[0]
        if keep.size == 0:
            return []
        order = keep[np.argsort(-scores[keep])[:max_dets]]

        dets: List[RobotDetection3D] = []
        for q_idx in order:
            cx_n, cy_n, w_n, h_n = [float(v) for v in boxes[q_idx]]
            shape_mask = None
            area_ratio = 0.0
            if mask_coeffs is not None and mask_protos is not None:
                shape_mask = self._reconstruct_shape_mask(mask_coeffs[q_idx], mask_protos, cx_n, cy_n, w_n, h_n)
                area_ratio = float(shape_mask.mean())
                scx, scy, angle_deg, minor_n = self._shape_pca(shape_mask, cx_n, cy_n, w_n, h_n)
            else:
                scx, scy = cx_n, cy_n
                angle_deg = 0.0 if w_n >= h_n else 90.0
                minor_n = min(w_n, h_n)

            z_q = float(np.clip(obj_depth[q_idx, 0] * self.max_depth_m, self.min_depth_m, self.max_depth_m))
            sigma_m = float(np.exp(np.clip(obj_depth[q_idx, 1], -3.0, 3.0)) * self.max_depth_m * 0.25)
            z_map = self.sample_depth_from_mask_or_box(depth_map_m, cx_n, cy_n, w_n, h_n, shape_mask)

            w_q = 1.0 / (1.0 + sigma_m)
            z_fused = float(np.clip(w_q * z_q + (1.0 - w_q) * z_map, self.min_depth_m, self.max_depth_m))

            xyz_cam, xyz_base, size_wh = self.backproject(scx, scy, w_n, h_n, z_fused)
            f_avg = 0.5 * (self.fx + self.fy)
            grip_w_m = float((minor_n * self.img_size) * z_fused / f_avg)

            cid = int(labels[q_idx])
            cname = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            dets.append(
                RobotDetection3D(
                    class_id=cid,
                    class_name=cname,
                    score=float(scores[q_idx]),
                    bbox_norm=(cx_n, cy_n, w_n, h_n),
                    centroid_norm=(scx, scy),
                    grasp_angle_deg=angle_deg,
                    grip_width_m=grip_w_m,
                    depth_m=z_fused,
                    depth_query_m=z_q,
                    depth_map_m=z_map,
                    depth_sigma_m=sigma_m,
                    xyz_cam_m=xyz_cam,
                    xyz_base_m=xyz_base,
                    size_wh_m=size_wh,
                    mask_area_ratio=area_ratio,
                    mask_64=shape_mask if keep_masks else None,
                )
            )
        return dets

    def export_c_header(self, out_path: str) -> None:
        """Emit a C header with scaled pinhole intrinsics and 4x4 hand-eye matrix for STM32N6."""
        T = self.T_base_cam
        lines = [
            "/* AUTOGENERATED by training/rtdetr_n6/robot_geometry.py — STM32N6 3D Grasp Calibration */",
            "#ifndef ROBOT_CALIB_H",
            "#define ROBOT_CALIB_H",
            "",
            f"#define RTDETR_IMG_SIZE   {self.img_size}",
            f"#define RTDETR_MAX_DEPTH  {self.max_depth_m:.6f}f",
            f"#define RTDETR_MIN_DEPTH  {self.min_depth_m:.6f}f",
            f"#define CAM_FX_NET        {self.fx:.6f}f",
            f"#define CAM_FY_NET        {self.fy:.6f}f",
            f"#define CAM_CX_NET        {self.cx:.6f}f",
            f"#define CAM_CY_NET        {self.cy:.6f}f",
            "",
            "static const float T_BASE_CAM[4][4] = {",
        ]
        for r in range(4):
            row = ", ".join(f"{T[r, c]:+.6f}f" for c in range(4))
            lines.append(f"    {{ {row} }},")
        lines += [
            "};",
            "",
            "static inline void rtdetr_project_3d(",
            "    float cx_n, float cy_n, float z_m,",
            "    float *x_base, float *y_base, float *z_base)",
            "{",
            "    float u = cx_n * (float)RTDETR_IMG_SIZE;",
            "    float v = cy_n * (float)RTDETR_IMG_SIZE;",
            "    float xc = (u - CAM_CX_NET) * z_m / CAM_FX_NET;",
            "    float yc = (v - CAM_CY_NET) * z_m / CAM_FY_NET;",
            "    float zc = z_m;",
            "    *x_base = T_BASE_CAM[0][0]*xc + T_BASE_CAM[0][1]*yc + T_BASE_CAM[0][2]*zc + T_BASE_CAM[0][3];",
            "    *y_base = T_BASE_CAM[1][0]*xc + T_BASE_CAM[1][1]*yc + T_BASE_CAM[1][2]*zc + T_BASE_CAM[1][3];",
            "    *z_base = T_BASE_CAM[2][0]*xc + T_BASE_CAM[2][1]*yc + T_BASE_CAM[2][2]*zc + T_BASE_CAM[2][3];",
            "}",
            "",
            "#endif /* ROBOT_CALIB_H */",
        ]
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")
