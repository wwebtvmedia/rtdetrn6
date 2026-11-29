"""
robot_geometry.py — 3D Position & Grasp Projection for a Robot Arm from RT-DETR-N6-Depth.

Converts the 4 STM32N6 NPU output tensors:
  - cls_logits: [C, H5, W5]
  - boxes:      [4, H5, W5] (normalized cx, cy, w, h in [0, 1])
  - obj_depth:  [2, H5, W5] (z_norm in (0, 1), log_sigma)
  - depth_map:  [1, Hd, Wd] (dense z_norm in (0, 1))

into calibrated 3D object targets for a robotic manipulator:
  - Camera-frame 3D position (X_cam, Y_cam, Z_cam) in meters
  - Robot-base-frame 3D position (X_base, Y_base, Z_base) in meters via T_base_cam (4x4)
  - Estimated physical width & height (W_m, H_m) in meters for gripper opening width
  - Depth uncertainty sigma_m in meters (for safety gating before robot motion)

Also generates `robot_calib.h` for direct inclusion in STM32N6 C firmware so host
and microcontroller compute bit-identical 3D coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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
        """Scale pinhole intrinsics to the square network input resolution."""
        sx = float(net_size) / float(self.raw_width)
        sy = float(net_size) / float(self.raw_height)
        return self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy


@dataclass
class RobotDetection3D:
    class_id: int
    class_name: str
    score: float
    bbox_norm: Tuple[float, float, float, float]  # (cx, cy, w, h) in [0, 1]
    depth_m: float
    depth_query_m: float
    depth_map_m: float
    depth_sigma_m: float
    xyz_cam_m: Tuple[float, float, float]
    xyz_base_m: Tuple[float, float, float]
    size_wh_m: Tuple[float, float]


class RobotArmProjector:
    """Fuses per-query depth + dense depth map and projects detections to 3D robot frame."""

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

    def sample_box_depth_median(
        self, depth_map_m: np.ndarray, cx_n: float, cy_n: float, w_n: float, h_n: float
    ) -> float:
        """Robust median depth inside the inner 50% core of the bounding box."""
        hd, wd = depth_map_m.shape[-2], depth_map_m.shape[-1]
        x1 = int(np.clip((cx_n - 0.25 * w_n) * wd, 0, wd - 1))
        x2 = int(np.clip((cx_n + 0.25 * w_n) * wd, x1 + 1, wd))
        y1 = int(np.clip((cy_n - 0.25 * h_n) * hd, 0, hd - 1))
        y2 = int(np.clip((cy_n + 0.25 * h_n) * hd, y1 + 1, hd))
        patch = depth_map_m[y1:y2, x1:x2]
        valid = patch[(patch >= self.min_depth_m) & (patch <= self.max_depth_m)]
        if valid.size == 0:
            return float(np.clip(depth_map_m[min(hd - 1, (y1 + y2) // 2), min(wd - 1, (x1 + x2) // 2)],
                                 self.min_depth_m, self.max_depth_m))
        return float(np.median(valid))

    def backproject(self, cx_n: float, cy_n: float, w_n: float, h_n: float, z_m: float):
        """Pinhole backprojection from normalized 2D box + metric depth -> 3D cam & robot base."""
        u = cx_n * self.img_size
        v = cy_n * self.img_size
        X_c = (u - self.cx) * z_m / self.fx
        Y_c = (v - self.cy) * z_m / self.fy
        Z_c = z_m

        p_cam = np.array([X_c, Y_c, Z_c, 1.0], dtype=np.float64)
        p_base = self.T_base_cam @ p_cam

        # Estimated physical object width/height in meters at depth z_m (for gripper aperture)
        W_m = (w_n * self.img_size) * z_m / self.fx
        H_m = (h_n * self.img_size) * z_m / self.fy
        return (float(X_c), float(Y_c), float(Z_c)), (float(p_base[0]), float(p_base[1]), float(p_base[2])), (float(W_m), float(H_m))

    def decode(
        self,
        cls_logits: np.ndarray,
        boxes: np.ndarray,
        obj_depth: np.ndarray,
        depth_map: np.ndarray,
        score_thresh: float = 0.35,
        max_dets: int = 16,
    ) -> List[RobotDetection3D]:
        """
        Decode raw model outputs (either [Q, C] or 4D [C, H5, W5]) into 3D robot targets.
        No NMS required (end-to-end Hungarian-matched DETR queries).
        """
        if cls_logits.ndim == 4:
            cls_logits = cls_logits[0]
            boxes = boxes[0]
            obj_depth = obj_depth[0]
            depth_map = depth_map[0]

        if cls_logits.ndim == 3:
            # [C, H5, W5] -> [Q, C]
            cls_logits = cls_logits.reshape(cls_logits.shape[0], -1).T
            boxes = boxes.reshape(4, -1).T
            obj_depth = obj_depth.reshape(2, -1).T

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
            z_q = float(np.clip(obj_depth[q_idx, 0] * self.max_depth_m, self.min_depth_m, self.max_depth_m))
            sigma_m = float(np.exp(np.clip(obj_depth[q_idx, 1], -3.0, 3.0)) * self.max_depth_m * 0.25)
            z_map = self.sample_box_depth_median(depth_map_m, cx_n, cy_n, w_n, h_n)

            # Uncertainty-weighted fusion between query depth and dense depth map
            w_q = 1.0 / (1.0 + sigma_m)
            z_fused = float(np.clip(w_q * z_q + (1.0 - w_q) * z_map, self.min_depth_m, self.max_depth_m))

            xyz_cam, xyz_base, size_wh = self.backproject(cx_n, cy_n, w_n, h_n, z_fused)
            cid = int(labels[q_idx])
            cname = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            dets.append(
                RobotDetection3D(
                    class_id=cid,
                    class_name=cname,
                    score=float(scores[q_idx]),
                    bbox_norm=(cx_n, cy_n, w_n, h_n),
                    depth_m=z_fused,
                    depth_query_m=z_q,
                    depth_map_m=z_map,
                    depth_sigma_m=sigma_m,
                    xyz_cam_m=xyz_cam,
                    xyz_base_m=xyz_base,
                    size_wh_m=size_wh,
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
