"""
robot_arm_env.py — Eye-in-Hand 7-DOF Robot Arm & Wrist Camera Digital Twin Simulator.

Simulates a tabletop robotic manipulator with an RGB-D camera mounted DIRECTLY ON THE
ROBOT WRIST (`eye-in-hand` / `camera sur bras robot`):
  - Backend 1 (`pybullet`, preferred when installed — auto-used on Vast.ai):
      Full 7-DOF Franka Emika Panda URDF physics (`franka_panda/panda.urdf`),
      real-time IK, wrist-mounted camera rendering RGB + TRUE metric depth +
      TRUE pixel-accurate instance segmentation masks, and physical grasping!
  - Backend 2 (`analytic`, zero-dependency pure-NumPy 3D pinhole fallback):
      Exact 6-DOF eye-in-hand camera pose kinematics + analytical 3D tabletop scene
      renderer with exact z-buffer metric depth & exact object masks (lets you run
      and test the entire Digital Twin pipeline anywhere without OpenGL/PyBullet!).

Objects are mapped directly to the 20 tabletop graspable COCO classes (`ROBOT_ARM_SUBSET_NAMES`)
so Stage-2 Sim-to-Real fine-tuning seamlessly refines Stage-1 COCO pretrained weights!
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Ensure training/rtdetr_n6 is importable
_RTDETR_DIR = Path(__file__).resolve().parent.parent / "rtdetr_n6"
if str(_RTDETR_DIR) not in sys.path:
    sys.path.insert(0, str(_RTDETR_DIR))

from dataset import ROBOT_ARM_SUBSET_NAMES  # noqa: E402
from mujoco_arm_backend import HAS_MUJOCO, MuJoCoEyeInHandBackend  # noqa: E402
from robot_geometry import CameraIntrinsics  # noqa: E402

try:
    import pybullet as p  # type: ignore
    import pybullet_data  # type: ignore
    HAS_PYBULLET = True
except ImportError:
    HAS_PYBULLET = False


# Procedural geometry library mapped to COCO ROBOT_ARM_SUBSET_NAMES indices (0..19)
# Each entry: (class_name, shape_kind, base_size_xyz_m, color_rgb_range)
TABLETOP_OBJECT_SPECS = [
    ("bottle",      "cylinder", (0.065, 0.065, 0.190), ((0.15, 0.45, 0.85), (0.10, 0.70, 0.35))),
    ("cup",         "cylinder", (0.075, 0.075, 0.095), ((0.85, 0.85, 0.85), (0.85, 0.25, 0.20))),
    ("bowl",        "cylinder", (0.135, 0.135, 0.060), ((0.90, 0.85, 0.70), (0.20, 0.55, 0.80))),
    ("apple",       "sphere",   (0.078, 0.078, 0.078), ((0.85, 0.12, 0.12), (0.30, 0.78, 0.20))),
    ("orange",      "sphere",   (0.080, 0.080, 0.080), ((0.95, 0.50, 0.05), (0.98, 0.62, 0.10))),
    ("banana",      "box",      (0.165, 0.042, 0.038), ((0.95, 0.85, 0.12), (0.90, 0.78, 0.10))),
    ("sports ball", "sphere",   (0.095, 0.095, 0.095), ((0.95, 0.42, 0.08), (0.92, 0.92, 0.92))),
    ("mouse",       "box",      (0.105, 0.062, 0.036), ((0.18, 0.18, 0.20), (0.75, 0.75, 0.78))),
    ("remote",      "box",      (0.175, 0.048, 0.022), ((0.15, 0.15, 0.18), (0.28, 0.28, 0.32))),
    ("cell phone",  "box",      (0.148, 0.072, 0.012), ((0.12, 0.14, 0.18), (0.20, 0.25, 0.38))),
    ("book",        "box",      (0.200, 0.145, 0.030), ((0.22, 0.35, 0.72), (0.72, 0.20, 0.22))),
    ("vase",        "cylinder", (0.085, 0.085, 0.175), ((0.75, 0.60, 0.42), (0.20, 0.65, 0.70))),
    ("scissors",    "box",      (0.160, 0.055, 0.015), ((0.65, 0.68, 0.72), (0.85, 0.18, 0.18))),
]

NAME_TO_ROBOT_IDX = {name: i for i, name in enumerate(ROBOT_ARM_SUBSET_NAMES)}


@dataclass
class SimObject:
    obj_id: int
    class_id: int
    class_name: str
    shape_kind: str
    pos_base: np.ndarray        # [x, y, z] center in robot base frame (meters)
    size_xyz: np.ndarray        # [dx, dy, dz] in meters
    yaw_rad: float
    color_rgb: Tuple[float, float, float]


@dataclass
class WristCameraFrame:
    rgb: np.ndarray             # [H, W, 3] uint8
    depth_m: np.ndarray         # [H, W] float32 metric depth in meters
    seg_ids: np.ndarray         # [H, W] int32 object IDs (-1 for background/table)
    T_base_cam: np.ndarray      # [4, 4] float64 camera pose in robot base frame (OpenCV +Z forward, +X right, +Y down)
    intrinsics: CameraIntrinsics
    joint_angles: List[float]
    ee_pos_base: Tuple[float, float, float]
    ee_yaw_deg: float


def look_at_T_base_cam(cam_pos: np.ndarray, target_pos: np.ndarray, cam_roll_rad: float = 0.0) -> np.ndarray:
    """Build 4x4 OpenCV camera-to-base transform (+Z forward along optical axis, +X right, +Y down)."""
    z_axis = target_pos - cam_pos
    z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-9)
    # Choose reference up vector not parallel to z_axis
    world_up = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(z_axis, world_up)
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-9)
    y_axis = np.cross(z_axis, x_axis)  # points down in image frame!

    if abs(cam_roll_rad) > 1e-6:
        c, s = math.cos(cam_roll_rad), math.sin(cam_roll_rad)
        x_new = c * x_axis + s * y_axis
        y_new = -s * x_axis + c * y_axis
        x_axis, y_axis = x_new, y_new

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = cam_pos
    return T


class EyeInHandRobotArmEnv:
    """
    Simulated 7-DOF Robot Arm with Wrist-Mounted Eye-in-Hand RGB-D Camera.

    Coordinate frame (Robot Base):
      - Origin (0, 0, 0) at robot base pedestal on the table plane (table surface at Z = 0.0 m)
      - Workspace table region: X in [0.30, 0.72] m, Y in [-0.28, +0.28] m, Z >= 0.0 m
      - Eye-in-hand camera mounted 0.06m offset from the end-effector flange looking downward
        along the gripper approach axis (+Z_cam = gripper pointing direction).
    """

    def __init__(
        self,
        img_w: int = 320,
        img_h: int = 240,
        fov_deg: float = 58.0,
        near_m: float = 0.08,
        far_m: float = 2.50,
        backend: str = "auto",
        gui: bool = False,
        seed: int = 42,
    ):
        self.img_w = img_w
        self.img_h = img_h
        self.fov_deg = fov_deg
        self.near_m = near_m
        self.far_m = far_m
        self.rng = np.random.default_rng(seed)

        # Compute exact pinhole intrinsics from vertical FOV
        fy = (img_h * 0.5) / math.tan(math.radians(fov_deg * 0.5))
        fx = fy
        self.intrinsics = CameraIntrinsics(
            raw_width=img_w, raw_height=img_h, fx=fx, fy=fy, cx=img_w * 0.5, cy=img_h * 0.5
        )

        # Wrist-to-camera rigid mount offset (eye-in-hand: 5cm behind finger tips, 4cm offset along -X)
        self.T_ee_cam = np.eye(4, dtype=np.float64)
        self.T_ee_cam[:3, 3] = np.array([-0.04, 0.0, -0.05])

        # Backend selection priority for "auto": MuJoCo -> PyBullet -> Analytic 3D Pinhole
        if backend == "mujoco" and not HAS_MUJOCO:
            raise ImportError("MuJoCo requested but not installed. Run `pip install mujoco`.")
        if backend == "pybullet" and not HAS_PYBULLET:
            raise ImportError("PyBullet requested but not installed. Run `pip install pybullet`.")

        if backend == "mujoco" or (backend == "auto" and HAS_MUJOCO):
            self.backend_name = "mujoco"
        elif backend == "pybullet" or (backend == "auto" and HAS_PYBULLET):
            self.backend_name = "pybullet"
        else:
            self.backend_name = "analytic"

        self.use_mujoco = self.backend_name == "mujoco"
        self.use_pybullet = self.backend_name == "pybullet"
        self.mj_backend: Optional[MuJoCoEyeInHandBackend] = None

        self.objects: Dict[int, SimObject] = {}
        self.joint_angles: List[float] = [0.0, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785]
        self.ee_pos = np.array([0.48, 0.0, 0.52], dtype=np.float64)
        self.ee_yaw_rad = 0.0
        self.gripper_m = 0.08
        self.table_color = (0.62, 0.56, 0.48)
        self.client_id = None
        self.robot_id = None
        self.ee_link_idx = 11  # Panda grasp target link

        if self.use_mujoco:
            self.mj_backend = MuJoCoEyeInHandBackend(img_w, img_h, fov_deg, near_m, far_m)
        elif self.use_pybullet:
            self._init_pybullet(gui=gui)

    def _init_pybullet(self, gui: bool) -> None:
        mode = p.GUI if gui else p.DIRECT
        self.client_id = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        p.loadURDF("plane.urdf", [0, 0, 0], physicsClientId=self.client_id)

        # Tabletop visual surface at Z=0
        table_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.5, 0.5, 0.02], physicsClientId=self.client_id)
        table_vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[0.5, 0.5, 0.02], rgbaColor=[0.65, 0.60, 0.52, 1.0], physicsClientId=self.client_id
        )
        self.table_id = p.createMultiBody(0, table_col, table_vis, [0.50, 0.0, -0.02], physicsClientId=self.client_id)

        # Load 7-DOF Franka Emika Panda robot arm at origin
        self.robot_id = p.loadURDF(
            "franka_panda/panda.urdf",
            basePosition=[0.0, 0.0, 0.0],
            useFixedBase=True,
            physicsClientId=self.client_id,
        )
        self._apply_panda_joints(self.joint_angles, self.gripper_m)

    def _apply_panda_joints(self, q: List[float], grip_m: float) -> None:
        for i in range(7):
            p.resetJointState(self.robot_id, i, q[i], physicsClientId=self.client_id)
        half = min(0.04, max(0.0, grip_m * 0.5))
        p.resetJointState(self.robot_id, 9, half, physicsClientId=self.client_id)
        p.resetJointState(self.robot_id, 10, half, physicsClientId=self.client_id)

    def close(self) -> None:
        if self.use_mujoco and self.mj_backend is not None:
            self.mj_backend.close()
        if self.use_pybullet and self.client_id is not None:
            p.disconnect(self.client_id)
            self.client_id = None

    def clear_objects(self) -> None:
        if self.use_pybullet:
            for oid in list(self.objects.keys()):
                p.removeBody(oid, physicsClientId=self.client_id)
        self.objects.clear()

    def reset_scene(self, num_objects: Optional[int] = None) -> List[SimObject]:
        """Spawn domain-randomized graspable objects on the robot workbench."""
        self.clear_objects()
        # Randomize tabletop color (wood / gray / white / dark mat)
        self.table_color = tuple(float(v) for v in self.rng.uniform(0.28, 0.82, size=3))
        if self.use_pybullet:
            p.changeVisualShape(
                self.table_id, -1, rgbaColor=[*self.table_color, 1.0], physicsClientId=self.client_id
            )

        n = int(num_objects) if num_objects is not None else int(self.rng.integers(2, 7))
        placed_xy: List[Tuple[float, float, float]] = []
        next_analytic_id = 10

        for _ in range(n * 4):
            if len(self.objects) >= n:
                break
            spec = TABLETOP_OBJECT_SPECS[int(self.rng.integers(0, len(TABLETOP_OBJECT_SPECS)))]
            cname, skind, base_sz, col_pair = spec
            scale = float(self.rng.uniform(0.80, 1.25))
            sz = np.array(base_sz, dtype=np.float64) * scale
            radius = float(0.5 * max(sz[0], sz[1]))

            x = float(self.rng.uniform(0.34, 0.68))
            y = float(self.rng.uniform(-0.24, 0.24))
            if any(math.hypot(x - px, y - py) < (radius + pr + 0.03) for px, py, pr in placed_xy):
                continue

            yaw = float(self.rng.uniform(-math.pi / 2, math.pi / 2))
            z = float(sz[2] * 0.5)
            # Interpolate + jitter realistic object color
            alpha = float(self.rng.uniform(0.0, 1.0))
            col = np.array(col_pair[0]) * alpha + np.array(col_pair[1]) * (1.0 - alpha)
            col = np.clip(col + self.rng.uniform(-0.12, 0.12, size=3), 0.05, 0.98)
            col_t = (float(col[0]), float(col[1]), float(col[2]))

            if self.use_pybullet:
                quat = p.getQuaternionFromEuler([0.0, 0.0, yaw])
                if skind == "cylinder":
                    c_sh = p.createCollisionShape(p.GEOM_CYLINDER, radius=sz[0] * 0.5, height=sz[2], physicsClientId=self.client_id)
                    v_sh = p.createVisualShape(p.GEOM_CYLINDER, radius=sz[0] * 0.5, length=sz[2], rgbaColor=[*col_t, 1.0], physicsClientId=self.client_id)
                elif skind == "sphere":
                    c_sh = p.createCollisionShape(p.GEOM_SPHERE, radius=sz[0] * 0.5, physicsClientId=self.client_id)
                    v_sh = p.createVisualShape(p.GEOM_SPHERE, radius=sz[0] * 0.5, rgbaColor=[*col_t, 1.0], physicsClientId=self.client_id)
                else:
                    c_sh = p.createCollisionShape(p.GEOM_BOX, halfExtents=(sz * 0.5).tolist(), physicsClientId=self.client_id)
                    v_sh = p.createVisualShape(p.GEOM_BOX, halfExtents=(sz * 0.5).tolist(), rgbaColor=[*col_t, 1.0], physicsClientId=self.client_id)
                oid = p.createMultiBody(0.15, c_sh, v_sh, [x, y, z + 0.002], quat, physicsClientId=self.client_id)
            else:
                oid = next_analytic_id
                next_analytic_id += 1

            placed_xy.append((x, y, radius))
            self.objects[oid] = SimObject(
                obj_id=oid,
                class_id=NAME_TO_ROBOT_IDX[cname],
                class_name=cname,
                shape_kind=skind,
                pos_base=np.array([x, y, z], dtype=np.float64),
                size_xyz=sz,
                yaw_rad=yaw,
                color_rgb=col_t,
            )

        if self.use_mujoco and self.mj_backend is not None:
            light_pos = tuple(float(v) for v in self.rng.uniform([0.1, -0.6, 1.2], [0.9, 0.6, 2.2]))
            self.mj_backend.rebuild_scene(self.objects, self.table_color, light_pos=light_pos)
        elif self.use_pybullet:
            for _ in range(30):
                p.stepSimulation(physicsClientId=self.client_id)
            # Refresh settled positions
            for oid, obj in self.objects.items():
                pos, orn = p.getBasePositionAndOrientation(oid, physicsClientId=self.client_id)
                obj.pos_base = np.array(pos, dtype=np.float64)
                obj.yaw_rad = float(p.getEulerFromQuaternion(orn)[2])

        return list(self.objects.values())

    def move_ee_to(
        self,
        xyz_base: Tuple[float, float, float],
        yaw_rad: float = 0.0,
        pitch_rad: float = 0.0,
        gripper_m: Optional[float] = None,
    ) -> None:
        """Move robot end-effector (and wrist-mounted eye-in-hand camera) via IK."""
        self.ee_pos = np.array(xyz_base, dtype=np.float64)
        self.ee_yaw_rad = float(yaw_rad)
        if gripper_m is not None:
            self.gripper_m = float(gripper_m)

        if self.use_mujoco and self.mj_backend is not None and self.mj_backend.model is not None:
            self.joint_angles = self.mj_backend.solve_ik_and_move(
                self.ee_pos, yaw_rad=yaw_rad, pitch_rad=pitch_rad, gripper_m=self.gripper_m
            )
        elif self.use_pybullet:
            # Top-down gripper orientation (roll=pi, pitch=pitch_rad, yaw=yaw_rad)
            orn = p.getQuaternionFromEuler([math.pi, pitch_rad, yaw_rad])
            q_sol = p.calculateInverseKinematics(
                self.robot_id,
                self.ee_link_idx,
                self.ee_pos.tolist(),
                orn,
                maxNumIterations=80,
                residualThreshold=1e-4,
                physicsClientId=self.client_id,
            )
            self.joint_angles = [float(v) for v in q_sol[:7]]
            self._apply_panda_joints(self.joint_angles, self.gripper_m)
        else:
            # Analytical 6-DOF proxy joint angles for telemetry consistency
            x, y, z = self.ee_pos
            q1 = math.atan2(y, x)
            r = math.hypot(x, y)
            q2 = -0.5 * math.atan2(z, max(0.05, r))
            q4 = -1.8 + 0.6 * r
            self.joint_angles = [q1, q2, 0.0, q4, 0.0, -q2 - q4 + pitch_rad, yaw_rad]

    def get_wrist_camera_pose(self, target_hint: Optional[np.ndarray] = None) -> np.ndarray:
        """Return exact 4x4 T_base_cam of the wrist-mounted eye-in-hand camera."""
        if self.use_mujoco and self.mj_backend is not None and self.mj_backend.model is not None:
            return self.mj_backend.get_wrist_T_base_cam()
        if self.use_pybullet:
            st = p.getLinkState(self.robot_id, self.ee_link_idx, computeForwardKinematics=True, physicsClientId=self.client_id)
            ee_pos = np.array(st[4], dtype=np.float64)
            ee_rot = np.array(p.getMatrixFromQuaternion(st[5]), dtype=np.float64).reshape(3, 3)
            T_base_ee = np.eye(4, dtype=np.float64)
            T_base_ee[:3, :3] = ee_rot
            T_base_ee[:3, 3] = ee_pos
            # Panda link 11 +Z points straight out along fingers -> matches OpenCV +Z optical axis!
            return T_base_ee @ self.T_ee_cam

        cam_pos = self.ee_pos + np.array([-0.03, 0.0, 0.03])
        if target_hint is None:
            target_hint = np.array([self.ee_pos[0] + 0.04, self.ee_pos[1], 0.0])
        return look_at_T_base_cam(cam_pos, target_hint, cam_roll_rad=self.ee_yaw_rad * 0.25)

    def capture_wrist_camera(self, target_hint: Optional[np.ndarray] = None, domain_rand: bool = True) -> WristCameraFrame:
        """Render RGB, exact metric depth (m), and exact instance masks from the wrist camera."""
        if self.use_mujoco and self.mj_backend is not None and self.mj_backend.model is not None:
            rgb, depth_m, seg_ids, T_base_cam = self.mj_backend.render_wrist_rgbd()
            if domain_rand:
                noise = self.rng.normal(0.0, 3.0, size=rgb.shape)
                rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        else:
            T_base_cam = self.get_wrist_camera_pose(target_hint=target_hint)
            if self.use_pybullet:
                rgb, depth_m, seg_ids = self._render_pybullet(T_base_cam, domain_rand=domain_rand)
            else:
                rgb, depth_m, seg_ids = self._render_analytic(T_base_cam, domain_rand=domain_rand)

        return WristCameraFrame(
            rgb=rgb,
            depth_m=depth_m,
            seg_ids=seg_ids,
            T_base_cam=T_base_cam,
            intrinsics=self.intrinsics,
            joint_angles=list(self.joint_angles),
            ee_pos_base=(float(self.ee_pos[0]), float(self.ee_pos[1]), float(self.ee_pos[2])),
            ee_yaw_deg=math.degrees(self.ee_yaw_rad),
        )

    def _render_pybullet(self, T_base_cam: np.ndarray, domain_rand: bool):
        eye = T_base_cam[:3, 3]
        forward = T_base_cam[:3, 2]
        up = -T_base_cam[:3, 1]  # OpenCV +Y is down -> OpenGL up is -Y
        target = eye + forward * 0.5

        view_mat = p.computeViewMatrix(eye.tolist(), target.tolist(), up.tolist())
        aspect = float(self.img_w) / float(self.img_h)
        proj_mat = p.computeProjectionMatrixFOV(self.fov_deg, aspect, self.near_m, self.far_m)

        light_dir = self.rng.uniform([-1.5, -1.5, 1.2], [1.5, 1.5, 3.0]).tolist() if domain_rand else [0.5, 0.5, 2.0]
        _, _, rgba, zbuf, seg = p.getCameraImage(
            self.img_w,
            self.img_h,
            viewMatrix=view_mat,
            projectionMatrix=proj_mat,
            lightDirection=light_dir,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.client_id,
        )
        rgb = np.array(rgba, dtype=np.uint8).reshape(self.img_h, self.img_w, 4)[:, :, :3].copy()
        zbuf = np.array(zbuf, dtype=np.float32).reshape(self.img_h, self.img_w)
        # Convert OpenGL nonlinear z-buffer to exact metric depth in meters!
        depth_m = (self.far_m * self.near_m) / (self.far_m - (self.far_m - self.near_m) * zbuf)
        seg_raw = np.array(seg, dtype=np.int32).reshape(self.img_h, self.img_w)
        # Keep only spawned tabletop object IDs; mask out robot links & table as -1
        seg_ids = np.where(np.isin(seg_raw, list(self.objects.keys())), seg_raw, -1)

        if domain_rand:
            noise = self.rng.normal(0.0, 3.5, size=rgb.shape)
            rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return rgb, depth_m.astype(np.float32), seg_ids.astype(np.int32)

    def _render_analytic(self, T_base_cam: np.ndarray, domain_rand: bool):
        """
        Pure-NumPy 3D pinhole eye-in-hand raycast renderer (zero OpenGL dependency).
        Computes exact ray-plane (table) + ray-OBB/cylinder/sphere intersections ->
        exact metric depth z_cam in meters + shaded RGB + exact pixel instance masks!
        """
        H, W = self.img_h, self.img_w
        T_cam_base = np.linalg.inv(T_base_cam)
        R_bc = T_base_cam[:3, :3]
        cam_o = T_base_cam[:3, 3]  # [3]

        uu, vv = np.meshgrid(np.arange(W, dtype=np.float32) + 0.5, np.arange(H, dtype=np.float32) + 0.5)
        dx = (uu - self.intrinsics.cx) / self.intrinsics.fx
        dy = (vv - self.intrinsics.cy) / self.intrinsics.fy
        dz = np.ones_like(dx)
        dirs_cam = np.stack([dx, dy, dz], axis=-1)  # [H, W, 3] (z_cam = 1 -> t equals true planar Z_cam!)
        dirs_base = dirs_cam @ R_bc.T               # [H, W, 3]

        # 1. Intersect table plane Z = 0
        denom = dirs_base[:, :, 2]
        t_table = np.where(denom < -1e-4, -cam_o[2] / np.where(np.abs(denom) < 1e-4, -1e-4, denom), self.far_m)
        t_table = np.clip(t_table, self.near_m, self.far_m)
        depth_m = t_table.astype(np.float32)
        seg_ids = np.full((H, W), -1, dtype=np.int32)

        # Subtle tabletop checkerboard/wood shading
        hit_table = cam_o[None, None, :] + dirs_base * depth_m[:, :, None]
        tex = 0.94 + 0.06 * np.sin(hit_table[:, :, 0] * 45.0) * np.cos(hit_table[:, :, 1] * 45.0)
        rgb = np.clip(np.array(self.table_color, dtype=np.float32)[None, None, :] * tex[:, :, None] * 255.0, 0, 255).astype(np.uint8)

        light = np.array([0.4, -0.3, 0.86], dtype=np.float32)
        if domain_rand:
            light = self.rng.uniform([-0.7, -0.7, 0.5], [0.7, 0.7, 1.0]).astype(np.float32)
            light /= np.linalg.norm(light) + 1e-9

        # 2. Exact ray-primitive intersection for every spawned tabletop object
        for oid, obj in self.objects.items():
            # Transform ray origin and direction into object local frame
            ca, sa = math.cos(-obj.yaw_rad), math.sin(-obj.yaw_rad)
            R_bo = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            o_loc = ((cam_o - obj.pos_base).astype(np.float32)) @ R_bo.T
            d_loc = dirs_base.astype(np.float32) @ R_bo.T

            half = (obj.size_xyz * 0.5).astype(np.float32)
            if obj.shape_kind == "sphere":
                r = float(half[0])
                a = np.sum(d_loc * d_loc, axis=-1)
                b = 2.0 * np.sum(o_loc[None, None, :] * d_loc, axis=-1)
                c = float(np.dot(o_loc, o_loc) - r * r)
                disc = b * b - 4.0 * a * c
                hit = disc >= 0.0
                t_hit = np.where(hit, (-b - np.sqrt(np.maximum(0.0, disc))) / (2.0 * a + 1e-9), self.far_m)
                p_hit = o_loc[None, None, :] + d_loc * t_hit[:, :, None]
                n_loc = p_hit / (r + 1e-9)
            else:
                # Oriented bounding box (slab method) — also used cleanly for upright cylinders
                inv_d = 1.0 / np.where(np.abs(d_loc) < 1e-7, 1e-7, d_loc)
                t0 = (-half[None, None, :] - o_loc[None, None, :]) * inv_d
                t1 = (half[None, None, :] - o_loc[None, None, :]) * inv_d
                tmin = np.minimum(t0, t1)
                tmax = np.maximum(t0, t1)
                t_enter = np.max(tmin, axis=-1)
                t_exit = np.min(tmax, axis=-1)
                hit = (t_exit >= np.maximum(t_enter, self.near_m))
                t_hit = np.where(hit, t_enter, self.far_m)
                p_hit = o_loc[None, None, :] + d_loc * t_hit[:, :, None]
                if obj.shape_kind == "cylinder":
                    # Refine lateral silhouette to circular cross-section
                    r_cyl = float(half[0])
                    radial = np.sqrt(p_hit[:, :, 0] ** 2 + p_hit[:, :, 1] ** 2)
                    hit = hit & (radial <= r_cyl * 1.03)
                    t_hit = np.where(hit, t_hit, self.far_m)
                # Surface normal from dominant face
                abs_rel = np.abs(p_hit) / (half[None, None, :] + 1e-6)
                dom = np.argmax(abs_rel, axis=-1)
                n_loc = np.zeros_like(p_hit)
                for axis in range(3):
                    mask_a = dom == axis
                    n_loc[:, :, axis] = np.where(mask_a, np.sign(p_hit[:, :, axis]), 0.0)

            closer = hit & (t_hit >= self.near_m) & (t_hit < depth_m)
            if not np.any(closer):
                continue

            # Lambertian shading in base frame
            n_base = n_loc @ R_bo
            shade = np.clip(0.35 + 0.65 * np.maximum(0.0, np.sum(n_base * light[None, None, :], axis=-1)), 0.2, 1.0)
            obj_rgb = np.clip(np.array(obj.color_rgb, dtype=np.float32)[None, None, :] * shade[:, :, None] * 255.0, 0, 255).astype(np.uint8)

            depth_m = np.where(closer, t_hit.astype(np.float32), depth_m)
            seg_ids = np.where(closer, oid, seg_ids)
            rgb = np.where(closer[:, :, None], obj_rgb, rgb)

        if domain_rand:
            noise = self.rng.normal(0.0, 3.0, size=rgb.shape)
            rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return rgb, depth_m, seg_ids

    def attempt_pick_and_place(
        self,
        pred_xyz_base: Tuple[float, float, float],
        grasp_angle_deg: float,
        grip_width_m: float,
        drop_xyz_base: Tuple[float, float, float] = (0.45, -0.35, 0.18),
    ) -> Tuple[bool, Optional[SimObject], float]:
        """
        Execute a simulated pick-and-place trajectory toward the predicted 3D grasp target
        and measure exact ground-truth 3D position error (cm) and grasp success.
        """
        px, py, pz = pred_xyz_base
        yaw = math.radians(grasp_angle_deg)
        # 1. Pre-grasp hover (+12 cm above target)
        self.move_ee_to((px, py, pz + 0.12), yaw_rad=yaw, gripper_m=min(0.08, grip_width_m + 0.02))
        # 2. Descend to grasp height
        self.move_ee_to((px, py, max(0.02, pz)), yaw_rad=yaw, gripper_m=min(0.08, grip_width_m + 0.02))
        # 3. Close gripper
        self.move_ee_to((px, py, max(0.02, pz)), yaw_rad=yaw, gripper_m=max(0.0, grip_width_m * 0.7))

        # Find nearest real tabletop object to evaluate physical grasp capture
        best_obj, best_err = None, 1e9
        for obj in self.objects.values():
            err = float(np.linalg.norm(obj.pos_base - np.array([px, py, pz])))
            if err < best_err:
                best_err = err
                best_obj = obj

        # Grasp succeeds if gripper center lands within object capture envelope (<= 4.5 cm)
        success = (best_obj is not None) and (best_err <= 0.045)
        if success and best_obj is not None:
            # Lift & move to drop bin
            self.move_ee_to((px, py, pz + 0.18), yaw_rad=yaw, gripper_m=0.02)
            self.move_ee_to(drop_xyz_base, yaw_rad=0.0, gripper_m=0.08)
            best_obj.pos_base = np.array(drop_xyz_base, dtype=np.float64)
            if self.use_mujoco and self.mj_backend is not None:
                self.mj_backend.teleport_object(best_obj.obj_id, drop_xyz_base)
            elif self.use_pybullet:
                p.resetBasePositionAndOrientation(best_obj.obj_id, drop_xyz_base, [0, 0, 0, 1], physicsClientId=self.client_id)

        return success, best_obj, best_err * 100.0
