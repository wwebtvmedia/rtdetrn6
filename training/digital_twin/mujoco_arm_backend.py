"""
mujoco_arm_backend.py — Native MuJoCo 6-DOF Robot Arm + Eye-in-Hand Wrist Camera Simulator.

Builds a clean, self-contained MJCF XML scene with:
  - 6-DOF articulated tabletop robotic arm (base yaw, shoulder pitch, elbow pitch,
    wrist pitch, wrist roll, tool yaw) + 2-finger parallel-jaw gripper
  - Physical `<camera name="wrist_cam">` mounted DIRECTLY on the robot wrist/end-effector
  - Domain-randomized tabletop workbench & graspable 3D objects mapped to the 20
    robot-arm COCO classes (`bottle`, `cup`, `bowl`, `apple`, `orange`, `banana`,
    `sports ball`, `mouse`, `remote`, `cell phone`, `book`, `vase`, `scissors`)
  - Damped-least-squares Jacobian Inverse Kinematics (`mj_jacSite`) for smooth 3D positioning
  - Native `mujoco.Renderer` offscreen rendering (EGL GPU on Vast.ai or OSMesa fallback):
      * RGB uint8 `[H, W, 3]`
      * TRUE exact metric depth float32 `[H, W]` in meters (`enable_depth_rendering`)
      * TRUE exact pixel instance segmentation `[H, W]` (`enable_segmentation_rendering`)
      * Exact live 4x4 wrist camera pose `T_base_cam(q)` directly from `data.cam_xpos` & `data.cam_xmat`!
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

# Prefer hardware EGL on headless GPU servers (Vast.ai), fallback gracefully to osmesa/glfw
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

try:
    import mujoco  # type: ignore
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False


def build_robot_arm_mjcf(
    objects_xml: str,
    table_rgb: Tuple[float, float, float],
    fov_deg: float = 58.0,
    light_pos: Tuple[float, float, float] = (0.5, 0.2, 1.8),
) -> str:
    tr, tg, tb = table_rgb
    lx, ly, lz = light_pos
    return f"""<mujoco model="rtdetr_n6_robot_arm_cell">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" specular="0.2 0.2 0.2"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="{tr:.3f} {tg:.3f} {tb:.3f}" rgb2="{max(0.05, tr-0.06):.3f} {max(0.05, tg-0.06):.3f} {max(0.05, tb-0.06):.3f}"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" specular="0.15" shininess="0.2"/>
    <material name="arm_dark" rgba="0.18 0.20 0.24 1"/>
    <material name="arm_light" rgba="0.88 0.90 0.92 1"/>
    <material name="arm_accent" rgba="0.10 0.45 0.85 1"/>
  </asset>

  <worldbody>
    <light name="key_light" pos="{lx:.2f} {ly:.2f} {lz:.2f}" dir="{0.5-lx:.2f} {-ly:.2f} {-lz:.2f}" diffuse="0.85 0.85 0.85"/>
    <light name="fill_light" pos="-0.4 -0.6 1.4" dir="0.6 0.4 -1.0" diffuse="0.35 0.35 0.40"/>

    <!-- Workbench table top at Z = 0.0 -->
    <geom name="table_top" type="box" pos="0.50 0.0 -0.025" size="0.55 0.55 0.025" material="table_mat" friction="0.9 0.05 0.01"/>

    <!-- 6-DOF Articulated Robot Arm at origin (0, 0, 0) -->
    <body name="base_link" pos="0 0 0">
      <geom type="cylinder" pos="0 0 0.06" size="0.075 0.06" material="arm_dark"/>

      <body name="link1_yaw" pos="0 0 0.12">
        <joint name="j1_base_yaw" type="hinge" axis="0 0 1" range="-2.9 2.9" damping="2.0"/>
        <geom type="cylinder" pos="0 0 0.06" size="0.055 0.06" material="arm_light"/>

        <body name="link2_shoulder" pos="0 0 0.12">
          <joint name="j2_shoulder_pitch" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="2.0"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.36" size="0.042" material="arm_light"/>

          <body name="link3_elbow" pos="0 0 0.36">
            <joint name="j3_elbow_pitch" type="hinge" axis="0 1 0" range="-2.6 2.6" damping="2.0"/>
            <geom type="sphere" pos="0 0 0" size="0.046" material="arm_accent"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.34" size="0.036" material="arm_light"/>

            <body name="link4_wrist_pitch" pos="0 0 0.34">
              <joint name="j4_wrist_pitch" type="hinge" axis="0 1 0" range="-2.6 2.6" damping="1.0"/>
              <geom type="sphere" pos="0 0 0" size="0.036" material="arm_dark"/>

              <body name="link5_wrist_roll" pos="0 0 0.05">
                <joint name="j5_wrist_roll" type="hinge" axis="1 0 0" range="-2.6 2.6" damping="1.0"/>
                <geom type="cylinder" pos="0 0 0.03" size="0.030 0.03" material="arm_light"/>

                <body name="ee_link" pos="0 0 0.06">
                  <joint name="j6_tool_yaw" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.5"/>
                  <geom name="ee_flange" type="cylinder" pos="0 0 0.015" size="0.032 0.015" material="arm_dark"/>

                  <!-- EYE-IN-HAND CAMERA mounted directly on the robot wrist!
                       MuJoCo camera looks along local -Z; orient it to look along +Z_ee (outward along gripper)! -->
                  <camera name="wrist_cam" pos="-0.045 0.0 0.015" euler="3.14159265 0 0" fovy="{fov_deg:.2f}"/>

                  <!-- Parallel-jaw gripper fingers -->
                  <body name="finger_left" pos="0 0.035 0.055">
                    <joint name="j_grip_l" type="slide" axis="0 1 0" range="-0.032 0.025" damping="1.0"/>
                    <geom type="box" size="0.010 0.006 0.035" material="arm_accent"/>
                  </body>
                  <body name="finger_right" pos="0 -0.035 0.055">
                    <joint name="j_grip_r" type="slide" axis="0 -1 0" range="-0.032 0.025" damping="1.0"/>
                    <geom type="box" size="0.010 0.006 0.035" material="arm_accent"/>
                  </body>

                  <!-- Grasp center site between finger tips -->
                  <site name="ee_site" pos="0 0 0.085" size="0.008" rgba="1 0.2 0.2 0.6"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Dynamic Tabletop Objects -->
    {objects_xml}
  </worldbody>
</mujoco>
"""


class MuJoCoEyeInHandBackend:
    """Native MuJoCo 6-DOF robot arm + wrist camera backend."""

    def __init__(self, img_w: int, img_h: int, fov_deg: float, near_m: float, far_m: float):
        if not HAS_MUJOCO:
            raise ImportError("MuJoCo is not installed. Run `pip install mujoco`.")
        self.img_w = img_w
        self.img_h = img_h
        self.fov_deg = fov_deg
        self.near_m = near_m
        self.far_m = far_m
        self.model = None
        self.data = None
        self.renderer = None
        self.geom_id_to_obj_id: Dict[int, int] = {}
        self.obj_id_to_body_name: Dict[int, str] = {}
        self.ee_site_id = -1
        self.wrist_cam_id = -1

    def rebuild_scene(
        self,
        objects: Dict[int, object],
        table_color: Tuple[float, float, float],
        light_pos: Tuple[float, float, float] = (0.5, 0.2, 1.8),
    ) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

        parts: List[str] = []
        self.obj_id_to_body_name.clear()
        for oid, obj in objects.items():
            bname = f"obj_{oid}"
            gname = f"geom_obj_{oid}"
            self.obj_id_to_body_name[oid] = bname
            x, y, z = obj.pos_base
            dx, dy, dz = obj.size_xyz
            r, g, b = obj.color_rgb
            if obj.shape_kind == "cylinder":
                geom_tag = f'<geom name="{gname}" type="cylinder" size="{dx*0.5:.4f} {dz*0.5:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" friction="0.9 0.05 0.01"/>'
            elif obj.shape_kind == "sphere":
                geom_tag = f'<geom name="{gname}" type="sphere" size="{dx*0.5:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" friction="0.9 0.05 0.01"/>'
            else:
                geom_tag = f'<geom name="{gname}" type="box" size="{dx*0.5:.4f} {dy*0.5:.4f} {dz*0.5:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" friction="0.9 0.05 0.01"/>'

            parts.append(
                f'<body name="{bname}" pos="{x:.4f} {y:.4f} {z+0.002:.4f}" euler="0 0 {obj.yaw_rad:.4f}">'
                f'<freejoint name="fj_{oid}"/>{geom_tag}</body>'
            )

        xml = build_robot_arm_mjcf("\n    ".join(parts), table_color, self.fov_deg, light_pos)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")

        self.geom_id_to_obj_id.clear()
        for oid in objects.keys():
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_obj_{oid}")
            if gid >= 0:
                self.geom_id_to_obj_id[gid] = oid

        # Initialize arm above workspace in clean scan posture
        self.data.qpos[:6] = np.array([0.0, 0.35, 1.35, 1.44, 0.0, 0.0], dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)

        # Let tabletop objects settle naturally under gravity (keep arm frozen)
        saved_arm = self.data.qpos[:8].copy()
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)
            self.data.qpos[:8] = saved_arm
            self.data.qvel[:8] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Refresh settled object poses
        for oid, obj in objects.items():
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{oid}")
            if bid >= 0:
                obj.pos_base = self.data.xpos[bid].copy()

        self.renderer = mujoco.Renderer(self.model, height=self.img_h, width=self.img_w)

    def solve_ik_and_move(
        self,
        target_xyz: np.ndarray,
        yaw_rad: float = 0.0,
        pitch_rad: float = 0.0,
        gripper_m: float = 0.08,
    ) -> List[float]:
        """Damped-least-squares Jacobian IK moving ee_site to target_xyz with top-down approach."""
        # Target end-effector Z-axis points downward (tilted by pitch_rad)
        z_des = np.array([math.sin(pitch_rad), 0.0, -math.cos(pitch_rad)], dtype=np.float64)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        for _ in range(45):
            mujoco.mj_forward(self.model, self.data)
            cur_pos = self.data.site_xpos[self.ee_site_id].copy()
            cur_mat = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
            cur_z = cur_mat[:, 2]

            err_p = target_xyz - cur_pos
            err_r = np.cross(cur_z, z_des)
            if np.linalg.norm(err_p) < 1.5e-3 and np.linalg.norm(err_r) < 1.5e-2:
                break

            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
            J = np.vstack([jacp[:, :6], jacr[:, :6] * 0.4])  # [6, 6]
            err = np.concatenate([err_p, err_r * 0.4])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-2 * np.eye(6), err)
            self.data.qpos[:6] = np.clip(self.data.qpos[:6] + 0.65 * dq, -2.9, 2.9)

        # Align tool yaw joint cleanly
        self.data.qpos[5] = float(np.clip(yaw_rad, -3.0, 3.0))
        slide = float(np.clip((gripper_m * 0.5) - 0.035, -0.032, 0.025))
        self.data.qpos[6] = slide
        self.data.qpos[7] = slide
        mujoco.mj_forward(self.model, self.data)
        return [float(v) for v in self.data.qpos[:6]] + [0.0]

    def get_wrist_T_base_cam(self) -> np.ndarray:
        """
        Convert MuJoCo camera pose (OpenGL: +X right, +Y up, -Z forward)
        into standard OpenCV camera-to-base transform (+X right, +Y down, +Z forward).
        """
        pos = self.data.cam_xpos[self.wrist_cam_id].copy()
        R_gl = self.data.cam_xmat[self.wrist_cam_id].reshape(3, 3)
        R_cv = R_gl @ np.diag([1.0, -1.0, -1.0])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_cv
        T[:3, 3] = pos
        return T

    def render_wrist_rgbd(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Render aligned RGB, TRUE metric depth (m), exact instance seg_ids, and T_base_cam."""
        mujoco.mj_forward(self.model, self.data)
        T_base_cam = self.get_wrist_T_base_cam()

        # 1. RGB
        self.renderer.disable_depth_rendering()
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera="wrist_cam")
        rgb = self.renderer.render().copy()

        # 2. Exact metric depth in meters (MuJoCo natively returns physical meters!)
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="wrist_cam")
        depth_m = np.clip(self.renderer.render().astype(np.float32), self.near_m, self.far_m)
        self.renderer.disable_depth_rendering()

        # 3. Exact pixel instance segmentation (geom IDs -> object IDs)
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera="wrist_cam")
        seg_raw = self.renderer.render()  # [H, W, 2]: (objid, objtype)
        self.renderer.disable_segmentation_rendering()

        seg_ids = np.full((self.img_h, self.img_w), -1, dtype=np.int32)
        geom_ids = seg_raw[:, :, 0]
        obj_types = seg_raw[:, :, 1]
        is_geom = obj_types == int(mujoco.mjtObj.mjOBJ_GEOM)
        for gid, oid in self.geom_id_to_obj_id.items():
            seg_ids[(geom_ids == gid) & is_geom] = oid

        return rgb, depth_m, seg_ids, T_base_cam

    def teleport_object(self, oid: int, pos_xyz: Tuple[float, float, float]) -> None:
        jname = f"fj_{oid}"
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            qadr = self.model.jnt_qposadr[jid]
            self.data.qpos[qadr : qadr + 3] = np.array(pos_xyz, dtype=np.float64)
            mujoco.mj_forward(self.model, self.data)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
