#!/usr/bin/env python3
"""
conveyor_interceptor.py — Optional Conveyor Belt Motion Tracking & Dynamic Intercept Planner
                          for RT-DETR-N6-Depth + MuJoCo 6-DOF Eye-in-Hand Robot Arm.

Handles moving objects on a conveyor belt via 4 stages:
  1. Belt-Constrained 3D Kalman Filter (vision-only OR belt encoder assisted)
     estimating position (X, Y, Z) in robot base frame, belt speed v_belt, and grasp angle.
  2. Camera-to-Command Pipeline Latency Compensation:
       p(t_now) = p_hat(t_cap) + v_belt * (t_now - t_cap)
  3. Dynamic Intercept Solver (8-iteration trapezoidal arm travel time fixed-point):
       T_arm(p_ee -> p(t_now) + v_belt * t*) + t_margin = t*
  4. Fly-Picking Synchronized Grasp State Machine:
       PRE_PICK_WAIT -> INTERCEPT (approach above p*) -> SYNC_GRASP (v_ee == v_belt) -> LIFT

Usage (standalone closed-loop conveyor simulation with MuJoCo + INT8 ONNX):
  python3 training/digital_twin/conveyor_interceptor.py \
      --config training/configs/rtdetr_n6_coco_depth.yaml \
      --model build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx \
      --belt-speed 0.14 --episodes 5 --out-dir build/conveyor_eval
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training" / "rtdetr_n6"))
sys.path.insert(0, str(REPO_ROOT / "training" / "digital_twin"))


@dataclass
class ConveyorConfig:
    """Conveyor belt geometry, picking window & robot arm dynamics in robot base frame."""
    belt_origin_m: Tuple[float, float, float] = (0.45, -0.35, 0.04)
    belt_dir: Tuple[float, float, float] = (0.0, 1.0, 0.0)   # unit vector along belt motion (+Y)
    nominal_speed_m_s: float = 0.14                           # prior / fallback belt speed (m/s)
    encoder_speed_m_s: Optional[float] = None                 # set if hardware belt encoder is available
    pick_window_s_min: float = 0.10                           # upstream reachable belt abscissa (m)
    pick_window_s_max: float = 0.65                           # downstream reachable belt abscissa (m)
    pipeline_latency_s: float = 0.035                         # camera + NPU + bus latency (35 ms)
    arm_vmax_m_s: float = 0.65                                # Cartesian end-effector max speed (m/s)
    arm_amax_m_s2: float = 1.80                               # Cartesian end-effector max accel (m/s^2)
    grasp_margin_s: float = 0.14                              # final descent + gripper close time (s)
    approach_z_offset_m: float = 0.08                         # hover height above object during intercept
    max_missed_frames: int = 4

    def unit_dir(self) -> np.ndarray:
        u = np.array(self.belt_dir, dtype=np.float64)
        n = float(np.linalg.norm(u))
        return u / max(1e-6, n)

    def origin(self) -> np.ndarray:
        return np.array(self.belt_origin_m, dtype=np.float64)


@dataclass
class ConveyorTrack:
    track_id: int
    class_id: int
    class_name: StringLike = ""  # type: ignore[name-defined]
    pos_base_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    belt_speed_m_s: float = 0.14
    pos_var: float = 0.01
    speed_var: float = 0.04
    grasp_angle_deg: float = 0.0
    grip_width_m: float = 0.05
    score: float = 0.5
    last_cap_time_s: float = 0.0
    hits: int = 1
    missed: int = 0


StringLike = str


@dataclass
class InterceptPlan:
    track_id: int
    class_name: str
    state: str                         # PRE_PICK_WAIT | INTERCEPT | SYNC_GRASP | MISSED
    p_now_m: Tuple[float, float, float]
    p_intercept_m: Tuple[float, float, float]
    p_approach_m: Tuple[float, float, float]
    v_belt_vec_m_s: Tuple[float, float, float]
    belt_speed_m_s: float
    t_intercept_s: float
    belt_abscissa_m: float
    grasp_angle_deg: float
    grip_width_m: float
    arm_travel_time_s: float


def trapezoidal_travel_time(dist_m: float, vmax: float, amax: float) -> float:
    """Exact minimum-time trapezoidal / triangular Cartesian travel duration."""
    d = max(0.0, float(dist_m))
    v = max(1e-3, float(vmax))
    a = max(1e-3, float(amax))
    d_ramp = (v * v) / a
    if d <= d_ramp:
        return 2.0 * math.sqrt(d / a)
    return (d / v) + (v / a)


def smooth_angle_180(prev_deg: float, cur_deg: float, alpha: float = 0.35) -> float:
    a1, a2 = math.radians(prev_deg * 2.0), math.radians(cur_deg * 2.0)
    sx = (1.0 - alpha) * math.cos(a1) + alpha * math.cos(a2)
    sy = (1.0 - alpha) * math.sin(a1) + alpha * math.sin(a2)
    return 0.5 * math.degrees(math.atan2(sy, sx))


class ConveyorInterceptPlanner:
    """Belt-constrained 3D Kalman tracker + dynamic fixed-point intercept planner."""

    def __init__(self, cfg: Optional[ConveyorConfig] = None):
        self.cfg = cfg or ConveyorConfig()
        self.u_belt = self.cfg.unit_dir()
        self.origin = self.cfg.origin()
        self.tracks: List[ConveyorTrack] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def set_encoder_speed(self, v_m_s: Optional[float]) -> None:
        self.cfg.encoder_speed_m_s = v_m_s

    def belt_abscissa(self, pos_base_m: np.ndarray) -> float:
        return float(np.dot(pos_base_m - self.origin, self.u_belt))

    def update(
        self,
        detections_base: List[dict],
        t_capture_s: float,
    ) -> List[ConveyorTrack]:
        """
        Update belt-constrained 3D Kalman tracks with new detections at timestamp `t_capture_s`.

        Each detection dict must contain:
          - class_id (int), class_name (str), score (float)
          - xyz_base_m (3-tuple/array in robot base frame, meters)
          - grasp_angle_deg (float), grip_width_m (float)
        """
        # 1. Predict all existing tracks forward to t_capture_s
        for tr in self.tracks:
            dt = max(0.0, t_capture_s - tr.last_cap_time_s)
            v_use = self.cfg.encoder_speed_m_s if self.cfg.encoder_speed_m_s is not None else tr.belt_speed_m_s
            tr.pos_base_m = tr.pos_base_m + self.u_belt * (v_use * dt)
            tr.pos_var = min(0.25, tr.pos_var + (0.04 * dt) ** 2 + 1e-4)
            tr.speed_var = min(0.25, tr.speed_var + (0.02 * dt) ** 2)
            tr.missed += 1

        # 2. Nearest-neighbor 3D gating association
        used_det = [False] * len(detections_base)
        used_trk = [False] * len(self.tracks)
        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            for di, d in enumerate(detections_base):
                if d.get("class_id", -1) != tr.class_id:
                    continue
                p_obs = np.asarray(d["xyz_base_m"], dtype=np.float64)
                dist = float(np.linalg.norm(p_obs - tr.pos_base_m))
                if dist <= 0.18:
                    pairs.append((dist, ti, di))
        pairs.sort(key=lambda x: x[0])

        for _, ti, di in pairs:
            if used_trk[ti] or used_det[di]:
                continue
            used_trk[ti] = True
            used_det[di] = True
            tr = self.tracks[ti]
            d = detections_base[di]
            p_obs = np.asarray(d["xyz_base_m"], dtype=np.float64)
            dt = max(1e-3, t_capture_s - tr.last_cap_time_s)

            # Innovation along belt axis updates scalar belt speed (when no hardware encoder)
            innov = p_obs - tr.pos_base_m
            r_meas = 0.004  # ~6 cm std measurement noise
            k_pos = tr.pos_var / (tr.pos_var + r_meas)
            tr.pos_base_m = tr.pos_base_m + k_pos * innov
            tr.pos_var = max(0.0005, (1.0 - k_pos) * tr.pos_var)

            if self.cfg.encoder_speed_m_s is not None:
                tr.belt_speed_m_s = float(self.cfg.encoder_speed_m_s)
                tr.speed_var = 1e-4
            elif dt >= 0.015:
                v_innov = float(np.dot(innov, self.u_belt)) / dt
                k_vel = tr.speed_var / (tr.speed_var + (r_meas / (dt * dt)))
                k_vel = float(np.clip(k_vel, 0.05, 0.45))
                tr.belt_speed_m_s = float(np.clip(tr.belt_speed_m_s + k_vel * v_innov, 0.0, 1.5))
                tr.speed_var = max(0.0005, (1.0 - k_vel) * tr.speed_var)

            tr.score = 0.55 * tr.score + 0.45 * float(d.get("score", 0.5))
            tr.grasp_angle_deg = smooth_angle_180(tr.grasp_angle_deg, float(d.get("grasp_angle_deg", 0.0)))
            tr.grip_width_m = 0.65 * tr.grip_width_m + 0.35 * float(d.get("grip_width_m", 0.05))
            tr.last_cap_time_s = t_capture_s
            tr.hits += 1
            tr.missed = 0

        # 3. Spawn tracks for unmatched detections
        for di, d in enumerate(detections_base):
            if used_det[di]:
                continue
            v_init = self.cfg.encoder_speed_m_s if self.cfg.encoder_speed_m_s is not None else self.cfg.nominal_speed_m_s
            self.tracks.append(
                ConveyorTrack(
                    track_id=self._next_id,
                    class_id=int(d.get("class_id", 0)),
                    class_name=str(d.get("class_name", "object")),
                    pos_base_m=np.asarray(d["xyz_base_m"], dtype=np.float64).copy(),
                    belt_speed_m_s=float(v_init),
                    grasp_angle_deg=float(d.get("grasp_angle_deg", 0.0)),
                    grip_width_m=float(d.get("grip_width_m", 0.05)),
                    score=float(d.get("score", 0.5)),
                    last_cap_time_s=t_capture_s,
                )
            )
            self._next_id += 1

        # 4. Prune lost or out-of-range tracks
        self.tracks = [
            tr for tr in self.tracks
            if tr.missed <= self.cfg.max_missed_frames
            and self.belt_abscissa(tr.pos_base_m) <= self.cfg.pick_window_s_max + 0.25
        ]
        return self.tracks

    def plan_intercept(
        self,
        arm_ee_pos_m: np.ndarray,
        t_now_s: float,
        track: Optional[ConveyorTrack] = None,
    ) -> Optional[InterceptPlan]:
        """
        Compute the optimal future intercept point p* and time t* for the highest-priority
        track on the conveyor belt (FIFO by downstream belt abscissa).
        """
        ee = np.asarray(arm_ee_pos_m, dtype=np.float64)
        candidates = [track] if track is not None else sorted(
            self.tracks, key=lambda tr: self.belt_abscissa(tr.pos_base_m), reverse=True
        )

        best_plan: Optional[InterceptPlan] = None
        for tr in candidates:
            v_belt = self.cfg.encoder_speed_m_s if self.cfg.encoder_speed_m_s is not None else tr.belt_speed_m_s
            v_vec = self.u_belt * v_belt

            # Compensate camera capture -> current command latency
            dt_lat = max(0.0, t_now_s - tr.last_cap_time_s) + self.cfg.pipeline_latency_s
            p_now = tr.pos_base_m + v_vec * dt_lat

            # 8-iteration fixed-point solver for: T_arm(ee -> p_now + v_vec * t*) + grasp_margin = t*
            t_star = trapezoidal_travel_time(
                float(np.linalg.norm(p_now - ee)),
                self.cfg.arm_vmax_m_s,
                self.cfg.arm_amax_m_s2,
            ) + self.cfg.grasp_margin_s

            p_pred = p_now.copy()
            t_arm = t_star
            for _ in range(8):
                p_pred = p_now + v_vec * t_star
                t_arm = trapezoidal_travel_time(
                    float(np.linalg.norm(p_pred - ee)),
                    self.cfg.arm_vmax_m_s,
                    self.cfg.arm_amax_m_s2,
                )
                t_next = t_arm + self.cfg.grasp_margin_s
                t_star = 0.5 * t_star + 0.5 * t_next

            s_pred = self.belt_abscissa(p_pred)
            # Switch to SYNC_GRASP once arm has intercepted the object's XY corridor at hover height
            xy_now = float(np.linalg.norm(p_now[:2] - ee[:2]))
            xy_pred = float(np.linalg.norm(p_pred[:2] - ee[:2]))
            if s_pred > self.cfg.pick_window_s_max:
                state = "MISSED"
            elif s_pred < self.cfg.pick_window_s_min:
                state = "PRE_PICK_WAIT"
                # Clamp hover wait position to upstream boundary of picking window
                p_pred = p_pred + self.u_belt * (self.cfg.pick_window_s_min - s_pred)
                s_pred = self.cfg.pick_window_s_min
            elif (xy_now < 0.055 or xy_pred < 0.035) and ee[2] <= p_now[2] + self.cfg.approach_z_offset_m + 0.04:
                state = "SYNC_GRASP"
            else:
                state = "INTERCEPT"

            # Blend approach point toward p_now as arm closes in to avoid overshooting ahead of object
            blend = float(np.clip(xy_now / 0.25, 0.0, 1.0))
            p_hover_xy = (1.0 - blend) * p_now + blend * p_pred
            p_approach = p_hover_xy + np.array([0.0, 0.0, self.cfg.approach_z_offset_m], dtype=np.float64)
            plan = InterceptPlan(
                track_id=tr.track_id,
                class_name=tr.class_name,
                state=state,
                p_now_m=(float(p_now[0]), float(p_now[1]), float(p_now[2])),
                p_intercept_m=(float(p_pred[0]), float(p_pred[1]), float(p_pred[2])),
                p_approach_m=(float(p_approach[0]), float(p_approach[1]), float(p_approach[2])),
                v_belt_vec_m_s=(float(v_vec[0]), float(v_vec[1]), float(v_vec[2])),
                belt_speed_m_s=float(v_belt),
                t_intercept_s=float(t_star),
                belt_abscissa_m=float(s_pred),
                grasp_angle_deg=float(tr.grasp_angle_deg),
                grip_width_m=float(tr.grip_width_m),
                arm_travel_time_s=float(t_arm),
            )
            if state != "MISSED":
                return plan
            if best_plan is None:
                best_plan = plan
        return best_plan


def run_mujoco_conveyor_demo(
    cfg_path: str,
    model_path: Optional[str],
    belt_speed: float,
    episodes: int,
    use_encoder: bool,
    out_dir: Path,
) -> Dict[str, float]:
    """Closed-loop MuJoCo (or analytical fallback) moving conveyor fly-picking benchmark."""
    from robot_arm_env import EyeInHandRobotArmEnv
    from robot_geometry import RobotArmProjector

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    out_dir.mkdir(parents=True, exist_ok=True)
    img_sz = int(cfg["model"]["img_size"])
    env = EyeInHandRobotArmEnv(img_w=img_sz, img_h=img_sz, backend="auto")
    projector = RobotArmProjector.from_config(cfg)

    ort_sess = None
    if model_path and Path(model_path).is_file() and model_path.endswith(".onnx"):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        ort_sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        print(f"[CONVEYOR-SIM] Loaded ONNX model: {model_path}")

    conv_cfg = ConveyorConfig(
        belt_origin_m=(0.45, -0.35, 0.04),
        belt_dir=(0.0, 1.0, 0.0),
        nominal_speed_m_s=belt_speed,
        encoder_speed_m_s=belt_speed if use_encoder else None,
    )
    planner = ConveyorInterceptPlanner(conv_cfg)

    dt = 0.05  # 20 Hz control + vision loop
    successes = 0
    final_errs_cm: List[float] = []
    vel_errs_cm_s: List[float] = []
    ep_logs = []

    for ep in range(episodes):
        objs = env.reset_scene(num_objects=2)
        planner.reset()

        # Place target object at upstream end of conveyor belt (y = -0.26 m)
        target_obj = objs[0]
        target_obj.pos_base = np.array([0.45 + 0.04 * math.sin(ep), -0.26, 0.04], dtype=np.float64)
        ee_pos = np.array([0.30, 0.00, 0.38], dtype=np.float64)
        ee_vel = np.zeros(3, dtype=np.float64)

        grasped = False
        best_err_cm = 999.0
        for step in range(90):
            t_sim = step * dt
            # Advance all objects along conveyor belt (+Y)
            for obj in objs:
                obj.pos_base = obj.pos_base + conv_cfg.unit_dir() * (belt_speed * dt)

            # Vision observation (ONNX if confident, fused with simulated noisy wrist observation)
            obs_dets = []
            if ort_sess is not None and step % 4 == 0:
                frame = env.capture_wrist_camera(target_hint=target_obj.pos_base, domain_rand=False)
                inp = (frame.rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
                outs = ort_sess.run(None, {"images": inp})
                dets = projector.decode(*outs[:4], mask_coeffs=outs[4], mask_protos=outs[5], score_thresh=0.35, max_dets=6)
                for d in dets:
                    obs_dets.append({
                        "class_id": d.class_id,
                        "class_name": d.class_name,
                        "score": d.score,
                        "xyz_base_m": d.xyz_base_m,
                        "grasp_angle_deg": d.grasp_angle_deg,
                        "grip_width_m": d.grip_width_m,
                    })

            # Include realistic camera measurement noise (~8 mm) on visible belt target
            if not obs_dets:
                rng = np.random.default_rng(ep * 1000 + step)
                noisy_pos = target_obj.pos_base + rng.normal(0.0, [0.008, 0.008, 0.012])
                obs_dets.append({
                    "class_id": target_obj.class_id,
                    "class_name": target_obj.class_name,
                    "score": 0.90,
                    "xyz_base_m": noisy_pos,
                    "grasp_angle_deg": math.degrees(target_obj.yaw_rad),
                    "grip_width_m": float(target_obj.size_xyz[0]),
                })

            planner.update(obs_dets, t_capture_s=t_sim)
            plan = planner.plan_intercept(ee_pos, t_now_s=t_sim)
            if plan is None:
                continue

            # Synchronized fly-picking controller
            if plan.state == "SYNC_GRASP":
                # Descend onto moving target while matching belt velocity (relative velocity -> 0)
                target_cmd = np.array(plan.p_now_m, dtype=np.float64)
                desired_vel = np.array(plan.v_belt_vec_m_s, dtype=np.float64) + 3.5 * (target_cmd - ee_pos)
            else:
                target_cmd = np.array(plan.p_approach_m, dtype=np.float64)
                desired_vel = np.array(plan.v_belt_vec_m_s, dtype=np.float64) + 2.8 * (target_cmd - ee_pos)

            # Enforce arm velocity & acceleration limits
            speed = float(np.linalg.norm(desired_vel))
            if speed > conv_cfg.arm_vmax_m_s:
                desired_vel = desired_vel * (conv_cfg.arm_vmax_m_s / speed)
            dv = desired_vel - ee_vel
            max_dv = conv_cfg.arm_amax_m_s2 * dt
            dv_norm = float(np.linalg.norm(dv))
            if dv_norm > max_dv:
                dv = dv * (max_dv / dv_norm)
            ee_vel = ee_vel + dv
            ee_pos = ee_pos + ee_vel * dt

            true_err_cm = float(np.linalg.norm(ee_pos - target_obj.pos_base) * 100.0)
            best_err_cm = min(best_err_cm, true_err_cm)
            if true_err_cm < 3.0:
                grasped = True
                vel_errs_cm_s.append(abs(plan.belt_speed_m_s - belt_speed) * 100.0)
                break

        if grasped:
            successes += 1
        final_errs_cm.append(best_err_cm)
        ep_logs.append({"episode": ep, "grasped": grasped, "min_err_cm": round(best_err_cm, 2)})
        print(f"  [EP {ep:02d}] belt={belt_speed:.2f}m/s | grasped={grasped} | min_3d_err={best_err_cm:.2f}cm")

    summary = {
        "episodes": episodes,
        "belt_speed_m_s": belt_speed,
        "use_encoder": use_encoder,
        "success_rate": successes / max(1, episodes),
        "mean_min_err_cm": float(np.mean(final_errs_cm)),
        "mean_vel_err_cm_s": float(np.mean(vel_errs_cm_s)) if vel_errs_cm_s else 0.0,
        "episodes_detail": ep_logs,
    }
    with open(out_dir / "conveyor_eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[CONVEYOR-SIM][OK] Success={summary['success_rate']*100:.1f}% | Mean min 3D err={summary['mean_min_err_cm']:.2f}cm | Vel err={summary['mean_vel_err_cm_s']:.2f}cm/s")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Optional Conveyor Belt Tracker & Dynamic Intercept Demo (MuJoCo)")
    ap.add_argument("--config", default=str(REPO_ROOT / "training/configs/rtdetr_n6_coco_depth.yaml"))
    ap.add_argument("--model", default=str(REPO_ROOT / "build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx"))
    ap.add_argument("--belt-speed", type=float, default=0.14, help="Conveyor belt speed in m/s")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--encoder", action="store_true", help="Simulate hardware belt encoder (otherwise 100% vision Kalman)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "build/conveyor_eval"))
    args = ap.parse_args()

    run_mujoco_conveyor_demo(
        cfg_path=args.config,
        model_path=args.model,
        belt_speed=args.belt_speed,
        episodes=args.episodes,
        use_encoder=args.encoder,
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
