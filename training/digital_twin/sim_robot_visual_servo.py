#!/usr/bin/env python3
"""
sim_robot_visual_servo.py — Closed-Loop Eye-in-Hand Robot Arm Visual Servoing
                            + Microsoft Azure Digital Twins Telemetry Simulator.

Simulates the FULL perception-to-action loop with the camera mounted on the robot arm wrist:
  1. Spawns tabletop objects on the workbench (PyBullet Franka Panda 7-DOF or analytic 3D).
  2. Moves robot wrist camera to scan pose above workspace.
  3. Runs RT-DETR-N6-Depth (PyTorch .pt, FP32 .onnx, OR the EXACT quantized INT8 .onnx!)
     on the wrist camera RGB stream -> extracts 2D box, 64x64 shape mask, PCA grasp angle,
     gripper aperture, and metric depth Z.
  4. Uses live robot arm Forward Kinematics `T_base_cam(q)` to project the detected target
     from the moving wrist camera into the Robot Base Frame `(X_base, Y_base, Z_base)`.
  5. Commands IK visual servoing -> pre-grasp -> wrist yaw alignment -> grasp -> lift -> drop!
  6. Publishes live DTDL v3 Digital Twin telemetry to Microsoft Azure Digital Twins
     (when `AZURE_DT_URL` is set) and to `<out-dir>/twin_telemetry.jsonl`.

Usage:
  python3 training/digital_twin/sim_robot_visual_servo.py \
      --config training/configs/rtdetr_n6_digital_twin_finetune.yaml \
      --model /workspace/runs/rtdetr_n6_digital_twin/export_n6/rtdetr_n6_depth_int8.onnx \
      --episodes 10 --out-dir /tmp/sim_servo_eval
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List

import numpy as np
import yaml
from PIL import Image, ImageDraw

_RTDETR_DIR = Path(__file__).resolve().parent.parent / "rtdetr_n6"
if str(_RTDETR_DIR) not in sys.path:
    sys.path.insert(0, str(_RTDETR_DIR))

from azure_dt_bridge import AzureDigitalTwinsBridge  # noqa: E402
from dataset import ROBOT_ARM_SUBSET_NAMES  # noqa: E402
from robot_arm_env import EyeInHandRobotArmEnv  # noqa: E402
from robot_geometry import RobotArmProjector  # noqa: E402
from test_camera_pc import ModelRunner, render_overlay  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-Loop Eye-in-Hand Robot Arm Simulator + Azure Digital Twins")
    ap.add_argument("--config", type=str, default="training/configs/rtdetr_n6_digital_twin_finetune.yaml")
    ap.add_argument("--model", type=str, required=True, help="Path to .pt, FP32 .onnx, or INT8 .onnx model")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--score-thresh", type=float, default=0.25)
    ap.add_argument("--backend", choices=["auto", "pybullet", "analytic"], default="auto")
    ap.add_argument("--gui", action="store_true", help="Open PyBullet 3D GUI window")
    ap.add_argument("--out-dir", type=str, default="remote_runs/sim_visual_servo")
    ap.add_argument("--twin-id", type=str, default="STM32N6_RobotArm_01")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = ModelRunner(args.model, cfg)
    img_size = int(cfg["model"]["img_size"])
    max_depth_m = float(cfg["model"]["max_depth_m"])
    min_depth_m = float(cfg["model"].get("min_depth_m", 0.08))
    class_names = runner.class_names or list(ROBOT_ARM_SUBSET_NAMES)

    env = EyeInHandRobotArmEnv(img_w=320, img_h=240, far_m=max_depth_m, backend=args.backend, gui=args.gui, seed=77)
    adt = AzureDigitalTwinsBridge(
        twin_id=args.twin_id,
        local_log_path=str(out_dir / "twin_telemetry.jsonl"),
        model_version=Path(args.model).name,
    )

    print(f"[SIM] Backend={'pybullet (Franka Panda)' if env.use_pybullet else 'analytic (3D Pinhole)'} | Model={Path(args.model).name}")

    successes = 0
    errors_cm: List[float] = []
    episode_logs = []

    try:
        for ep in range(args.episodes):
            objs = env.reset_scene(num_objects=3)
            # Move eye-in-hand wrist camera to tabletop scan pose
            env.move_ee_to((0.46, 0.0, 0.62), yaw_rad=0.0, pitch_rad=0.0, gripper_m=0.08)
            frame = env.capture_wrist_camera(target_hint=np.array([0.50, 0.0, 0.03]), domain_rand=False)

            # Build projector dynamically from LIVE wrist camera pose T_base_cam(q)!
            projector = RobotArmProjector(
                intrinsics=frame.intrinsics,
                T_base_cam=frame.T_base_cam,
                img_size=img_size,
                max_depth_m=max_depth_m,
                min_depth_m=min_depth_m,
                class_names=class_names,
            )

            # Run RT-DETR-N6-Depth on wrist camera frame
            rgb_net = np.array(Image.fromarray(frame.rgb).resize((img_size, img_size), Image.BILINEAR), dtype=np.uint8)
            inp = (rgb_net.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            cls_l, boxes, obj_d, dmap, m_coeff, m_proto = runner.infer(inp)

            dets = projector.decode(
                cls_l, boxes, obj_d, dmap,
                mask_coeffs=m_coeff, mask_protos=m_proto,
                score_thresh=args.score_thresh,
                max_dets=8,
                keep_masks=True,
            )

            # Save wrist-camera overlay frame
            canvas = render_overlay(rgb_net, dmap, dets, fps=30.0, model_tag=f"EP{ep:02d}_WRIST_CAM")
            Image.fromarray(canvas).save(out_dir / f"ep{ep:02d}_scan.png")

            if not dets:
                print(f"[EP {ep:02d}] No target above score>={args.score_thresh} (GT objects: {[o.class_name for o in objs]})")
                adt.publish_state("NoTarget", frame.joint_angles, frame.ee_pos_base, frame.ee_yaw_deg, env.gripper_m, None)
                continue

            # Select highest-confidence graspable target and command robot arm IK!
            tgt = dets[0]
            adt.publish_state(
                "Approaching",
                frame.joint_angles,
                frame.ee_pos_base,
                frame.ee_yaw_deg,
                env.gripper_m,
                {
                    "class_name": tgt.class_name,
                    "score": round(tgt.score, 4),
                    "x_base_m": round(tgt.xyz_base_m[0], 4),
                    "y_base_m": round(tgt.xyz_base_m[1], 4),
                    "z_base_m": round(tgt.xyz_base_m[2], 4),
                    "depth_m": round(tgt.depth_m, 4),
                    "depth_sigma_m": round(tgt.depth_sigma_m, 4),
                    "grasp_angle_deg": round(tgt.grasp_angle_deg, 2),
                    "grip_width_m": round(tgt.grip_width_m, 4),
                },
            )

            ok, nearest_obj, err_cm = env.attempt_pick_and_place(
                tgt.xyz_base_m, tgt.grasp_angle_deg, tgt.grip_width_m
            )
            errors_cm.append(err_cm)
            if ok:
                successes += 1

            adt.publish_state(
                "GraspSuccess" if ok else "GraspMissed",
                env.joint_angles,
                (float(env.ee_pos[0]), float(env.ee_pos[1]), float(env.ee_pos[2])),
                math.degrees(env.ee_yaw_rad),
                env.gripper_m,
                None,
            )

            print(
                f"[EP {ep:02d}] {'GRASP OK  ' if ok else 'GRASP MISS'} | "
                f"pred={tgt.class_name}({tgt.score:.2f}) BASE=({tgt.xyz_base_m[0]:+.3f},{tgt.xyz_base_m[1]:+.3f},{tgt.xyz_base_m[2]:+.3f})m "
                f"Z={tgt.depth_m:.3f}m ANG={tgt.grasp_angle_deg:+.1f}deg GRIP={tgt.grip_width_m*100:.1f}cm | "
                f"3D_err={err_cm:.1f}cm (nearest GT={nearest_obj.class_name if nearest_obj else 'none'})"
            )
            episode_logs.append(
                {
                    "episode": ep,
                    "success": ok,
                    "err_3d_cm": round(err_cm, 2),
                    "pred_class": tgt.class_name,
                    "pred_xyz_base_m": list(tgt.xyz_base_m),
                    "gt_nearest_class": nearest_obj.class_name if nearest_obj else None,
                }
            )
    finally:
        env.close()

    summary = {
        "episodes": args.episodes,
        "grasp_successes": successes,
        "grasp_success_rate": round(successes / max(1, args.episodes), 4),
        "mean_3d_err_cm": round(float(np.mean(errors_cm)), 2) if errors_cm else None,
        "results": episode_logs,
    }
    with open(out_dir / "sim_eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[SUMMARY] Grasp success: {successes}/{args.episodes} | Mean 3D err: {summary['mean_3d_err_cm']} cm | Telemetry -> {out_dir / 'twin_telemetry.jsonl'}")


if __name__ == "__main__":
    main()
