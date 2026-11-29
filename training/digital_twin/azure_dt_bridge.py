"""
azure_dt_bridge.py — Microsoft Azure Digital Twins (DTDL v3) & Project AirSim Bridge.

Capabilities:
  1. AzureDigitalTwinsBridge:
     - Uploads `dtdl/robot_arm_cell.json` (DTDL v3) and upserts the robot arm Digital Twin
       when `AZURE_DT_URL` is configured (`azure-digitaltwins-core` + `azure-identity`).
     - Streams real-time joint angles, wrist camera pose, end-effector pose, and
       RT-DETR-N6-Depth 3D grasp detections (`x, y, z, angle, grip_width`).
     - Automatically records identical DTDL-compliant JSONL telemetry locally when
       offline (no Azure credentials needed for local/Vast.ai training & simulation!).
  2. AirSimCameraBridge:
     - Optional adapter to pull live RGB + DepthPlanar + Segmentation frames from
       Microsoft AirSim / Project AirSim over RPC (`airsim` Python client) when an
       Unreal Engine AirSim instance is running.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DTDL_PATH = Path(__file__).resolve().parent / "dtdl" / "robot_arm_cell.json"


class AzureDigitalTwinsBridge:
    """Streams robot arm + eye-in-hand camera state to Microsoft Azure Digital Twins (or local JSONL)."""

    def __init__(
        self,
        twin_id: str = "STM32N6_RobotArm_01",
        azure_url: Optional[str] = None,
        local_log_path: Optional[str] = None,
        model_version: str = "rtdetr_n6_depth_int8",
    ):
        self.twin_id = twin_id
        self.azure_url = azure_url or os.getenv("AZURE_DT_URL")
        self.local_log_path = Path(local_log_path) if local_log_path else None
        self.model_version = model_version
        self.adt_client = None

        if self.local_log_path:
            self.local_log_path.parent.mkdir(parents=True, exist_ok=True)

        if self.azure_url:
            self._init_azure_client()

    def _init_azure_client(self) -> None:
        try:
            from azure.digitaltwins.core import DigitalTwinsClient
            from azure.identity import DefaultAzureCredential

            self.adt_client = DigitalTwinsClient(self.azure_url, DefaultAzureCredential())
            if DTDL_PATH.exists():
                with open(DTDL_PATH, "r") as f:
                    model_def = json.load(f)
                try:
                    self.adt_client.create_models([model_def])
                except Exception:
                    pass  # Model already exists on ADT instance
            self.adt_client.upsert_digital_twin(
                self.twin_id,
                {
                    "$dtId": self.twin_id,
                    "$metadata": {"$model": "dtmi:rtdetrn6:RobotArmVisionCell;1"},
                    "operational_status": "Running",
                    "model_version": self.model_version,
                    "camera_mount": "eye_in_hand",
                },
            )
            print(f"[ADT] Connected to Microsoft Azure Digital Twins: {self.azure_url} (twin={self.twin_id})")
        except Exception as exc:
            print(f"[ADT][WARN] Could not connect to Azure Digital Twins ({exc}); logging locally only.")
            self.adt_client = None

    def publish_state(
        self,
        status: str,
        joint_angles_rad: List[float],
        ee_xyz_m: Tuple[float, float, float],
        ee_yaw_deg: float,
        gripper_m: float,
        target_3d: Optional[Dict] = None,
    ) -> None:
        q = list(joint_angles_rad) + [0.0] * max(0, 7 - len(joint_angles_rad))
        payload = {
            "timestamp": round(time.time(), 4),
            "twin_id": self.twin_id,
            "model_dtmi": "dtmi:rtdetrn6:RobotArmVisionCell;1",
            "operational_status": status,
            "joint_angles_rad": {f"q{i+1}": round(float(q[i]), 5) for i in range(7)},
            "end_effector_pose": {
                "x_m": round(float(ee_xyz_m[0]), 4),
                "y_m": round(float(ee_xyz_m[1]), 4),
                "z_m": round(float(ee_xyz_m[2]), 4),
                "yaw_deg": round(float(ee_yaw_deg), 2),
                "gripper_m": round(float(gripper_m), 4),
            },
            "detected_grasp_target": target_3d,
        }

        if self.local_log_path:
            with open(self.local_log_path, "a") as f:
                f.write(json.dumps(payload) + "\n")

        if self.adt_client is not None:
            try:
                patch = [{"op": "replace", "path": "/operational_status", "value": status}]
                self.adt_client.update_digital_twin(self.twin_id, patch)
                self.adt_client.publish_telemetry(self.twin_id, payload)
            except Exception as exc:
                print(f"[ADT][WARN] Telemetry publish failed: {exc}")


class AirSimCameraBridge:
    """
    Optional bridge for Microsoft AirSim / Project AirSim (Unreal Engine).
    Pulls aligned RGB, DepthPlanar (meters), and Segmentation mask from an
    AirSim camera mounted on a robot arm / vehicle.
    """

    def __init__(self, ip: str = "127.0.0.1", port: int = 41451, camera_name: str = "wrist_cam"):
        import airsim  # type: ignore

        self.airsim = airsim
        self.camera_name = camera_name
        self.client = airsim.VehicleClient(ip=ip, port=port)
        self.client.confirmConnection()

    def capture_rgbd(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        as_mod = self.airsim
        responses = self.client.simGetImages(
            [
                as_mod.ImageRequest(self.camera_name, as_mod.ImageType.Scene, False, False),
                as_mod.ImageRequest(self.camera_name, as_mod.ImageType.DepthPlanar, True, False),
                as_mod.ImageRequest(self.camera_name, as_mod.ImageType.Segmentation, False, False),
            ]
        )
        rgb_r, dep_r, seg_r = responses
        h, w = rgb_r.height, rgb_r.width
        rgb = np.frombuffer(rgb_r.image_data_uint8, dtype=np.uint8).reshape(h, w, 3)[:, :, ::-1].copy()
        depth_m = np.array(dep_r.image_data_float, dtype=np.float32).reshape(dep_r.height, dep_r.width)
        seg = np.frombuffer(seg_r.image_data_uint8, dtype=np.uint8).reshape(seg_r.height, seg_r.width, 3)
        seg_id = seg[:, :, 0].astype(np.int32) + 256 * seg[:, :, 1].astype(np.int32)
        return rgb, depth_m, seg_id
