# Microsoft Digital Twin + Eye-in-Hand Robot Arm Simulator (Stage-2 Sim-to-Real)

## Architecture: 2-Stage Training (COCO 2017 -> Eye-in-Hand Robot Arm Digital Twin)

1. **Stage 1 — Real-World Visual Pretraining (COCO 2017 + Depth Anything V2)**
   * Learns rich natural textures, lighting invariance, 20 graspable object categories, instance shape masks, and metric depth priors on Vast.ai.
2. **Stage 2 — Eye-in-Hand Robot Arm Digital Twin Fine-Tuning (`training/digital_twin/`)**
   * Uses **MuJoCo (`mujoco_arm_backend.py`)** as the primary physics + native offscreen EGL/OSMesa RGB-D renderer (with PyBullet & pure-NumPy 3D fallbacks) simulating a **6-DOF articulated robot arm + parallel-jaw gripper** with a physical `<camera name="wrist_cam">` mounted directly on the robot wrist (`eye-in-hand`).
   * Generates **exact ground-truth metric depth (0.08–2.50 m)** + **exact pixel shape masks** + **live forward kinematics `T_base_cam(q)`** from real wrist approach trajectories (high overview -> mid approach -> close pre-grasp).
   * Streams **Microsoft Azure Digital Twins (DTDL v3)** telemetry (`dtdl/robot_arm_cell.json`) via `azure_dt_bridge.py` (supports live `AZURE_DT_URL` cloud sync, optional Microsoft AirSim/Project AirSim RPC camera adapter, and automatic offline JSONL logging).

## Files

* `dtdl/robot_arm_cell.json` — Official Microsoft Azure Digital Twins DTDL v3 interface model
* `azure_dt_bridge.py` — Azure Digital Twins SDK telemetry publisher + AirSim camera bridge
* `robot_arm_env.py` — 7-DOF robot arm + wrist-mounted eye-in-hand RGB-D simulator (`pybullet` + `analytic` fallback)
* `generate_sim_dataset.py` — Generates COCO-compatible eye-in-hand RGB + 16-bit mm exact depth + polygon mask dataset
* `sim_robot_visual_servo.py` — Closed-loop eye-in-hand visual servoing & pick-and-place simulator using `.pt` or **quantized INT8 `.onnx`**
* `run_stage2_sim_finetune.sh` — Automated Stage-2 fine-tuning & evaluation script for Vast.ai

## Quick Commands

```bash
# 1. Generate local/Vast.ai Eye-in-Hand Digital Twin dataset
python3 training/digital_twin/generate_sim_dataset.py \
    --out /workspace/datasets/robot_digital_twin --num-train 3000 --num-val 300

# 2. Run full Stage-2 fine-tuning after Stage-1 COCO best.pt finishes on Vast.ai
bash training/digital_twin/run_stage2_sim_finetune.sh

# 3. Test closed-loop robot arm pick-and-place with the quantized INT8 ONNX (+ Azure Digital Twins)
#    (set AZURE_DT_URL=https://<your-instance>.api.<region>.digitaltwins.azure.net for live cloud sync)
python3 training/digital_twin/sim_robot_visual_servo.py \
    --config training/configs/rtdetr_n6_digital_twin_finetune.yaml \
    --model /workspace/runs/rtdetr_n6_digital_twin/export_n6/rtdetr_n6_depth_int8.onnx \
    --episodes 10 --out-dir remote_runs/sim_eval
```
