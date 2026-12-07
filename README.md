# RT-DETR-N6-Depth — Robotics Object Detection, Shape Masks & Metric Depth for STM32N6, PC & Android

**RT-DETR-N6-Depth (`RTDETRN6Depth`)** is an end-to-end robotics perception stack designed from the ground up for the **STM32N6570-DK Neural-ART NPU** (4.91M parameters, 100% 4D static INT8 QDQ operators, **0 pure-SW epochs**, **0 B PSRAM spill**).

From a single RGB camera frame (`256×256`), the model jointly predicts **6 NPU-native 4D outputs**:
1. **20 Robot-Graspable Object Classes** (`cls_logits [1, 20, 8, 8]`, NMS-free Hungarian-matched DETR queries)
2. **2D Bounding Boxes** (`boxes [1, 4, 8, 8]`)
3. **Per-Object Metric Depth & Uncertainty** (`obj_depth [1, 2, 8, 8]` — MonoDETR Laplacian uncertainty $(z, \log\sigma)$)
4. **Dense Metric Depth Map** (`depth_map [1, 1, 64, 64]` — FastDepth multi-scale decoder)
5. **Prototype Instance Shape Mask Coefficients & Prototypes** (`mask_coeffs [1, 16, 8, 8]`, `mask_protos [1, 16, 64, 64]`) for **PCA grasp orientation ($\theta$)**, **minor-axis gripper width**, and **3D robot-base $(X, Y, Z)$ back-projection**.

The **exact same Static INT8 QDQ ONNX graph** (`rtdetr_n6_depth_int8.onnx`) runs identically across:
- **PC live webcam / video** (ONNX Runtime CPU, ~50–60 FPS)
- **STM32N6570-DK Neural-ART NPU** (`stedgeai 4.0` + IMX335/DCMIPP/ISP camera firmware)
- **Android real-camera app** (CameraX + ONNX Runtime Mobile + Multi-Frame Temporal Video Fusion)

---

## Repository Layout

```text
rtdetrn6/
├── training/
│   ├── configs/                     # Stage 1 (COCO+Depth) & Stage 2 (Digital Twin MuJoCo) YAML configs
│   ├── rtdetr_n6/                   # PyTorch model, losses, dataset, trainer, exporter, PC tester, benchmarks, HF uploader
│   ├── digital_twin/                # MuJoCo 6-DOF eye-in-hand robot arm simulator + Microsoft Azure Digital Twins (DTDL v3)
│   ├── scripts/                     # Vast.ai supervision, convergence analysis & checkpoint backup tools
│   ├── training_scenarios/          # Pluggable automated training scenario runners
│   ├── vast_rtdetr_setup.sh         # Remote Vast.ai dependency & MuJoCo EGL bootstrap
│   ├── vast_rtdetr_train.sh         # Remote tmux pipeline (Stage 1 COCO -> Export -> Stage 2 MuJoCo)
│   └── vast_rtdetr_launch_remote.py # One-command Vast.ai remote uploader & launcher
├── scripts/                         # Local download, ONNX test, ST Edge AI 4.0 compile, STM32N6 build/sign/flash/debug & Android APK build
├── stm32n6_app/                     # STM32N6570-DK bare-metal C camera + ISP + Neural-ART NPU firmware (`APP_MODE=rtdetr`)
├── android_app/                     # Real-camera Kotlin Android app (CameraX + ONNX INT8 + Temporal Video Fusion)
├── profiles/                        # ST Edge AI 4.0 Neural-ART memory pool & compiler profiles
├── firmware/                        # Signed Template XIP FSBL (`Template_XIP_FSBL_trusted.bin`)
└── fsbl/                            # STM32N6 first-stage bootloader sources
```

---

## Installation & Prerequisites

### 1. Clone & Python Environment (Training, ONNX Export & PC Inference)

Requires **Python 3.10+** (verified on Python 3.13) and a POSIX shell (`bash`).

```bash
git clone https://github.com/wwebtvmedia/rtdetrn6.git
cd rtdetrn6

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r training/requirements_rtdetr.txt
```

Optional dependencies for **Stage 2 MuJoCo eye-in-hand simulation**, **Azure Digital Twins**, and **STM32N6 UART monitoring**:

```bash
# MuJoCo 6-DOF robot arm simulator + Azure Digital Twins SDK
pip install -r training/digital_twin/requirements_digital_twin.txt

# Optional: serial monitor & external OOD benchmark dataset loader
pip install pyserial datasets
```

For headless GPU rendering in MuJoCo, install EGL system libraries and export `MUJOCO_GL=egl`:
```bash
sudo apt-get update && sudo apt-get install -y libegl1-mesa-dev libgl1-mesa-glx libgles2-mesa-dev
export MUJOCO_GL=egl
```

### 2. STM32N6570-DK Toolchain & SDK (Optional — Embedded NPU Deployment)

To compile, sign, and flash the bare-metal camera + NPU firmware onto the **STM32N6570-DK** board:

| Component | Default Path in Scripts | Purpose |
|---|---|---|
| **STM32CubeIDE / CubeProgrammer** | `/opt/st/stm32cubeide_2.1.1/.../tools/bin` | `STM32_Programmer_CLI`, `STM32_SigningTool_CLI`, and `MX66UW1G45G_STM32N6570-DK.stldr` |
| **ST Edge AI Core 4.0** | `/home/pc/opt/ST/STEdgeAI/4.0` | `stedgeai` compiler & Neural-ART runtime (`Middlewares/ST/AI`) |
| **STM32CubeN6 Firmware Package** | `/home/pc/sby/STM32CubeN6` | STM32N6 HAL, BSP (`STM32N6570-DK`), IMX335 driver & ISP library |
| **ARM GNU Toolchain** | `/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi` | `arm-none-eabi-gcc` cross-compiler (`Cortex-M55`) |

If your local install locations differ, update `scripts/stm32n6_config.sh` and `stm32n6_app/Makefile` (or override `TOOLCHAIN_DIR`, `STM32CUBE_DIR`, and `STEDGEAI` in your environment).

**Hardware setup (STM32N6570-DK):**
1. Connect the **ST-LINK V3** USB-C port (`CN6`) to your PC (provides SWD + `/dev/ttyACM0` UART @ `115200` baud).
2. Verify the board is detected before flashing:
   ```bash
   ./scripts/n6_board_state.sh
   ```
3. Flash FSBL (`0x70000000`), signed RT-DETR firmware (`0x70100000`), and Neural-ART NPU weights (`0x71000000`):
   ```bash
   # Option A: Full download -> export -> compile -> flash pipeline
   ./scripts/download_test_compile_n6.sh --from local --flash

   # Option B: Flash already-built RT-DETR artifacts over SWD (HOTPLUG chunked)
   ./scripts/flash_block_hotplug.sh firmware/Template_XIP_FSBL_trusted.bin 0x70000000
   ./scripts/flash_block_hotplug.sh st_ai_output_rtdetr_n6/rtdetr_n6_atonbuf.xSPI2.raw 0x71000000
   ./scripts/flash_block_hotplug.sh build/rtdetr_n6_cam_trusted.bin 0x70100000

   # Verify flash headers and inspect UART telemetry
   ./scripts/n6_check_flash.sh
   ```
4. For XIP boot from NOR flash, ensure `BOOT1 = 0` (`SW1` Pin 2 `OFF`) and press **NRST** (or reset over SWD). If SWD mass-erase (`-e all`) is needed, switch `BOOT1 = 1` (`SW1` Pin 2 `ON`) first, then switch back to `BOOT1 = 0` to run.

### 3. Android App Prerequisites (Optional — Mobile Camera Deployment)

Requires **JDK 17+**, **Android SDK** (`ANDROID_HOME`, default `/home/pc/Android/Sdk`), and `adb` (`platform-tools`) with USB debugging enabled on the target phone:

```bash
export ANDROID_HOME=/home/pc/Android/Sdk
./scripts/build_android_apk.sh --install
```

---

## Quick Start

```bash
# 1. Monitor Vast.ai training, pull checkpoints & check convergence (100% standalone, no AI needed)
./scripts/watch_vast_rtdetr.sh status
./scripts/watch_vast_rtdetr.sh start

# 2. Download latest best.pt (from Vast.ai or Hugging Face), export FP32+INT8 ONNX,
#    run PC inference test, compile STM32N6 NPU weights & build signed camera firmware:
./scripts/download_test_compile_n6.sh --from vast

# 3. Same + live PC webcam test + build real-camera Android APK:
./scripts/download_test_compile_n6.sh --from vast --live --android

# 4. Run external unseen verification benchmark (NYU Depth V2 real Kinect + held-out COCO val2017):
python3 training/rtdetr_n6/eval_external_bench.py --checkpoint remote_runs/stage1_coco/best.pt

# 5. Build & install the real-camera Android app via USB (adb):
./scripts/build_android_apk.sh --install

# 6. Upload final checkpoints, ONNX, metrics & STM32N6 binaries to Hugging Face Hub:
hf auth login
./scripts/watch_vast_rtdetr.sh push-hf webtvmedianet/rtdetr-n6-depth-robot
```

---

## 1. Stage 1 Training Pipeline (COCO 2017 + Depth Anything V2)

All core training modules live in `training/rtdetr_n6/` with configs in `training/configs/rtdetr_n6_coco_depth.yaml`.

### `training/rtdetr_n6/download_coco.py`
Downloads and extracts COCO 2017 (`train2017`, `val2017`, `annotations_trainval2017`) with resumable downloads.
```bash
python3 training/rtdetr_n6/download_coco.py --coco-root /workspace/datasets/coco2017
```

### `training/rtdetr_n6/generate_coco_depth.py`
Generates 16-bit millimeter metric pseudo-depth PNGs and per-object mask median depths (`instances_*_with_depth.json`) using **Depth Anything V2 Metric Indoor** (`small`, `base`, or `large`). Resumable (skips already processed images).
```bash
python3 training/rtdetr_n6/generate_coco_depth.py \
    --coco-root /workspace/datasets/coco2017 \
    --depth-root /workspace/datasets/coco2017/depth_metric_indoor \
    --splits val2017 train2017 \
    --teacher small \
    --batch-size 32 \
    --robot-subset
```

### `training/rtdetr_n6/train.py`
Trains `RTDETRN6Depth` with AMP (`bf16`/`fp16`), EMA weights, Hungarian one-to-one matching, IoU-aware Varifocal Loss, L1+GIoU box loss, prototype BCE+Dice mask loss, MonoDETR Laplacian uncertainty depth loss, and SI-Log + L1 + gradient dense depth loss. Supports `--init-weights` (transfer learning), `--resume`, `--robot-subset`, and `--synthetic` (instant zero-download CPU smoke test).
```bash
# Full GPU training (Stage 1 COCO 20 robot classes)
python3 training/rtdetr_n6/train.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --output-dir /workspace/runs/rtdetr_n6_coco_depth \
    --variant small --epochs 72 --batch-size 64 --robot-subset

# Fast local CPU smoke test without downloading COCO
python3 training/rtdetr_n6/train.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --synthetic --epochs 2 --batch-size 4 --output-dir /tmp/rtdetr_smoke
```

### `training/vast_rtdetr_setup.sh`
Installs Python requirements (`training/requirements_rtdetr.txt`), `transformers<4.50.0`, `mujoco`, EGL OpenGL libraries, and downloads COCO 2017 on a fresh Vast.ai GPU instance.
```bash
bash training/vast_rtdetr_setup.sh
```

### `training/vast_rtdetr_train.sh`
Runs the chained remote training pipeline inside persistent `tmux` session `rtdetr_train`:
1. `generate_coco_depth.py` (resumable)
2. `train.py` (auto-resumes from `latest.pt`)
3. `export_n6.py` (FP32 + Static INT8 QDQ ONNX + `robot_calib.h`)
4. Optional Stage 2 MuJoCo eye-in-hand robot arm fine-tuning (`RUN_STAGE2_SIM=1`)
```bash
VARIANT=small EPOCHS=72 BATCH_SIZE=64 ROBOT_SUBSET=1 RUN_STAGE2_SIM=1 \
    bash training/vast_rtdetr_train.sh
```

### `training/vast_rtdetr_launch_remote.py`
Local helper that uploads the repository to a Vast.ai instance over SSH/rsync, runs setup, and launches the remote `tmux` training pipeline (with optional `--stage2-sim`).
```bash
python3 training/vast_rtdetr_launch_remote.py \
    --host ssh4.vast.ai --port 25970 \
    --variant small --epochs 72 --batch-size 64 \
    --robot-subset --stage2-sim
```

### Core Model & Geometry Libraries (`training/rtdetr_n6/`)
- `model.py`: STM32N6-native `RTDETRN6Depth` architecture (`nano` / `small` / `base`), 4D `N6GlobalContextAttention`, `MaskProtoHead`, and FastDepth decoder.
- `losses.py`: `HungarianMatcher` and `RTDETRDepthCriterion`.
- `dataset.py`: `COCODepthDataset`, `ROBOT_ARM_SUBSET_NAMES` (20 graspable classes), pure-PIL polygon/RLE mask rasterizer, and `SyntheticCOCODepthDataset`.
- `robot_geometry.py`: `RobotArmProjector` — decodes the 6 tensors, assembles 64×64 prototype masks, computes PCA grasp angle & grip width, back-projects 3D `(X, Y, Z)` into camera & robot-base frames, and emits `stm32n6_app/App/robot_calib.h`.

---

## 2. Stage 2 — MuJoCo 6-DOF Eye-in-Hand Robot Arm & Microsoft Azure Digital Twins

Located in `training/digital_twin/` with config `training/configs/rtdetr_n6_digital_twin_finetune.yaml`.

### `training/digital_twin/mujoco_arm_backend.py`
Native **MuJoCo** 6-DOF articulated robot arm physics engine with a real wrist-mounted `<camera name="wrist_cam">`, EGL headless GPU rendering (`MUJOCO_GL=egl`), exact metric depth buffer (`enable_depth_rendering()`), and per-object pixel-exact segmentation masks.
```bash
MUJOCO_GL=egl python3 training/digital_twin/mujoco_arm_backend.py
```

### `training/digital_twin/robot_arm_env.py`
Unified eye-in-hand robot arm environment (`RobotArmEyeInHandEnv`) wrapping `mujoco_arm_backend.py` (with an automatic pure-Python analytical renderer fallback if MuJoCo is unavailable), forward kinematics, camera extrinsics $T_{\text{base}\leftarrow\text{cam}}$, and randomized tabletop manipulation scenes.

### `training/digital_twin/generate_sim_dataset.py`
Generates a COCO-format RGB + exact 16-bit metric depth + polygon/mask dataset from the eye-in-hand wrist camera (`train2017` + `val2017`).
```bash
MUJOCO_GL=egl python3 training/digital_twin/generate_sim_dataset.py \
    --out-root /workspace/datasets/digital_twin_arm \
    --num-train 3000 --num-val 300 --backend mujoco
```

### `training/digital_twin/azure_dt_bridge.py` & `training/digital_twin/dtdl/robot_arm_cell.json`
Microsoft **Azure Digital Twins (DTDL v3)** twin model (`dtmi:rtdetrn6:RobotArmCell;1`) and bridge publishing joint angles, wrist camera pose, and detected 3D graspable object twins live to Azure Digital Twins (or local JSONL telemetry replay when offline).
```bash
python3 training/digital_twin/azure_dt_bridge.py --dry-run --jsonl-out /tmp/adt_telemetry.jsonl
```

### `training/digital_twin/sim_robot_visual_servo.py`
Closed-loop visual servoing & grasping evaluator: runs the exported **Static INT8 QDQ ONNX** (or `.pt`) on live wrist-camera views, drives the 6-DOF robot arm toward target objects via proportional visual servoing, logs DTDL v3 telemetry, and reports grasp success rate & 3D position error.
```bash
MUJOCO_GL=egl python3 training/digital_twin/sim_robot_visual_servo.py \
    --config training/configs/rtdetr_n6_digital_twin_finetune.yaml \
    --model /workspace/runs/rtdetr_n6_digital_twin/export_n6/rtdetr_n6_depth_int8.onnx \
    --episodes 20 --out-dir /workspace/runs/rtdetr_n6_digital_twin/sim_eval
```

### `training/digital_twin/conveyor_interceptor.py` *(Optional Conveyor Belt Mode)*
Optional moving conveyor belt tracker and dynamic fly-picking intercept planner: combines a belt-constrained 3D Kalman filter (100% vision OR hardware belt encoder), pipeline latency compensation, 8-iteration trapezoidal fixed-point intercept solver ($t^*, \mathbf{p}^*$), and synchronized velocity grasping (`v_ee == v_belt`) inside MuJoCo.
```bash
# Vision-only Kalman conveyor tracking (0.14 m/s belt)
python3 training/digital_twin/conveyor_interceptor.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --model build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx \
    --belt-speed 0.14 --episodes 5 --out-dir build/conveyor_eval

# Hardware belt encoder assisted mode
python3 training/digital_twin/conveyor_interceptor.py --belt-speed 0.20 --encoder
```

### `training/digital_twin/run_stage2_sim_finetune.sh`
End-to-end Stage 2 pipeline script: generates MuJoCo dataset -> fine-tunes from Stage 1 `best.pt` (`--init-weights`) -> exports FP32 & Static INT8 QDQ ONNX -> runs 20-episode closed-loop MuJoCo visual servoing evaluation.
```bash
STAGE1_CKPT=/workspace/runs/rtdetr_n6_coco_depth/best.pt \
    bash training/digital_twin/run_stage2_sim_finetune.sh
```

---

## 3. Autonomous Monitoring, Pulling & Hugging Face Hub Upload

Designed to run **100% independently on your local PC** (zero AI/API token dependencies).

### `scripts/watch_vast_rtdetr.sh` & `training/rtdetr_n6/monitor_and_pull_vast.py`
Periodically checks Vast.ai GPU utilization/VRAM, `tmux rtdetr_train`, and remaining Vast.ai credit; pulls Stage 1 & Stage 2 checkpoints/metrics/samples via `rsync`; detects NaN/Inf, divergence, overfitting, or plateau; writes `remote_runs/CONVERGENCE_REPORT.md`; and on completion (or low credit `< $0.45`) automatically compiles for STM32N6, runs the ONNX inference test, uploads to Hugging Face Hub, and stops the Vast.ai instance.
```bash
./scripts/watch_vast_rtdetr.sh once      # Immediate check + pull + convergence report
./scripts/watch_vast_rtdetr.sh start     # Start background daemon (every 15 min)
./scripts/watch_vast_rtdetr.sh status    # Show daemon status + CONVERGENCE_REPORT.md
./scripts/watch_vast_rtdetr.sh stop      # Stop background daemon
./scripts/watch_vast_rtdetr.sh deploy --from vast   # Pull + ONNX test + N6 compile
./scripts/watch_vast_rtdetr.sh push-hf webtvmedianet/rtdetr-n6-depth-robot
```
Direct Python usage with custom flags:
```bash
python3 training/rtdetr_n6/monitor_and_pull_vast.py \
    --host ssh4.vast.ai --port 25970 --instance-id 63160385 \
    --interval 900 --min-credit 0.45 \
    --auto-compile-n6 --auto-stop-on-done \
    --push-hf-repo webtvmedianet/rtdetr-n6-depth-robot
```

### `training/rtdetr_n6/push_to_hf.py`
Generates a complete Hugging Face Model Card (`README.md`) with Stage 1 & Stage 2 metrics tables and uploads `best.pt`, `metrics.jsonl`, `samples/`, FP32/INT8 ONNX models, `CONVERGENCE_REPORT.md`, and compiled STM32N6 binaries (`rtdetr_n6_atonbuf.xSPI2.raw`, `rtdetr_n6_cam_trusted.bin`) to Hugging Face Hub.
```bash
# Authenticate once (Write token from https://huggingface.co/settings/tokens)
hf auth login

# Push artifacts (add --private for a private repo)
python3 training/rtdetr_n6/push_to_hf.py \
    --repo-id webtvmedianet/rtdetr-n6-depth-robot \
    --local-root remote_runs
```

---

## 4. Export, Quantization, PC Camera Inference & Unseen Verification Benchmarks

### `training/rtdetr_n6/export_n6.py`
Exports a trained `.pt` checkpoint to **FP32 ONNX**, quantizes to **Static INT8 QDQ ONNX** (per-channel QInt8), verifies FP32 vs INT8 numerical parity (`MAE`, `MaxErr`, `CosSim` across all 6 outputs), emits `robot_calib.h`, and optionally compiles with **ST Edge AI 4.0** (`--compile-stedgeai`) and syncs C code into `stm32n6_app/` (`--sync-firmware`).
```bash
python3 training/rtdetr_n6/export_n6.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --checkpoint remote_runs/stage1_coco/best.pt \
    --calib-dir /path/to/calib_images --calib-samples 64 \
    --out-dir build/rtdetr_n6_export \
    --compile-stedgeai --sync-firmware
```

### `training/rtdetr_n6/test_camera_pc.py`
Live PC USB webcam, video file, or image directory tester for `.pt`, FP32 ONNX, or the **exact Static INT8 QDQ ONNX** deployed to STM32N6/Android. Displays RGB + boxes + labels + shape masks + red grasp axis + colorized metric depth side-by-side, supports live FP32-vs-INT8 drift comparison (`--compare-fp32`), and can capture real workspace calibration frames (`c` key).
```bash
# Live PC webcam (/dev/video0) with INT8 ONNX + live FP32 drift monitor
python3 training/rtdetr_n6/test_camera_pc.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --model build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx \
    --compare-fp32 build/rtdetr_n6_export/rtdetr_n6_depth_fp32.onnx \
    --source 0

# Headless batch test saving annotated PNG + 3D JSON detections
python3 training/rtdetr_n6/test_camera_pc.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --model build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx \
    --source /path/to/images --headless --max-frames 10 --save-dir build/pc_test
```

### `training/rtdetr_n6/infer_robot.py`
Single-image / folder robotic grasp inference CLI that outputs JSON 3D coordinates `(X, Y, Z)` in camera and robot-base frames, grasp angle $\theta$, and gripper opening width (cm).
```bash
python3 training/rtdetr_n6/infer_robot.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --model build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx \
    --image test.jpg --out-json detections_3d.json
```

### `training/rtdetr_n6/eval_external_bench.py`
Unseen / Out-Of-Distribution verification benchmark suite evaluating both FP32 ONNX and Static INT8 QDQ ONNX on:
1. **NYU Depth V2 Official Validation** (real Microsoft Kinect hardware metric depth sensor, 100% outside COCO — auto-downloaded from Hugging Face `sayakpaul/nyu_depth_v2`)
2. **Held-out COCO `val2017` Robot-Arm Subset** (24 unseen tabletop scenes never seen during training)

Generates `test_bench_unseen/nyu_kinect_verification.png`, `test_bench_unseen/coco_heldout_verification.png`, and `test_bench_unseen/benchmark_results.json`.
```bash
python3 training/rtdetr_n6/eval_external_bench.py \
    --checkpoint remote_runs/stage1_coco/best.pt \
    --out-dir test_bench_unseen --score-thresh 0.22
```

### `scripts/download_test_compile_n6.sh` & `scripts/test_compile_all.sh`
Unified one-command deployment scripts:
- `scripts/download_test_compile_n6.sh`: **Download** (`--from vast | hf | local`) -> **FP32 & INT8 ONNX Export** -> **PC ONNX Inference Test** -> **ST Edge AI 4.0 Compile** -> **Signed STM32N6 Firmware Build** -> optional **Android APK Build** (`--android`) -> optional **STM32N6570-DK Flash** (`--flash`).
- `scripts/test_compile_all.sh`: Runs the full local verification suite (**NYU Depth V2 + COCO OOD benchmark**, **STM32N6 vs Python parity**, **closed-loop conveyor intercept**, **PC ONNX inference test**) and compiles both **STM32N6 firmware** and the **Android APK**.
```bash
./scripts/download_test_compile_n6.sh --from vast
./scripts/download_test_compile_n6.sh --from hf --live --android
./scripts/download_test_compile_n6.sh --from local --flash
./scripts/test_compile_all.sh
```

---

## 5. STM32N6570-DK Compilation, Signing, Flashing & Debug Scripts (`scripts/`)

### Memory Map (External XSPI2 NOR Flash)
| Component | Flash Address | File |
|---|---|---|
| Signed FSBL | `0x70000000` | `firmware/Template_XIP_FSBL_trusted.bin` |
| Signed Camera + NPU App | `0x70100000` | `build/rtdetr_n6_cam_trusted.bin` |
| Neural-ART NPU Weights | `0x71000000` | `st_ai_output_rtdetr_n6/rtdetr_n6_atonbuf.xSPI2.raw` |

> **Hardware Note**: `stm32n6_app/STM32N6570_APP.ld` and `app_rtdetr_camera.c` include a `512 B` dead-page skip at `0x70138400–0x701384FF`, and all flashers use the 224 KB chunked NOR write workaround for STM32CubeProgrammer.

### Unified HOWTO: Compile, Deploy & Debug (`scripts/rtdetr_n6_dev.sh`)

`scripts/rtdetr_n6_dev.sh` wraps compilation, chunked `mode=UR` flashing, flash verification, and UART/SWD debugging in one command.

#### Parameters & Environment Variables
| Parameter / Env Var | Default | Values / Description |
|---|---|---|
| `compile` | — | Compiles `stm32n6_app/` (`APP_MODE=rtdetr`) and signs `build/rtdetr_n6_cam_trusted.bin`. |
| `deploy [--all]` | app only | Flashes `build/rtdetr_n6_cam_trusted.bin` @ `0x70100000` in 192 KB verified chunks (`mode=UR`, auto speed fallback `4000/2000/1000/500` kHz) and runs `n6_check_flash.sh`. Pass `--all` to also flash FSBL (`0x70000000`) and NPU weights (`0x71000000`). **Requires `BOOT1 = 1` (`SW1` Pin 2 `ON`) + NRST.** |
| `debug uart [secs]` | `10` s | Pulses hardware reset and captures `/dev/ttyACM0` @ `115200` baud to `/tmp/n6_fault.log`. **Requires `BOOT1 = 0` (`SW1` Pin 2 `OFF`).** |
| `debug regs` | — | Hot-plugs SWD (`mode=HOTPLUG`, no reset), prints `PC`/`LR`/`SP`/`XPSR`, symbolises `PC`/`LR` via `stm32n6_app/build/rtdetr_n6_cam.elf`, and decodes SCB fault registers. |
| `debug reset` | — | Pulses hardware reset (`mode=Normal reset=HWrst`) so the board runs the flashed app. |
| `all [--all]` | — | Interactive flow: `compile` → prompt for `BOOT1 = 1` + NRST → `deploy` → prompt for `BOOT1 = 0` + NRST → `debug uart 10`. |
| `BOARD_REV` | `CR4` | `CR4` (`EDK32N6570$CR4`, routes camera I2C to `I2C2` `PD14`/`PD4` via `BSP_CAMERA_USE_I2C2=1`) or `CR5` (production `I2C1` `PH9`/`PC1`). |
| `ENABLE_CONVEYOR` | `0` | `0` (standard tabletop mode) or `1` (enables conveyor Kalman tracker & intercept planner). |
| `RTDETR_STAI_DIR` | `st_ai_output_rtdetr_n6` | Path to generated ST Edge AI `rtdetr_n6` C/weights output. |
| `TOOLCHAIN_DIR` | `/home/pc/sby/demoicair/tools/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi` | Path to `arm-none-eabi` toolchain. |

#### Step-by-Step Workflow & Checks
```bash
# 1. Check board connection (ST-LINK USB, /dev/ttyACM0, SWD target)
./scripts/n6_board_state.sh

# 2. Compile & sign (use BOARD_REV=CR5 for production CR5 boards)
./scripts/rtdetr_n6_dev.sh compile
BOARD_REV=CR5 ENABLE_CONVEYOR=1 ./scripts/rtdetr_n6_dev.sh compile

# 3. Deploy to flash: set BOOT1 = 1 (SW1 Pin 2 ON), press black NRST, then run:
./scripts/rtdetr_n6_dev.sh deploy              # NPU Weights (@ 0x71000000) + App (@ 0x70100000)
./scripts/rtdetr_n6_dev.sh deploy --all        # Full flash: FSBL + NPU Weights + App
./scripts/rtdetr_n6_dev.sh deploy --app-only   # App only (@ 0x70100000)

# 4. Verify flash headers (FSBL, App magic STM2, Reset vector, Weights)
./scripts/n6_check_flash.sh

# 5. Run & debug: set BOOT1 = 0 (SW1 Pin 2 OFF), press black NRST, then run:
./scripts/rtdetr_n6_dev.sh debug uart 10  # Capture boot + JSON detections over UART
./scripts/rtdetr_n6_dev.sh debug regs     # Live SWD core registers + fault decode
./scripts/rtdetr_n6_dev.sh debug reset    # Pulse hardware reset
```

### Core RT-DETR STM32N6 Scripts
- `scripts/build_rtdetr_n6.sh`: Compiles `stm32n6_app/` with `APP_MODE=rtdetr` (`arm-none-eabi-gcc`, IMX335 + DCMIPP + STM32 ISP Library + Neural-ART runtime) and signs `build/rtdetr_n6_cam_trusted.bin`. Set `ENABLE_CONVEYOR=1` to include the optional zero-malloc Cortex-M55 conveyor Kalman tracker & intercept planner (`stm32n6_app/App/conveyor_tracker.{h,c}`).
  ```bash
  ./scripts/build_rtdetr_n6.sh                   # Standard tabletop mode
  ENABLE_CONVEYOR=1 ./scripts/build_rtdetr_n6.sh # Optional conveyor belt intercept mode
  ```
- `scripts/stm32n6_config.sh`: Central toolchain paths (`STEDGEAI`, `STM32CubeProgrammer`, `STM32_SigningTool_CLI`, `STM32CubeN6`, external loader `MX66UW1G45G_STM32N6570-DK.stldr`, flash addresses & chunk size). Sourced by other scripts.
- `scripts/stm32n6_sign.sh`: Wraps `STM32_SigningTool_CLI` (header v2.1 / v2.3 auto-detection).
  ```bash
  ./scripts/stm32n6_sign.sh stm32n6_app/build/rtdetr_n6_cam.bin build/rtdetr_n6_cam_trusted.bin fsbl
  ```

### Flashing & Board Deployment Scripts
- `scripts/flash_stm32n6.sh`: Mass-erases XSPI2 NOR and flashes FSBL + App + NPU weights in 224 KB chunks.
  ```bash
  ./scripts/flash_stm32n6.sh
  ```
- `scripts/flash_app.sh`: Re-flashes only the signed application binary (`@ 0x70100000`) without erasing NPU weights.
  ```bash
  ./scripts/flash_app.sh
  ```
- `scripts/flash_hybrid.sh`, `scripts/flash_oob.sh`, `scripts/flash_block_hotplug.sh`: Specialized flashers for hybrid/OOB memory layouts and hotplug SWD recovery.
- `scripts/reflash_and_readback_all.py`: Full chunked flash + byte-for-byte SHA/readback verification over SWD.
  ```bash
  python3 scripts/reflash_and_readback_all.py
  ```
- `scripts/deploy_to_stm32n6.sh`, `scripts/build_and_sign.sh`, `scripts/build_quantize_and_compile.sh`, `scripts/compile_stedgeai_models.py`, `scripts/fix_onnx_dcr.py`, `scripts/gen_seg_requant.py`: Legacy/auxiliary ST Edge AI quantization, ONNX graph surgery, and deployment helpers inherited from the STM32N6 SDK template.

### SWD Diagnostics & Crash Debug Scripts
- `scripts/n6_board_state.sh`: Queries CPU core state, PC/LR/SP, and boot mode via ST-LINK SWD.
- `scripts/n6_check_flash.sh`: Verifies XSPI2 NOR flash headers (`0x70000000`, `0x70100000`, `0x71000000`).
- `scripts/n6_debug.sh`: Attaches GDB / ST-LINK debug session against the running ELF.
- `scripts/n6_fault.sh`: Decodes Cortex-M55 `CFSR`/`HFSR`/`MMFAR`/`BFAR` fault registers on HardFault/MemManage.
- `scripts/swd_dump_chain.sh`: Dumps XSPI2 memory regions over SWD for offline binary diffing.
- `scripts/pc2line.py`: Resolves raw hexadecimal PC/LR addresses from crash dumps to C source file & line numbers via `arm-none-eabi-addr2line`.
  ```bash
  python3 scripts/pc2line.py stm32n6_app/build/rtdetr_n6_cam.elf 0x7014aa05
  ```

---

## 6. Real-Camera Android Application with Temporal Video Fusion (`android_app/`)

A native Kotlin Android app (`com.rtdetrn6.depthcam`, `minSdk 26`, `targetSdk 35`) running the **exact same Static INT8 QDQ ONNX model** (`rtdetr_n6_depth_int8.onnx`) directly on the live rear camera via **CameraX + ONNX Runtime Mobile (`1.20.0`)**.

### Key Features
- **Real-time camera inference** (`MainActivity.kt` + `RtdetrOnnxEngine.kt`): displays color-coded bounding boxes, class label + confidence, metric depth `Z (m)`, 3D coordinates `(X, Y, Z)`, prototype instance shape masks, red PCA grasp axis, and a live depth heatmap PiP.
- **Temporal Multi-Frame Video Fusion** (`TemporalVideoFusion.kt`):
  - **Motion-Adaptive Dense Depth Video Fusion**: compares consecutive video frame luminance (`|L_t - L_{t-1}|`) — fuses deeply ($\alpha \approx 0.22$) on static areas to eliminate monocular depth flicker while adapting immediately ($\alpha \approx 0.88$) on moving objects or camera pans with zero ghosting.
  - **Constant-Velocity Kalman & 3-Source Depth Track Fusion**: tracks boxes across frames and combines (1) temporal track prior, (2) neural query depth & uncertainty $(z_q, \sigma_q)$, and (3) temporally fused dense depth inside each object's shape mask.
- **Interactive Controls**: `Fusion ON/OFF`, `Depth PiP`, `Mask ON/OFF`, confidence threshold (`Th`), and optional recorded `.mp4` video playback fusion (`Video`).

### `scripts/build_android_apk.sh`
Bundles the latest `rtdetr_n6_depth_int8.onnx` into `android_app/app/src/main/assets/`, builds `build/rtdetr_n6_depth_android.apk`, and optionally installs & launches it on a USB-connected Android phone.
```bash
# Build APK with latest exported INT8 ONNX
./scripts/build_android_apk.sh

# Build with a specific ONNX model and install immediately over adb
./scripts/build_android_apk.sh --onnx build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx --install
```

---

## 7. Additional Training Supervision & Scenario Utilities

Inherited Vast.ai orchestration utilities available under `training/scripts/` and `training/training_scenarios/`:
- `training/scripts/vast_training_manager.py`: CLI wrapper to search, create, monitor, SSH into, and stop/destroy Vast.ai GPU instances.
- `training/scripts/autonomous_supervisor.py` & `early_divergence_sentinel.py`: Automated anomaly/divergence watchdogs and metric trend reporters (`track_convergence.py`, `generate_training_graphs.py`, `training_report.py`).
- `training/scripts/checkpoint_backup.sh`, `storage_manager.sh`, `kill_gpu_procs.sh`, `dump_vast.sh`: Remote GPU maintenance & safe disk/checkpoint hygiene scripts.
- `training/training_scenarios/run_scenario.py`: Runs declarative multi-phase training scenarios registered in `scenario_registry.py`.

---

## License

MIT License.
