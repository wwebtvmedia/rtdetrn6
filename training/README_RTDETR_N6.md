# RT-DETR-N6-Depth: STM32N6 Neural-ART Object Detection + Metric Depth for Robot Arms

## 1. Web & GitHub Research Summary

A thorough search across GitHub (`STMicroelectronics/*`, `lyuwenyu/RT-DETR`, `ZrrSkywalker/MonoDETR`, `JihyeokKim/MonoDINO-DETR`, Ultralytics, D-FINE, LW-DETR) and STMicroelectronics documentation shows:

1. **No open-source RT-DETR implementation for STM32N6 exists today.**
   * STMicroelectronics' official [`stm32ai-modelzoo`](https://github.com/STMicroelectronics/stm32ai-modelzoo), [`stm32ai-modelzoo-services`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services), and [`STM32N6-GettingStarted-ObjectDetection`](https://github.com/STMicroelectronics/STM32N6-GettingStarted-ObjectDetection) provide **CNN detectors** (YOLOv8, YOLOv11, ST_YOLOX) and **FastDepth** (MobileNetV1 monocular depth).
   * Upstream PyTorch `RT-DETR` (`lyuwenyu/RT-DETR`), `D-FINE`, and `MonoDETR` rely on `MultiScaleDeformableAttention` (`F.grid_sample`), dynamic `TopK` query selection, `LayerNorm`, and 3D/4D `BatchMatMul` attention, which fail or fall back to slow CPU software epochs in **ST Edge AI 4.0 / Neural-ART (`atonn`)**.
2. **COCO 2017 does not include depth ground truth.**
   * To learn metric object depth + 3D position for a robot arm from COCO 2017, we pair COCO with **Depth Anything V2 Metric Indoor** (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`), generating 16-bit millimeter depth PNGs and extracting **exact per-object depth from each COCO instance segmentation polygon mask** (preventing background wall/table bleed).
   * The exact same dataset format (`COCO JSON + 16-bit mm depth PNG`) also supports direct fine-tuning on real RGB-D data captured from your robot camera (Intel RealSense, OAK-D, ZED).

---

## 2. Architecture: `RTDETRN6Depth` (STM32N6 NPU-Native)

Implemented in `training/rtdetr_n6/model.py`:

* **Input**: `[1, 3, 256, 256]` RGB in `[0, 1]`
* **Backbone (`N6Backbone`)**: INT8-friendly `Conv2d + BatchNorm2d + ReLU6` inverted-residual stages producing `S3 (32x32)`, `S4 (16x16)`, `S5 (8x8)`
* **Hybrid Encoder (`N6HybridEncoder`)**:
  * **AIFI-N6** on `S5 (8x8)`: fixed 2D sinusoidal positional encoding + large-kernel depthwise global context mixing + global channel-spatial gate + FFN
  * **CCFM-N6**: top-down FPN + bottom-up PAN fusing `S3/S4/S5`
* **Depth-Guided Head (`DepthGuidedHead`, FastDepth + MonoDETR inspired)**:
  * Predicts dense metric depth map `[1, 1, 64, 64]` AND injects depth-aware features back into the DETR query decoder
* **NMS-Free Query Decoder (`N6DETRDecoder`)**:
  * 64 learnable object queries arranged as static 4D `[1, D, 8, 8]`, refined across 3 iterative layers (Hungarian bipartite matching during training -> **no NMS needed on STM32N6!**)
  * Outputs 4 static 4D tensors:
    1. `cls_logits [1, C, 8, 8]` — IoU-aware class logits (Varifocal Loss)
    2. `boxes [1, 4, 8, 8]` — normalized `(cx, cy, w, h) in [0, 1]`
    3. `obj_depth [1, 2, 8, 8]` — `(z_norm, log_sigma)` (MonoDETR Laplacian uncertainty loss)
    4. `depth_map [1, 1, 64, 64]` — dense metric depth map (SI-Log + L1 + gradient loss)

### Verified ST Edge AI 4.0 / Neural-ART Compilation (`small`, 80 COCO classes, `256x256`)

Compiled and verified locally with `/home/pc/opt/ST/STEdgeAI/4.0/Utilities/linux/stedgeai`:

| Metric | Measured Result |
| :--- | :--- |
| **Parameters** | `4,785,903` (4.69 MB INT8 weights in `xSPI2` NOR flash) |
| **MACCs** | `1.29 GMAC` |
| **Activation RAM** | `1.656 MB` (**100% on-chip `npuRAM3..6`**, **`0 B` external PSRAM spill**) |
| **NPU Epochs** | **143 pure HW (EC)** / 6 hybrid / **0 pure SW epochs** (149 total, 7 EC blobs) |
| **FP32 vs INT8 Parity** | Cosine similarity `0.99999–1.00000` across all 4 outputs |

---

## 3. Robot Arm 3D Position Projection

`training/rtdetr_n6/robot_geometry.py` fuses each object's predicted query depth `z_q` (weighted by uncertainty `sigma`) with the inner-box median of `depth_map`, backprojects `(cx, cy, z)` through calibrated pinhole intrinsics `(fx, fy, cx, cy)` into camera coordinates `(X_c, Y_c, Z_c)`, transforms via your 4x4 hand-eye matrix `T_base_cam` to **robot base coordinates `(X_base, Y_base, Z_base)`**, and estimates physical object width/height `(W_m, H_m)` for gripper opening width.

Export automatically emits `robot_calib.h` for bit-identical 3D backprojection in STM32N6 C firmware.

---

## 4. Training on Vast.ai

### Option A: One-Command Remote Control from Your Local Machine
```bash
# 1. Sync training code to Vast.ai
python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 sync

# 2. Install dependencies + download COCO 2017 (~19 GB)
python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 setup

# 3. Launch Depth Anything V2 pseudo-depth generation + RT-DETR-N6-Depth training in tmux
#    (add --robot-subset to focus on 20 tabletop graspable COCO classes for faster convergence!)
python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 train \
    --variant small --epochs 72 --batch-size 64 --robot-subset

# 4. Monitor GPU & logs
python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 status

# 5. Pull best.pt + exported ONNX back locally
python3 training/vast_rtdetr_launch_remote.py --host ssh8.vast.ai --port 24850 pull
```

### Option B: Directly on the Vast.ai SSH Box
```bash
bash training/vast_rtdetr_setup.sh
ROBOT_SUBSET=1 BATCH_SIZE=64 EPOCHS=72 bash training/vast_rtdetr_train.sh
tmux attach -t rtdetr_train
```

---

## 5. Exporting & Compiling for STM32N6 Neural-ART NPU

On your local workstation (with ST Edge AI 4.0 installed):
```bash
python3 training/rtdetr_n6/export_n6.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --checkpoint remote_runs/rtdetr_n6/best.pt \
    --calib-dir /path/to/coco/val2017 \
    --out-dir build/rtdetr_n6_export \
    --compile-stedgeai
```

This outputs:
* `rtdetr_n6_depth_int8.onnx` (verified FP32 vs INT8 parity)
* `robot_calib.h` (C header with pinhole + `T_base_cam` hand-eye transform)
* `st_ai_output_rtdetr_n6/rtdetr_n6.c`, `stai_rtdetr_n6.c`, and `rtdetr_n6_atonbuf.xSPI2.raw` (ready to link & flash with `scripts/build_and_sign.sh` and `scripts/flash_block_hotplug.sh`)
