# RT-DETR-N6-Depth: STM32N6 Neural-ART Object Detection + Shape Mask + Metric Depth for Robot Arms

## 1. Web & GitHub Research Summary

A search across GitHub (`STMicroelectronics/*`, `lyuwenyu/RT-DETR`, `ZrrSkywalker/MonoDETR`, `JihyeokKim/MonoDINO-DETR`, PaddleX `Mask-RT-DETR`, `RF-DETR Seg`, `D-FINE`, `LW-DETR`) shows:

1. **No open-source RT-DETR implementation for STM32N6 exists today.**
   * STMicroelectronics' [`stm32ai-modelzoo`](https://github.com/STMicroelectronics/stm32ai-modelzoo) and [`STM32N6-GettingStarted-ObjectDetection`](https://github.com/STMicroelectronics/STM32N6-GettingStarted-ObjectDetection) provide CNN detectors (YOLOv8/11, ST_YOLOX) and FastDepth.
   * Upstream PyTorch `RT-DETR` / `D-FINE` / `MonoDETR` rely on `MultiScaleDeformableAttention` (`F.grid_sample`), dynamic `TopK`, `LayerNorm`, and 3D `BatchMatMul` attention, which fail or fall back to slow CPU software epochs on ST Edge AI 4.0 / Neural-ART.
2. **State-of-the-art algorithmic synthesis adapted for STM32N6 NPU**:
   * **RT-DETR** hybrid encoder (AIFI + CCFM) + Hungarian-matched NMS-free query decoder
   * **Mask-RT-DETR / RF-DETR-Seg** prototype shape masks (`mask_protos` + per-query `mask_coeffs`) for pixel-exact object silhouette, PCA grasp orientation angle $\theta$, and minor-axis gripper opening width
   * **MonoDETR + FastDepth** depth-guided dense metric depth head + per-query Laplacian uncertainty depth `(z, log_sigma)`, with foreground-only depth sampling strictly inside the predicted shape mask
   * **COCO 2017 + Depth Anything V2 Metric Indoor** pseudo-depth distillation (COCO already supplies 2D boxes + exact polygon segmentation masks; `generate_coco_depth.py` adds 16-bit mm metric depth maps and mask-median `depth_m` per object; the exact same format works for fine-tuning on real RGB-D robot camera data).

---

## 2. Verified PC ↔ STM32N6 Neural-ART Compilation (`small`, 80 COCO classes, `256x256`)

Compiled & verified locally with `/home/pc/opt/ST/STEdgeAI/4.0/Utilities/linux/stedgeai` and `arm-none-eabi-gcc 15.2`:

| Metric | Measured Result |
| :--- | :--- |
| **Outputs (6 static 4D INT8 tensors)** | `cls_logits [1,80,8,8]`, `boxes [1,4,8,8]`, `obj_depth [1,2,8,8]`, `depth_map [1,1,64,64]`, `mask_coeffs [1,16,8,8]`, `mask_protos [1,16,64,64]` |
| **Parameters / INT8 NOR Flash** | `4,899,727` params (`4.80 MB` `rtdetr_n6_atonbuf.xSPI2.raw`) |
| **MACCs** | `1.53 GMAC` |
| **Activation RAM** | `1.672 MB` (**100% on-chip `npuRAM3..6`**, **`0 B` external PSRAM spill**) |
| **NPU Epochs** | **146 pure HW (EC)** / 7 hybrid / **0 pure SW epochs** (153 total, 8 EC blobs) |
| **PC ORT FP32 vs INT8 Parity** | Cosine similarity `0.99988–1.00000` (`box_MAE=0.0008`, `depth_MAE=0.52 cm`) |
| **Signed STM32N6 Camera Firmware** | `rtdetr_n6_cam_trusted.bin` (`842 KB`, IMX335 + DCMIPP + ISP + LCD + UART JSON) |

---

## 3. Training on Vast.ai

```bash
# 1. Sync training code to Vast.ai
python3 training/vast_rtdetr_launch_remote.py --host <VAST_HOST> --port <VAST_PORT> sync

# 2. Install packages + download COCO 2017 (~19 GB)
python3 training/vast_rtdetr_launch_remote.py --host <VAST_HOST> --port <VAST_PORT> setup

# 3. Generate metric pseudo-depth (Depth Anything V2) + train in tmux
#    (remove --robot-subset to train on all 80 COCO classes instead of 20 graspable classes)
python3 training/vast_rtdetr_launch_remote.py --host <VAST_HOST> --port <VAST_PORT> train \
    --variant small --epochs 72 --batch-size 64 --robot-subset

# 4. Monitor GPU & logs, then pull best.pt + ONNX back locally
python3 training/vast_rtdetr_launch_remote.py --host <VAST_HOST> --port <VAST_PORT> status
python3 training/vast_rtdetr_launch_remote.py --host <VAST_HOST> --port <VAST_PORT> pull
```

---

## 4. Identical Quantized ONNX Pipeline: Test on PC Camera -> Deploy to STM32N6 Camera

### Step 1 — Export FP32 & Static INT8 QDQ ONNX + Compile for STM32N6
```bash
# Uses the EXACT SAME INT8 QDQ ONNX for PC ONNXRuntime testing and ST Edge AI 4.0 NPU compilation
python3 training/rtdetr_n6/export_n6.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --checkpoint remote_runs/rtdetr_n6/best.pt \
    --calib-dir /path/to/coco/val2017 \
    --calib-samples 128 \
    --out-dir build/rtdetr_n6_export \
    --compile-stedgeai --sync-firmware
```

### Step 2 — Test the Quantized INT8 ONNX Live on PC Webcam
```bash
# Live webcam (/dev/video0) running the exact quantized INT8 ONNX + live FP32 drift telemetry
# Keys: q=quit, m=toggle shape mask, s=save snapshot, c=capture calibration frame
python3 training/rtdetr_n6/test_camera_pc.py \
    --config training/configs/rtdetr_n6_coco_depth.yaml \
    --model build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx \
    --compare-fp32 build/rtdetr_n6_export/rtdetr_n6_depth_fp32.onnx \
    --source 0 \
    --calib-out calib_pc_camera
```

### Step 3 — Build, Sign & Flash STM32N6570-DK Camera Firmware (IMX335 + DCMIPP + ISP + NPU)
```bash
# 1. Compile & sign stm32n6_app (APP_MODE=rtdetr)
./scripts/build_rtdetr_n6.sh

# 2. Flash FSBL, App, and NPU Weights (with SW1 BOOT1=1, then press NRST)
./scripts/flash_block_hotplug.sh firmware/Template_XIP_FSBL_trusted.bin 0x70000000
./scripts/flash_block_hotplug.sh build/rtdetr_n6_cam_trusted.bin 0x70100000
./scripts/flash_block_hotplug.sh st_ai_output_rtdetr_n6/rtdetr_n6_atonbuf.xSPI2.raw 0x71000000

# 3. Switch SW1 BOOT1=0 (XIP), press NRST, and read live 3D robot pose JSON on /dev/ttyACM0 @ 115200
./scripts/n6_debug.sh uart
```
