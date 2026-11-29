# 📘 Comprehensive System & Training Documentation: Enhanced Optimal Transport Generative Model

## 1. Executive Summary

This document provides a complete technical, mathematical, and architectural breakdown of the **Enhanced Optimal Transport (Schrödinger Bridge / Rectified Flow) Generative Pipeline** optimized for the **STL-10 ($96 \times 96 \times 3$)** dataset and compiled for edge inference on the **STM32N6 Microcontroller (Neural-ART NPU)**.

```mermaid
flowchart TD
    subgraph Offline_Training ["Cloud Training (Vast.ai RTX 3060)"]
        A["Champion VAE (ep390 - 25.31 dB)"] -->|"Permanently Frozen"| B["Precomputed Latent Manifold (8x12x12)"]
        B --> C["1-Rectified Flow (250 Epochs)"]
        C -->|"10-Step ODE Sampling"| D["30k Reflow Trajectories (z0 -> z1*)"]
        D & B --> E["2-Rectified Flow (Reflow) Training (300 Epochs)"]
        E --> F["Strictly Straight Velocity Field v_theta"]
    end

    subgraph Edge_Deployment ["Edge Deployment (STM32N6 NPU)"]
        G["Noise z0 ~ N(0, 0.8² I)"] --> H["10 Euler Steps via 10-Block Drift Network"]
        H --> I["Synthesized Latent z1"]
        I --> J["Partitioned Decoder (netA -> MHA -> netB -> MHA -> netC)"]
        J --> K["96x96x3 High-Fidelity Output Image"]
    end

    F -.->|"Weight Export & Quantization"| H
    A -.->|"Decoder Export & Partition"| J
```

---

## 2. Model Architecture & Edge Constraints

### 2.1 Latent Space Topology
* **Input Image Dimension**: $96 \times 96 \times 3$ RGB.
* **Compressed Latent Dimension**: $8 \times 12 \times 12 = 1,152$ floating-point values.
* **Compression Ratio**: $96 \times 96 \times 3 = 27,648 \rightarrow 1,152$ ($24\times$ spatial-channel compression).

### 2.2 Champion VAE Autoencoder (`best_probe_ep390.pt`)
* **Role**: Lossless-fidelity image tokenizer.
* **Reconstruction Quality**: **$25.31\text{ dB}$ PSNR** ($0.039$ MAE, latent spread $\sigma_{\mu} = 0.805$).
* **Decoder Partitioning for STM32N6 NPU**:
  * **Segment 1 (`netA`)**: Initial upsampling convolution blocks.
  * **Attention 1 (`dec2`)**: Spatial-Split Multi-Head Attention (axial H and W passes).
  * **Segment 2 (`netB`)**: Intermediate feature processing and Subpixel Upsample (PixelShuffle).
  * **Attention 2 (`dec5`)**: Spatial-Split Multi-Head Attention.
  * **Segment 3 (`netC`)**: Final output projection to RGB space.

### 2.3 Modular Drift Network (Vector Field $v_\theta$)
* **Topology**: 10-block modular structure conforming to STM32N6 RAM and compute limits:
  1. `drift_head`: Time and class-conditioned input projection.
  2. `drift_down1`: Spatial downsampling block.
  3. `drift_down2_conv` & `drift_down2_block`: Deep latent feature extraction.
  4. `drift_mid1`: Mid-level convolution.
  5. `spatial_split_attention`: Axial Spatial-Split Multi-Head Attention.
  6. `drift_mid2`: Mid-level post-attention processing.
  7. `drift_up2_conv` & `drift_up2_block`: Feature expansion.
  8. `drift_up1`: Spatial upsampling block.
  9. `drift_tail`: Output velocity field projection ($8 \times 12 \times 12$).

---

## 3. Mathematical Foundations: Decoupled 2-Rectified Flow (Reflow)

### 3.1 Why Joint Training Failed (The Lead-Lag Instability)
In joint training, the VAE encoder/decoder and the Drift network are updated concurrently. As the VAE modifies its latent coordinate mapping, the vector field $v_\theta$ must chase a moving target. This creates a destructive phase lag where generated trajectories land slightly off the manifold, causing sudden PSNR crashes ($16.8\text{ dB} \rightarrow 11.2\text{ dB}$).

### 3.2 1-Rectified Flow (Stage 1)
By freezing the $25.31\text{ dB}$ champion VAE manifold, training simplifies to finding the Optimal Transport velocity field:
$$\mathcal{L}_{1\text{-RF}} = \mathbb{E}_{t \in [0, 1], z_0 \sim \mathcal{N}(0, 0.8^2 I), z_1 \sim p_{\text{data}}(z)} \left[ \| v_\theta(z_t, t, c) - (z_1 - z_0) \|^2 \right]$$
where $z_t = (1-t)z_0 + t z_1$.

### 3.3 2-Rectified Flow / Reflow (Stage 2 - Active Training)
While 1-RF learns straight lines between *random* pairs $(z_0, z_1)$, different paths can intersect in high-dimensional space. **Reflow** straightens the ODE paths completely:
1. **Trajectory Generation**: Integrate $z_0 \sim \mathcal{N}(0, 0.8^2 I)$ using 1-RF to obtain deterministically paired endpoints $z_1^* = \text{ODE}_{10}(z_0)$.
2. **Reflow Optimization**: Re-train the drift network on deterministic pairs $(z_0, z_1^*)$:
   $$\mathcal{L}_{2\text{-RF}} = \mathbb{E}_{t, (z_0, z_1^*)} \left[ \| v_\theta((1-t)z_0 + t z_1^*, t, c) - (z_1^* - z_0) \|^2 \right]$$
3. **Benefits**:
   - Trajectories become strictly monotonic and straight.
   - Euler discretization error for $N=10$ steps drops to near zero.
   - Eliminates blur, halo artifacts, and brownish class-mean collapse.

---

## 4. Current Training Configuration & Live Metrics

| Parameter | Value | Details |
| :--- | :--- | :--- |
| **Server** | Vast.ai (`ssh8.vast.ai:24850`) | NVIDIA RTX 3060 (12 GB VRAM) |
| **Dataset** | 70,000 Trajectories | 30k Reflow pairs + 40k Ground-Truth augmented latents |
| **Batch Size** | 256 | Mixed precision / CUDA |
| **Optimizer** | AdamW | LR: $2.0 \times 10^{-4} \rightarrow 1.0 \times 10^{-6}$ (Cosine Annealing) |
| **CFG Dropout** | 15% | Allows inference-time guidance scaling ($\text{CFG} = 2.5 - 3.0$) |
| **Epoch Duration** | ~34.0 seconds | ~2.8 hours total for 300 epochs |
| **Active Process** | PID `238928` | Background `train_full_consistent_rflow.py` |
| **Checkpoints** | `/root/sbridge/watch/best_rflow.pt` | Saved alongside periodic sample grids |

---

## 5. Deployment and Verification Workflow

### 5.1 Remote Monitoring Commands
```bash
# Check live training log
ssh -p 24850 -o StrictHostKeyChecking=no root@ssh8.vast.ai "tail -n 25 /root/sbridge/stats/rflow_full/training.log"

# Inspect GPU utilization
ssh -p 24850 -o StrictHostKeyChecking=no root@ssh8.vast.ai "nvidia-smi"
```

### 5.2 Post-Training Evaluation Suite
```bash
# Full diagnostic evaluation across all classes and CFG scales
ssh -p 24850 -o StrictHostKeyChecking=no root@ssh8.vast.ai \
  "python3 /root/sbridge/scripts/diag_inference.py --ckpt /root/sbridge/watch/best_rflow.pt --out /root/sbridge/stats/diag_rflow --n 16"
```

### 5.3 On-Device STM32N6 Compilation
```bash
# Export quantized ONNX and C arrays for ST.Edge AI Core compiler
ssh -p 24850 -o StrictHostKeyChecking=no root@ssh8.vast.ai \
  "python3 /root/sbridge/export_for_stm32.py --ckpt /root/sbridge/watch/best_rflow.pt"
```
