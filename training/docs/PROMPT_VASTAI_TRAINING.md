# 🚀 Comprehensive Restart & Handoff Prompt: Vast.ai Cloud Training

## 📌 Context & Objective
You are the lead AI researcher and training engineer responsible for the **Enhanced Optimal Transport (Schrödinger Bridge / Flow Matching) generative image model** on **STL-10 (96x96)**.
Your goal is to optimize and train the generative model on the remote Vast.ai GPU server (`ssh8.vast.ai:24850`) to maximize generation visual fidelity, FID, and PSNR while guaranteeing 100% architectural and operational compatibility with the downstream **STM32N6 edge microcontroller**.

---

## 🖥️ Vast.ai Server Environment & Access
* **SSH Command**: `ssh -p 24850 -o StrictHostKeyChecking=no root@ssh8.vast.ai`
* **Remote Repository Root**: `/root/sbridge`
* **Hardware**: NVIDIA GeForce RTX 3060 (12 GB VRAM)
* **Python Environment**: PyTorch 2.x, CUDA 12.6, Torchvision, NumPy, Pillow

---

## 🏛️ Model Architecture & Structural Constraints
1. **VAE Autoencoder (Latent Dimension: $8 \times 12 \times 12 = 1,152$ floats)**:
   - **Encoder**: Compresses $96 \times 96 \times 3$ RGB images into latent distribution parameters $(\mu, \sigma)$.
   - **Champion Baseline**: `ckpt_archive/best_probe_ep390.pt`.
   - **Fidelity**: Reaches **$25.31\text{ dB}$ PSNR** (MAE $0.039$, $\sigma_{\mu} = 0.805$) on direct STL-10 validation reconstruction.
   - **Decoder**: Partitioned into 3 sequential segments (`netA`, `netB`, `netC`) interleaved with 2 Spatial-Split Multi-Head Attention blocks (`dec2`, `dec5`), matching the on-device STM32N6 Neural-ART NPU hardware partition.

2. **Drift Network (Probability Flow ODE Vector Field)**:
   - 10-block modular topology (`drift_head`, `drift_down1`, `drift_down2_conv`, `drift_down2_block`, `drift_mid1`, `spatial_split_attention`, `drift_mid2`, `drift_up2_conv`, `drift_up2_block`, `drift_up1`, `drift_tail`).
   - Inputs: Latent state $z_t \in \mathbb{R}^{8 \times 12 \times 12}$, continuous time $t \in [0, 1]$, and class label embedding $c \in \{0, \dots, 9, 10_{\text{uncond}}\}$.
   - Output: Velocity field $v_\theta(z_t, t, c) \in \mathbb{R}^{8 \times 12 \times 12}$.
   - Inference on MCU: 10 Euler steps $z_{t+\Delta t} = z_t + v_\theta(z_t, t, c) \cdot \Delta t$ starting from $z_0 \sim \mathcal{N}(0, 0.8^2 I)$.

---

## 🔬 Historical Lessons, Breakthroughs & Critical Analysis

### 1. The $19.18\text{ dB}$ vs $16.85\text{ dB}$ Metric Clarification
- **$19.18\text{ dB}$ (Epoch 390 Anchor)**: Pure direct VAE autoencoder loopback peak on the test split. Saved in `/root/sbridge/ckpt_archive/best_probe_ep390.pt`.
- **$16.85\text{ dB}$ (Live Online Generative Probe)**: Full generative diffusion sampling score (noise $\rightarrow$ 10-step ODE $\rightarrow$ Decoder). Generative synthesis scores slightly lower than direct ground-truth reconstruction.

### 2. The Lead-Lag Failure Mode in Joint Training
- When VAE and Drift are trained concurrently at full learning rates, the VAE manifold shifts faster than the 10-block Drift network can adapt.
- Generated samples fall slightly off-manifold, causing sudden PSNR drops ($16.8\text{ dB} \rightarrow 11.2\text{ dB}$) that required automated ratchet restores.

### 3. The Decoupled Rectified Flow Solution (Strategy 1 - Active)
- **Concept**: Permanently freeze the $25.31\text{ dB}$ champion VAE decoder/encoder.
- **Precomputed Manifold**: $20,000$ train latents and $8,000$ test latents are pre-extracted to `/root/sbridge/data/precomputed_ep390/`.
- **Training**: 100% of GPU compute trains the Drift network on straight-line Optimal Transport trajectories:
  $$\mathcal{L}_{\text{RFlow}} = \mathbb{E}_{t, z_0, z_1} \left[ \|v_\theta(z_t, t, y) - (z_1 - z_0)\|^2 \right], \quad z_t = (1-t)z_0 + t z_1$$
- **Empirical Results**:
  - Training speed: **~5.5 seconds per epoch** (vs 120s in joint mode).
  - Eliminates the class-mean brownish fog observed at high CFG scales.
  - Generates clear, high-contrast, structurally sharp images at CFG $2.5\text{–}3.5$.

---

## 📂 Key Files & Checkpoint Directory Map on Vast.ai

| Path | Purpose |
| :--- | :--- |
| `/root/sbridge/ckpt_archive/best_probe_ep390.pt` | Master historical champion ($19.18\text{ dB}$ / $25.31\text{ dB}$ VAE). |
| `/root/sbridge/latest.pt` | Active working checkpoint (restored from ep390). |
| `/root/sbridge/watch/best_rflow.pt` | Best Rectified Flow model checkpoint. |
| `/root/sbridge/data/precomputed_ep390/` | Pre-extracted static latents (`train_latents.pt`, `test_latents.pt`). |
| `/root/sbridge/scripts/train_rectified_flow.py` | Standalone Decoupled Rectified Flow training script. |
| `/root/sbridge/scripts/extract_latents_offline.py` | Latent extraction utility from frozen VAE. |
| `/root/sbridge/scripts/diag_inference.py` | Diagnostic inference & evaluation test suite. |
| `/root/sbridge/stats/rflow/` | Visual progression grids (`gen_rflow_ep*.png`). |

---

## 🛠️ Operational Commands for the Vast.ai AI Agent

```bash
# 1. Check GPU Load & Memory
ssh -p 24850 -o StrictHostKeyChecking=no root@ssh8.vast.ai "nvidia-smi"

# 2. Check Active Training Script Logs
ssh -p 24850 -o StrictHostKeyChecking=no root@ssh8.vast.ai "ls -lh /root/sbridge/stats/rflow/ | tail -n 15"

# 3. Run Diagnostic Inference & Quality Benchmark
ssh -p 24850 -o StrictHostKeyChecking=no root@ssh8.vast.ai "python3 /root/sbridge/scripts/diag_inference.py --ckpt /root/sbridge/watch/best_rflow.pt --out /root/sbridge/stats/diag_rflow --n 8"

# 4. Export Final Weights for STM32N6 Deployment
ssh -p 24850 -o StrictHostKeyChecking=no root@ssh8.vast.ai "python3 /root/sbridge/export_for_stm32.py --ckpt /root/sbridge/watch/best_rflow.pt"
```

---

## 🎯 Next Strategic Objectives for Vast.ai Training
1. Complete the 50-epoch Rectified Flow training run.
2. Run full evaluation across test split (PSNR, SSIM, FID).
3. If higher fidelity is required, test adding a lightweight **Latent Discriminator (Strategy 2)** or **2-Step Consistency Distillation (Strategy 3)**.
4. Export the finalized ONNX/weight blobs ready for compilation via ST.Edge AI Core.
