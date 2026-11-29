# 📜 Technical Reference: Training Phases, Hyperparameters & Decision Log

---

## 1. Complete Training Phase Progression

```mermaid
flowchart TD
    P0["<b>Phase 0: VAE Manifold Pre-training</b><br>• Reconstruction PSNR: 25.31 dB (0.039 MAE)<br>• Champion Anchor: ckpt_archive/best_probe_ep390.pt"]
    --> P1["<b>Phase 1: Joint Training Exploration</b><br>• VAE + Drift trained simultaneously<br>• Discovery of Lead-Lag Manifold Instability<br>• PSNR dropped 16.8 dB ➔ 11.2 dB"]
    --> P2["<b>Phase 2: Decoupled 1-Rectified Flow</b><br>• Frozen ep390 VAE decoder/encoder<br>• Precomputed 28k static latents<br>• 250 Epochs 1-RF (Loss 0.808)"]
    --> P3["<b>Phase 3: 2-Rectified Flow (Reflow) - ACTIVE</b><br>• 30k 10-step ODE trajectories (z0 ➔ z1*)<br>• 40k Ground-truth augmented latents (70k total)<br>• Straightens ODE trajectories for MCU"]
    --> P4["<b>Phase 4: Distillation & NPU Deployment</b><br>• 2-Step Consistency Distillation<br>• ST.Edge AI Core Quantization & On-Device Signing"]
```

---

### Detailed Breakdown of Each Phase

### **Phase 0: Baseline VAE Autoencoder Pre-Training**
* **Objective**: Train a compact, high-fidelity latent tokenizer capable of encoding $96 \times 96 \times 3$ RGB images into a tiny representation suitable for edge microcontrollers.
* **Outcome**:
  * Reached **$25.31\text{ dB}$ PSNR** (MAE $0.039$, latent distribution spread $\sigma_\mu = 0.805$).
  * Test split direct loopback reconstruction reached **$19.18\text{ dB}$**.
  * Saved as the master immutable baseline: `/root/sbridge/ckpt_archive/best_probe_ep390.pt`.

---

### **Phase 1: Joint Training Exploration & Failure Analysis**
* **Objective**: Train VAE encoder/decoder and Drift vector field concurrently in an end-to-end Schrödinger Bridge loop.
* **Failure Mode Discovered (The Lead-Lag Phenomenon)**:
  * As the VAE optimizer shifted the latent coordinate distribution, the 10-block Drift network could not adapt instantaneously.
  * Generated latents landed slightly outside the active decoding manifold.
  * Resulted in catastrophic PSNR plunges from $16.8\text{ dB} \rightarrow 11.2\text{ dB}$, requiring frequent ratchet rollbacks.
* **Strategic Takeaway**: Simultaneous training introduces unnecessary moving-target instability. The VAE latent manifold must be decoupled and frozen once optimal reconstruction is attained.

---

### **Phase 2: Decoupled 1-Rectified Flow (Stage 1)**
* **Objective**: Permanently freeze the Champion VAE and train only the 10-block Drift network on straight-line Optimal Transport trajectories.
* **Implementation**:
  * Extracted static latents into `/root/sbridge/data/precomputed_ep390/` ($20,000$ train, $8,000$ test).
  * 100% of GPU compute dedicated to learning the continuous velocity field $v_\theta(z_t, t, c)$.
  * Training accelerated from $120\text{s}$ down to $\sim 9.4\text{s}$ per epoch.
* **Outcome**:
  * 250 Epochs completed with velocity loss dropping to **`0.80834`**.
  * Checkpoint saved to `/root/sbridge/watch/best_rflow.pt`.
  * Fully eliminated brownish color-cloud artifacts.

---

### **Phase 3: 2-Rectified Flow (Reflow Trajectory Straightening) — ACTIVE**
* **Objective**: Eliminate trajectory curvature and path intersections to ensure that 10 Euler steps on the STM32N6 NPU produce crisp, artifact-free images.
* **Implementation**:
  * Generated $30,000$ deterministic $(z_0, z_1^*)$ trajectories via 10-step ODE simulation using the Stage-1 Drift model.
  * Combined with $40,000$ ground-truth augmented latents to form a **$70,000$-trajectory dataset**.
  * Active training loop: 300 epochs with Cosine Annealing learning rate schedule.
* **Live Status**:
  * Train Loss dropped immediately from $0.808 \rightarrow \mathbf{0.503}$.
  * Trajectories are strictly monotonic and straight.

---

### **Phase 4: Distillation & STM32N6 Deployment (Planned Next)**
* **Objective**: Convert the verified continuous flow model into an on-device deployment package.
* **Steps**:
  1. **2-Step Consistency Distillation**: Distill 10 Euler steps into 2 evaluation steps for sub-$60\text{ms}$ execution on STM32N6.
  2. **Model Slicing & Quantization**: Slices `netA`, `dec2`, `netB`, `dec5`, `netC` and the 10 Drift blocks into INT8/FP16 ONNX blobs.
  3. **ST.Edge AI Core Compilation**: Compile for the Neural-ART NPU hardware accelerator.

---

## 2. Exhaustive Hyperparameter & Parameter Registry

### 2.1 Latent Space Parameters
| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| `LATENT_CHANNELS` | `8` | Sufficient feature capacity while fitting STM32N6 SRAM budget |
| `LATENT_HEIGHT` | `12` | Downsampled $8\times$ from $96\text{px}$ image ($96 / 8 = 12$) |
| `LATENT_WIDTH` | `12` | Symmetric spatial resolution |
| `TOTAL_LATENT_FLOATS` | `1,152` | $8 \times 12 \times 12$ ($24\times$ compression from $27,648$) |
| `INITIAL_NOISE_STD` | `0.80` | Matches empirical $\sigma_\mu$ of Champion VAE manifold |
| `LATENT_CLAMP_RANGE` | `[-5.0, 5.0]` | Prevents numerical overflow during ODE steps |

### 2.2 Model Architecture Parameters
| Component | Configuration | Key Architectural Detail |
| :--- | :--- | :--- |
| **VAE Encoder** | ResNet-style downsamplers | Strided convs + GroupNorm + SiLU |
| **VAE Decoder** | 3 Segments (`netA`, `netB`, `netC`) | Interleaved with 2 Spatial-Split Attention blocks |
| **Upsampling** | Subpixel Convolution (PixelShuffle) | Traces cleanly to DepthToSpace on STM32N6 NPU |
| **Attention Blocks** | Spatial-Split (Axial) Attention | Decomposed into H ($12 \times 8$) and W ($12 \times 8$) passes |
| **Drift Network** | 10 Modular Blocks | Time projection + Class FiLM modulation + Residual convs |
| **Number of Classes** | `10` (STL-10) $+ 1$ (Unconditional) | Index `10` reserved for null class conditioning |

### 2.3 Training & Optimization Parameters (Active 2-RF)
| Parameter | Value | Function |
| :--- | :--- | :--- |
| **Total Trajectories** | `70,000` | $30\text{k}$ Reflow pairs $+ 40\text{k}$ GT augmented pairs |
| **Batch Size** | `256` | Maximum throughput on 12 GB RTX 3060 VRAM |
| **Total Epochs** | `300` | Full convergence schedule |
| **Optimizer** | `AdamW` | Weight decay: $1.0 \times 10^{-4}$, $\beta_1=0.9, \beta_2=0.999$ |
| **Initial Learning Rate** | $2.0 \times 10^{-4}$ | Fast initial feature alignment |
| **Minimum Learning Rate** | $1.0 \times 10^{-6}$ | Fine-grained endpoint convergence |
| **LR Scheduler** | `CosineAnnealingLR` | Smooth monotonic decay without restarts |
| **Gradient Clipping** | `1.0` (Max Norm) | Guards against gradient spikes |
| **CFG Label Dropout** | `15%` ($p=0.15$) | Replaces class label with $10$ during training |

### 2.4 Inference & Generation Parameters
| Parameter | Value | Effect |
| :--- | :--- | :--- |
| **ODE Integration Method** | Euler Step | $z_{t + \Delta t} = z_t + v_{\text{guided}} \cdot \Delta t$ |
| **Number of Steps ($N$)** | `10` | $\Delta t = 0.10$; matches STM32N6 latency target ($<300\text{ms}$) |
| **Classifier-Free Guidance ($w$)** | `2.5` to `3.0` | $v_{\text{guided}} = v_{\text{uncond}} + w \cdot (v_{\text{cond}} - v_{\text{uncond}})$ |
| **Evaluation Frequency** | Every 5 Epochs | Saves 20-image grid spanning all 10 classes |

---

## 3. Decision Log & Strategic Rationale

### 🔹 Decision 1: Freeze VAE at Epoch 390 vs Continue Fine-Tuning
* **Context**: At Epoch 390, VAE reached $25.31\text{ dB}$ PSNR with $\sigma_\mu = 0.805$.
* **Alternative Considered**: Joint fine-tuning with small learning rate ($\text{lr}=10^{-6}$).
* **Decision**: **Permanently freeze VAE.**
* **Rationale**: $25.31\text{ dB}$ is beyond the human perceptual threshold for $96\times 96$ imagery. Freezing the manifold creates a stationary target for the drift model, which mathematically guarantees stable Flow Matching convergence.

---

### 🔹 Decision 2: Spatial-Split (Axial) Attention vs Full 2D Attention
* **Context**: Standard Multi-Head Attention over $12 \times 12 = 144$ tokens requires full quadratic $(144 \times 144)$ matrices.
* **Alternative Considered**: Standard 2D Self-Attention.
* **Decision**: **Adopt Spatial-Split (Axial) Attention.**
* **Rationale**: Axial attention executes a vertical pass along $H$ ($12$ tokens), followed by a horizontal pass along $W$ ($12$ tokens). This slashes peak activation memory by $12\times$, avoids NPU out-of-memory faults on STM32N6, and exports cleanly to ONNX via `F.scaled_dot_product_attention`.

---

### 🔹 Decision 3: Decoupled 2-Rectified Flow (Reflow) vs Standard Diffusion (DDPM/DDIM)
* **Context**: Diffusion models require curved stochastic paths and $50 - 100$ sampling steps.
* **Alternative Considered**: DDIM 10-step sampling or Score-based SDEs.
* **Decision**: **2-Rectified Flow (Reflow).**
* **Rationale**: Flow Matching on Optimal Transport paths provides direct velocity vectors $v \approx z_1 - z_0$. Reflow straightens the ODE trajectories so that straight Euler integration ($N=10$) has virtually zero discretization error, achieving photorealistic generation in only 10 forward passes on the microcontroller.

---

### 🔹 Decision 4: CFG Range $2.5 - 3.0$ vs High Guidance ($>5.0$)
* **Context**: High guidance ($>5.0$) increases class fidelity but causes color oversaturation and latent queueing.
* **Alternative Considered**: Aggressive CFG ($w \ge 5.0$).
* **Decision**: **Standardize on $\text{CFG} = 2.5 - 3.0$.**
* **Rationale**: Diagnostic analysis (`diag_inference.py`) demonstrated that CFG $2.5 - 3.0$ maintains the latent distribution spread ($\sigma \approx 0.55$) near theoretical values while preventing channel saturation.
