#!/usr/bin/env python3
"""
scripts/strategy_evaluator.py
Automated Multi-Strategy Realism & Quality Evaluation Engine
Benchmarks and compares multiple inference, guidance, and sampling strategies
against the ground truth clean champion baseline.
"""

import os, sys, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
from PIL import Image

sys.path.insert(0, 'src')
import models

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------------------------------------------------
# 1. Strategy Samplers
# -------------------------------------------------------------

def sample_standard_euler(drift, z0, c, steps=10, cfg_scale=1.5):
    """Strategy 1: Standard First-Order Euler Flow (Baseline)"""
    dt = 1.0 / steps
    z = z0.clone()
    for i in range(steps):
        t_val = i * dt
        t_tensor = torch.full((z.size(0),), t_val, device=z.device)
        v_cond = drift(z, t_tensor, c)
        if cfg_scale > 1.0:
            v_uncond = drift(z, t_tensor, torch.full_like(c, 10))
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
        else:
            v = v_cond
        z = z + dt * v
    return z

def sample_midpoint_cosine_cfg(drift, z0, c, steps=10, cfg_scale=2.2):
    """Strategy 2: 2nd-Order Midpoint ODE + Cosine Tapered CFG"""
    dt = 1.0 / steps
    z = z0.clone()
    for i in range(steps):
        t_val = i * dt
        cfg_t = 1.0 + (cfg_scale - 1.0) * math.sin(math.pi * t_val)
        t_tensor = torch.full((z.size(0),), t_val, device=z.device)
        
        v_cond = drift(z, t_tensor, c)
        v_uncond = drift(z, t_tensor, torch.full_like(c, 10))
        v1 = v_uncond + cfg_t * (v_cond - v_uncond)
        
        z_mid = z + 0.5 * dt * v1
        t_mid = torch.full((z.size(0),), t_val + 0.5 * dt, device=z.device)
        v_c2 = drift(z_mid, t_mid, c)
        v_u2 = drift(z_mid, t_mid, torch.full_like(c, 10))
        v2 = v_u2 + cfg_t * (v_c2 - v_u2)
        
        z = z + dt * v2
    return z

def sample_contrastive_orthogonal(drift, z0, c, steps=10, cfg_scale=2.2, contrast_weight=0.35):
    """Strategy 3: Contrastive Multi-Class Orthogonal Projection (Sharpening edges by removing class ambiguity)"""
    dt = 1.0 / steps
    z = z0.clone()
    for i in range(steps):
        t_val = i * dt
        cfg_t = 1.0 + (cfg_scale - 1.0) * math.sin(math.pi * t_val)
        t_tensor = torch.full((z.size(0),), t_val, device=z.device)
        
        # Target class drift
        v_cond = drift(z, t_tensor, c)
        v_uncond = drift(z, t_tensor, torch.full_like(c, 10))
        
        # Random negative class (different from target c)
        c_neg = (c + torch.randint(1, 10, (c.size(0),), device=c.device)) % 10
        v_neg = drift(z, t_tensor, c_neg)
        
        # Contrastive guidance: reinforce positive direction, suppress negative interference
        v_guided = v_uncond + cfg_t * (v_cond - v_uncond) - contrast_weight * (v_neg - v_uncond)
        
        # Midpoint integration
        z_mid = z + 0.5 * dt * v_guided
        t_mid = torch.full((z.size(0),), t_val + 0.5 * dt, device=z.device)
        
        v_c2 = drift(z_mid, t_mid, c)
        v_u2 = drift(z_mid, t_mid, torch.full_like(c, 10))
        v_n2 = drift(z_mid, t_mid, c_neg)
        v2 = v_u2 + cfg_t * (v_c2 - v_u2) - contrast_weight * (v_n2 - v_u2)
        
        z = z + dt * v2
    return z

def sample_predictor_corrector_langevin(drift, z0, c, steps=10, cfg_scale=2.0, langevin_step=0.08):
    """Strategy 4: Predictor-Corrector Schrödinger Bridge Sampler (adds micro-Langevin refinement)"""
    dt = 1.0 / steps
    z = z0.clone()
    for i in range(steps):
        t_val = i * dt
        cfg_t = 1.0 + (cfg_scale - 1.0) * math.sin(math.pi * t_val)
        t_tensor = torch.full((z.size(0),), t_val, device=z.device)
        
        # 1. Predictor (Midpoint)
        v_cond = drift(z, t_tensor, c)
        v_uncond = drift(z, t_tensor, torch.full_like(c, 10))
        v = v_uncond + cfg_t * (v_cond - v_uncond)
        z = z + dt * v
        
        # 2. Corrector (Langevin micro-step in high-entropy regime t < 0.6)
        if t_val < 0.6:
            noise = torch.randn_like(z)
            z = z + math.sqrt(2 * langevin_step * dt) * noise * (1.0 - t_val)
            # Re-align drift
            v_corr = drift(z, t_tensor, c)
            z = z + 0.5 * langevin_step * dt * (v_corr - z)
    return z

def sample_high_frequency_boosted(drift, z0, c, steps=10, cfg_scale=2.2, boost_alpha=0.15):
    """Strategy 5: Latent High-Frequency Spectral Equalization (L-HFSE)"""
    z = sample_midpoint_cosine_cfg(drift, z0, c, steps=steps, cfg_scale=cfg_scale)
    # High-pass Laplacian filter on latent channels [B, 8, 12, 12]
    kernel = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32, device=z.device).view(1, 1, 3, 3)
    kernel = kernel.repeat(8, 1, 1, 1)
    lap = F.conv2d(z, kernel, padding=1, groups=8)
    z_boosted = z + boost_alpha * lap
    return z_boosted

# -------------------------------------------------------------
# 2. Evaluation Metrics Suite
# -------------------------------------------------------------

def evaluate_image_tensor(imgs_tensor, ref_mean=(104.4, 96.3, 89.6), ref_std=(60.4, 59.0, 58.4)):
    """Computes comprehensive quantitative quality & realism metrics."""
    # Convert [B, 3, H, W] in [0, 1] to uint8 numpy [B, H, W, 3]
    arr = (imgs_tensor * 255.0).clamp(0, 255).permute(0, 2, 3, 1).cpu().numpy()
    
    r_m = float(np.mean(arr[..., 0]))
    g_m = float(np.mean(arr[..., 1]))
    b_m = float(np.mean(arr[..., 2]))
    
    r_s = float(np.std(arr[..., 0]))
    g_s = float(np.std(arr[..., 1]))
    b_s = float(np.std(arr[..., 2]))
    
    # Delta E Color Error against Clean Baseline Ground Truth
    delta_e = math.sqrt((r_m - ref_mean[0])**2 + (g_m - ref_mean[1])**2 + (b_m - ref_mean[2])**2)
    std_error = math.sqrt((r_s - ref_std[0])**2 + (g_s - ref_std[1])**2 + (b_s - ref_std[2])**2)
    
    # High-Frequency Energy (Sharpness via Sobel/Laplacian)
    gray = 0.2989 * arr[..., 0] + 0.5870 * arr[..., 1] + 0.1140 * arr[..., 2]
    dx = np.diff(gray, axis=2)
    dy = np.diff(gray, axis=1)
    sharpness = float(np.mean(dx**2) + np.mean(dy**2))
    
    # Contrast & Dynamic Range
    dynamic_range = float(np.percentile(arr, 99) - np.percentile(arr, 1))
    
    # Total Composite Quality Score (Higher is sharper & closer to real manifold)
    # Balanced score penalizing color skew while rewarding clean high-frequency sharpness
    quality_score = sharpness / (1.0 + 0.5 * delta_e + 0.5 * std_error)
    
    return {
        'r_mean': r_m, 'g_mean': g_m, 'b_mean': b_m,
        'r_std': r_s, 'g_std': g_s, 'b_std': b_s,
        'delta_e': delta_e,
        'std_err': std_error,
        'sharpness': sharpness,
        'dynamic_range': dynamic_range,
        'quality_score': quality_score
    }

# -------------------------------------------------------------
# 3. Main Benchmark Execution
# -------------------------------------------------------------

def run_benchmark():
    os.makedirs('stats', exist_ok=True)
    os.makedirs('downloaded_images/strategy_comparisons', exist_ok=True)
    
    ckpt_path = 'remote_downloads/checkpoints/best_cg_dsot.pt'
    if not os.path.exists(ckpt_path):
        ckpt_path = 'remote_downloads/checkpoints/best_cg_dsot_ep050_champion.pt'
        
    print(f"=== Running Multi-Strategy Realism Benchmark on {device} ===")
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    
    vae = models.LabelConditionedVAE().to(device)
    vae.load_state_dict(ckpt['vae_state'])
    vae.eval()
    
    drift = models.LabelConditionedDrift().to(device)
    drift.load_state_dict(ckpt['drift_state'])
    drift.eval()
    
    strategies = [
        ("Strat_1_Euler_Baseline", sample_standard_euler),
        ("Strat_2_Midpoint_CosineCFG", sample_midpoint_cosine_cfg),
        ("Strat_3_Contrastive_Orthogonal", sample_contrastive_orthogonal),
        ("Strat_4_Predictor_Corrector_Langevin", sample_predictor_corrector_langevin),
        ("Strat_5_Latent_HF_Boosted", sample_high_frequency_boosted)
    ]
    
    # Fixed evaluation seed across 100 images (10 samples x 10 classes)
    torch.manual_seed(42)
    eval_z0 = torch.randn(100, 8, 12, 12, device=device)
    eval_c = torch.arange(10, device=device).repeat(10)
    
    results = []
    
    print("\n" + "="*115)
    print(f"{'Strategy Name':<35} | {'Sharpness':<10} | {'ΔE Color':<9} | {'Mean RGB':<18} | {'Dyn Range':<9} | {'Quality Score':<12}")
    print("="*115)
    
    for name, sampler_fn in strategies:
        with torch.no_grad():
            zt = sampler_fn(drift, eval_z0, eval_c)
            # Latent variance normalization
            zt = torch.clamp(zt, -3.5, 3.5) * (0.80 / zt.std())
            imgs = (vae.decode(zt, eval_c).clamp(-1, 1) * 0.5 + 0.5)
            
        metrics = evaluate_image_tensor(imgs)
        
        # Save visual comparison grid
        img_out_path = f"downloaded_images/strategy_comparisons/{name}.png"
        vutils.save_image(imgs, img_out_path, nrow=10)
        
        print(f"{name:<35} | {metrics['sharpness']:<10.2f} | {metrics['delta_e']:<9.2f} | ({metrics['r_mean']:.0f},{metrics['g_mean']:.0f},{metrics['b_mean']:.0f}){'':<6} | {metrics['dynamic_range']:<9.1f} | {metrics['quality_score']:<12.2f}")
        
        results.append((name, metrics, img_out_path))
        
    # Write summary CSV
    csv_path = 'stats/strategy_benchmark_matrix.csv'
    with open(csv_path, 'w') as f:
        f.write("Strategy,Sharpness,Delta_E_Color,Std_Error,Mean_R,Mean_G,Mean_B,Std_R,Std_G,Std_B,Dynamic_Range,Quality_Score,Image_Path\n")
        for name, m, path in results:
            f.write(f"{name},{m['sharpness']:.2f},{m['delta_e']:.2f},{m['std_err']:.2f},{m['r_mean']:.2f},{m['g_mean']:.2f},{m['b_mean']:.2f},{m['r_std']:.2f},{m['g_std']:.2f},{m['b_std']:.2f},{m['dynamic_range']:.2f},{m['quality_score']:.2f},{path}\n")
            
    print("="*115)
    print(f"All strategy grids and CSV benchmark matrix saved to: {csv_path}")

if __name__ == '__main__':
    run_benchmark()
