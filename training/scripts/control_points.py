#!/usr/bin/env python3
"""control_points.py — points de contrôle d'état du training (inspection à froid).

Lit latest.pt SANS toucher au trainer (lecture CPU, weights_only=False) et
imprime les valeurs internes que les logs ne montrent pas :
  - normes de poids par module (vae encoder/decoder/other, drift)
  - distance EMA↔live (validation du suivi)
  - distance live↔ancre (vae_ref) par module (le ratchet, module par module)
  - mu_ref percentiles via encode d'un batch fixe STL-10 test (5 images)
  - sanity: clés absentes/ajoutées entre latest et vae_ref

Usage (sur la box, pendant que le trainer tourne — lecture seule, RAM ~1Go):
    python3 scripts/control_points.py [--batch 8] [--save JSON]
"""
import argparse
import json
import math
import os
import sys

import torch

REPO = "/root/sbridge"
sys.path.insert(0, os.path.join(REPO, "src"))
import models  # noqa: E402
import data_management as dm  # noqa: E402


def module_groups(state):
    g = {"enc": [0.0, 0.0], "dec": [0.0, 0.0], "oth": [0.0, 0.0]}
    for k, v in state.items():
        if not (torch.is_tensor(v) and v.is_floating_point()):
            continue
        key = "dec" if "dec" in k else ("enc" if "enc" in k else "oth")
        g[key][0] += float(v.float().norm() ** 2)
    return g


def rel_dist(a, b):
    """||a-b||/||b|| sur les clés communes (tenseurs float, formes égales)."""
    td = tl = 0.0
    missing = []
    for k, v in a.items():
        if not (torch.is_tensor(v) and v.is_floating_point()):
            continue
        r = b.get(k)
        if r is None or r.shape != v.shape:
            missing.append(k)
            continue
        vf = v.float()
        td += float((vf - r.float()).norm() ** 2)
        tl += float(vf.norm() ** 2)
    return (math.sqrt(td) / math.sqrt(tl) if tl > 0 else 0.0), missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(
        REPO, "enhanced_label_sb", "checkpoints", "latest.pt"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    torch.set_num_threads(6)
    out = {}

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    out["ckpt_epoch"] = ck.get("epoch")
    out["ckpt_step"] = ck.get("step")
    out["ckpt_phase"] = ck.get("phase")

    vae_state = ck["vae_state"]
    drift_state = ck.get("drift_state", {})
    ema_state = ck.get("ema_vae_state", {})
    ref_state = ck.get("vae_ref_state", {})

    # 1. normes de poids par module
    vae_groups = module_groups(vae_state)
    out["vae_w_norm"] = {k: round(math.sqrt(v[0]), 2) for k, v in vae_groups.items()}
    if drift_state:
        dg = module_groups(drift_state)
        out["drift_w_norm"] = {k: round(math.sqrt(v[0]), 2) for k, v in dg.items()}

    # 2. EMA↔live
    if ema_state:
        d, miss = rel_dist(ema_state, vae_state)
        out["ema_vs_live_rel"] = round(d, 4)
        out["ema_vs_live_missing"] = len(miss)

    # 3. live↔ancre par module (le ratchet)
    if ref_state:
        d, miss = rel_dist(vae_state, ref_state)
        out["live_vs_ref_rel"] = round(d, 4)
        rg = module_groups(ref_state)
        out["ref_w_norm"] = {k: round(math.sqrt(v[0]), 2) for k, v in rg.items()}

    # 4. mu_ref percentiles via encode sur batch fixe STL-10 test
    try:
        import torchvision.transforms as T
        import torchvision.datasets as tvd
        tf = T.Compose([
            T.Resize((96, 96), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
        ds = tvd.STL10(root=os.path.join(REPO, "data"), split="test",
                       download=False, transform=tf)
        xs = torch.stack([ds[i][0] for i in range(args.batch)])

        vae = models.LabelConditionedVAE()
        dm.flexible_load(vae, vae_state)
        vae.eval()
        labels = torch.zeros(args.batch, dtype=torch.long)
        with torch.no_grad():
            mu_live, _ = vae.encode(xs, labels)
        out["mu_live"] = {"p5": round(torch.quantile(mu_live.float().flatten(), 0.05).item(), 3),
                          "p50": round(torch.quantile(mu_live.float().flatten(), 0.5).item(), 3),
                          "p95": round(torch.quantile(mu_live.float().flatten(), 0.95).item(), 3),
                          "std": round(mu_live.float().std().item(), 4)}

        if ref_state:
            ref_vae = models.LabelConditionedVAE()
            dm.flexible_load(ref_vae, ref_state)
            ref_vae.eval()
            with torch.no_grad():
                mu_ref, _ = ref_vae.encode(xs, labels)
            out["mu_ref"] = {"p5": round(torch.quantile(mu_ref.float().flatten(), 0.05).item(), 3),
                             "p50": round(torch.quantile(mu_ref.float().flatten(), 0.5).item(), 3),
                             "p95": round(torch.quantile(mu_ref.float().flatten(), 0.95).item(), 3),
                             "std": round(mu_ref.float().std().item(), 4)}
            out["mu_mse_live_ref"] = round(torch.nn.functional.mse_loss(
                mu_live.float(), mu_ref.float()).item(), 4)
        if ema_state:
            ema_vae = models.LabelConditionedVAE()
            dm.flexible_load(ema_vae, ema_state)
            ema_vae.eval()
            with torch.no_grad():
                mu_ema, _ = ema_vae.encode(xs, labels)
            rec = ema_vae.decode(mu_ema, labels)
            mse = torch.nn.functional.mse_loss(rec, xs).item()
            out["ema_probe_psnr"] = round(10 * math.log10(1.0 / max(mse, 1e-12)), 2)
    except Exception as e:
        out["probe_error"] = str(e)[:200]

    print(json.dumps(out, indent=2))
    if args.save:
        with open(args.save, "w") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
