#!/usr/bin/env python3
"""swa_probe.py — SWA experiment: probe archived checkpoints individually and as
weight averages (SWA), with a DETERMINISTIC clean-data protocol (STL10 test split,
no augmentation), trainer-identical PSNR formula 10*log10(1/mse) on [-1,1] images.

Usage (on the box, CPU so the training keeps its GPU):
    python3 scripts/swa_probe.py ckpt1.pt ckpt2.pt [...] [--batch 16] [--combos all]
Output: PSNR per ckpt + per combo (pairwise with the best, all-N average).
"""
import argparse
import itertools
import os
import sys

import torch
import torchvision.transforms as T
import torchvision.datasets as tvd

REPO = "/root/sbridge"
sys.path.insert(0, os.path.join(REPO, "src"))
import models  # noqa: E402
import data_management as dm  # noqa: E402


def load_vae(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck.get("vae_state", ck.get("model_state"))
    vae = models.LabelConditionedVAE().to(device)
    dm.flexible_load(vae, state)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    return vae, ck.get("epoch")


def average_states(paths):
    acc = None
    n = 0
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        st = ck.get("vae_state", ck.get("model_state"))
        if acc is None:
            acc = {k: v.float().clone() for k, v in st.items()}
        else:
            for k, v in st.items():
                acc[k] += v.float()
        n += 1
    return {k: (v / n).to(next(iter(st.values())).dtype) for k, v in acc.items()}


@torch.no_grad()
def probe(vae, batch, device, labels):
    x = batch.to(device)
    y = labels.to(device)
    mu, _ = vae.encode(x, labels=y, text_bytes=None, source_id=None)
    rec = vae.decode(mu, labels=y, text_bytes=None, source_id=None)
    mse = torch.nn.functional.mse_loss(rec, x).item()
    return 10.0 * __import__("math").log10(1.0 / max(mse, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=32, help="number of test images")
    args = ap.parse_args()

    torch.set_num_threads(8)
    tf = T.Compose([
        T.Resize((96, 96), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.ToTensor(),
        T.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    ds = tvd.STL10(root=os.path.join(REPO, "data"), split="test", download=False, transform=tf)
    import config as _cfg
    _nc = getattr(_cfg, "NUM_CLASSES", 8)
    picked = [(ds[i][0], ds[i][1]) for i in range(len(ds)) if ds[i][1] < _nc][:args.n]
    xs = torch.stack([p[0] for p in picked])
    ys = torch.tensor([p[1] for p in picked])
    print(f"labels: {ys.tolist()}")
    print(f"protocol: {args.n} clean STL10-test images, PSNR=10*log10(1/mse) on [-1,1]")

    results = {}

    def eval_state(state, name):
        vae = models.LabelConditionedVAE().to(args.device)
        dm.flexible_load(vae, state)
        vae.eval()
        with torch.no_grad():
            results[name] = probe(vae, xs, args.device, ys)
        print(f"{name:40s} {results[name]:.2f} dB", flush=True)
        del vae

    # 1) individual checkpoints
    for p in args.ckpts:
        name = os.path.basename(p).replace("best_probe_", "").replace(".pt", "")
        vae, ep = load_vae(p, args.device)
        with torch.no_grad():
            results[name] = probe(vae, xs, args.device, ys)
        print(f"{name:40s} {results[name]:.2f} dB  (ep{ep})", flush=True)
        del vae

    # 2) SWA: best individual + pairs with it + all-N average
    best = max(results, key=results.get)
    best_path = next(p for p in args.ckpts
                     if os.path.basename(p).replace("best_probe_", "").replace(".pt", "") == best)
    others = [p for p in args.ckpts
              if os.path.basename(p).replace("best_probe_", "").replace(".pt", "") != best]

    for o in others:
        name = f"SWA({best}+{os.path.basename(o).replace('best_probe_','').replace('.pt','')})"
        eval_state(average_states([best_path, o]), name)

    if len(others) >= 2:
        name = f"SWA(all {len(args.ckpts)})"
        eval_state(average_states(args.ckpts), name)

    best_combo = max(results, key=results.get)
    print(f"\nBEST: {best_combo} = {results[best_combo]:.2f} dB "
          f"(record individuel {results[best]:.2f} dB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
