#!/usr/bin/env python3
"""PSNR gate (decode(mu)) without torchvision — reads STL10 binaries directly.

Usage: python3 scripts/psnr_gate.py CKPT [--label 7] [--n 8]
Prefers ema_vae_state (what generation uses), falls back to vae_state.
Reports PSNR of decode(mu) on real images: >= 20 dB = healthy decoder
(same gate as diag_inference.py TEST 1, but torch-only so it runs on boxes
without torchvision, e.g. the local openvhdl machine)."""
import sys, os, math, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import torch
import numpy as np
import config
import models

# Same standardized descriptions the trainer conditions on (data_management is
# not importable here — it pulls torchvision).
DESC = ["an airplane flying in the sky", "a bird perched on a branch",
        "a car driving on the road", "a cat sitting on a couch",
        "a deer in a forest", "a dog playing in the park",
        "a horse running in a field", "a monkey climbing a tree",
        "a ship sailing on water", "a truck on the highway"]


def to_bytes(text, n=config.MAX_TEXT_BYTES):
    b = list(text.encode('utf-8'))[:n]
    return b + [256] * (n - len(b))          # PAD token 256, like data_management


ap = argparse.ArgumentParser()
ap.add_argument('ckpt')
ap.add_argument('--label', type=int, default=7)
ap.add_argument('--n', type=int, default=8)
ap.add_argument('--live', action='store_true', help='force vae_state (skip EMA)')
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
key = 'vae_state' if args.live else ('ema_vae_state' if 'ema_vae_state' in ck else 'vae_state')
state = ck.get(key)
if state is None:
    sys.exit(f"no {'/' .join(['vae_state', 'ema_vae_state'])} in {args.ckpt} (keys: {list(ck.keys())})")

vae = models.LabelConditionedVAE()
missing, unexpected = vae.load_state_dict(state, strict=False)
if missing or unexpected:
    print(f"load: {len(missing)} missing, {len(unexpected)} unexpected keys")
vae.eval()

X = np.fromfile(os.path.join(config.REPO_ROOT, 'data', 'stl10_binary', 'train_X.bin'),
                dtype=np.uint8).reshape(-1, 3, 96, 96)
y = np.fromfile(os.path.join(config.REPO_ROOT, 'data', 'stl10_binary', 'train_y.bin'),
                dtype=np.uint8).astype(int) - 1          # STL10 labels are 1-indexed
idx = np.where(y == args.label)[0][:args.n]
if len(idx) < args.n:
    sys.exit(f"not enough images for label {args.label}")

x = torch.tensor(X[idx], dtype=torch.float32).div_(127.5).sub_(1.0)
lb = torch.full((args.n,), args.label, dtype=torch.long)
tb = torch.tensor([to_bytes(DESC[args.label])] * args.n, dtype=torch.long)
sid = torch.zeros(args.n, dtype=torch.long)

with torch.no_grad():
    mu, _ = vae.encode(x, lb, tb, sid)
    img = vae.decode(mu, lb, tb, sid)

mse = ((img - x) ** 2).mean().item()
psnr = 10 * math.log10(1.0 / max(mse, 1e-12))
print(f"{os.path.basename(args.ckpt)} [{key}] label={args.label} n={args.n}: "
      f"PSNR={psnr:.2f} dB  mu_std={mu.std().item():.4f}  epoch={ck.get('epoch', '?')}  "
      f"gate: {'OK (>=20)' if psnr >= 20 else 'BOTTLENECK (<20)'}")
