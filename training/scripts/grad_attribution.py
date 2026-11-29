#!/usr/bin/env python3
"""Attribution de gradients: quelle perte pousse mu hors du manifold du décodeur ?

Charge latest.pt (vae_state + vae_ref_state), prend un vrai batch STL-10,
et pour chaque perte de phase 2 (consistency, diversité) fait UN pas SGD
indépendant depuis le même état, puis mesure d(mu_std), d(mu_ref_mse) et la
norme du gradient encodeur. Méthode identique à la sonde InfoNCE du 21/09.
Usage: python3 scripts/grad_attribution.py [CKPT] [--steps N]
"""
import sys, os, math, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import torch
import numpy as np
import config
import models

DESC = ["an airplane flying in the sky", "a bird perched on a branch",
        "a car driving on the road", "a cat sitting on a couch",
        "a deer in a forest", "a dog playing in the park",
        "a horse running in a field", "a monkey climbing a tree",
        "a ship sailing on water", "a truck on the highway"]

def to_bytes(text, n=config.MAX_TEXT_BYTES):
    b = list(text.encode('utf-8'))[:n]
    return b + [256] * (n - len(b))

ap = argparse.ArgumentParser()
ap.add_argument('ckpt', nargs='?', default=os.path.expanduser('~/sbridge/enhanced_label_sb/checkpoints/latest.pt'))
ap.add_argument('--steps', type=int, default=5)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--n', type=int, default=32)
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
vae = models.LabelConditionedVAE()
vae.load_state_dict(ck.get('vae_state', ck.get('ema_vae_state')), strict=False)
vae_ref = models.LabelConditionedVAE()
if 'vae_ref_state' in ck:
    vae_ref.load_state_dict(ck['vae_ref_state'], strict=False)
else:
    vae_ref.load_state_dict(vae.state_dict(), strict=False)
vae_ref.eval()

X = np.fromfile(os.path.join(config.REPO_ROOT, 'data', 'stl10_binary', 'train_X.bin'),
                dtype=np.uint8).reshape(-1, 3, 96, 96)
y = np.fromfile(os.path.join(config.REPO_ROOT, 'data', 'stl10_binary', 'train_y.bin'),
                dtype=np.uint8).astype(int) - 1
idx = np.concatenate([np.where(y == l)[0][:args.n // 10] for l in range(10)])
x = torch.tensor(X[idx], dtype=torch.float32).div_(127.5).sub_(1.0)
lb = torch.tensor([y[i] for i in idx], dtype=torch.long)
tb = torch.tensor([to_bytes(DESC[l]) for l in lb], dtype=torch.long)
sid = torch.zeros(len(idx), dtype=torch.long)

print(f"ckpt={os.path.basename(args.ckpt)} epoch={ck.get('epoch','?')} batch={len(idx)} "
      f"steps={args.steps} lr={args.lr} (CPU)")

def encode_clean(v):
    was = v.training
    v.eval()
    with torch.no_grad():
        mu, _ = v.encode(x, lb, tb, sid)
    if was:
        v.train()
    return mu

mu0 = encode_clean(vae)
ref = encode_clean(vae_ref)
def metrics(v):
    m = encode_clean(v)
    return m.std().item(), ((m - ref) ** 2).mean().item()
base_std, base_ref = metrics(vae)
print(f"base: mu_std={base_std:.4f} mu_ref_mse={base_ref:.4f}")

def run(name, loss_fn, w):
    v = models.LabelConditionedVAE()
    v.load_state_dict(vae.state_dict(), strict=True)
    v.train()
    opt = torch.optim.SGD(v.parameters(), lr=args.lr)
    enc = [p for n, p in v.named_parameters()
           if any(k in n for k in ['enc_', 'label_emb', 'z_mean', 'z_logvar', 'source_emb', 'cond_proj'])]
    gn = 0.0
    for _ in range(args.steps):
        opt.zero_grad()
        mu, _ = v.encode(x, lb, tb, sid)
        loss = loss_fn(mu, ref) * w
        loss.backward()
        gn = math.sqrt(sum((p.grad ** 2).sum().item() for p in enc if p.grad is not None))
        opt.step()
    s, r = metrics(v)
    print(f"{name:14s} w={w:<4} mu_std {base_std:.4f}->{s:.4f} (d={s-base_std:+.4f}) "
          f"mu_ref_mse {base_ref:.4f}->{r:.4f} (d={r-base_ref:+.4f}) grad_norm={gn:.3f}")

run("consistency", lambda mu, ref: torch.nn.functional.mse_loss(mu, ref), 4.0)
run("diversity", lambda mu, ref: vae._channel_diversity_loss(mu), 1.5)
run("consistency", lambda mu, ref: torch.nn.functional.mse_loss(mu, ref), 1.0)
