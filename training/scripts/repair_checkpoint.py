"""
Repair a corrupted enhanced_label_sb checkpoint in-place by:
  - renaming drift.head.weight_orig → drift.head.weight (spectral_norm removed
    from head in the current model definition; the trained weight lives under
    weight_orig in old checkpoints)
  - dropping any keys that no longer exist in the live model
  - resetting PercentileRescale.{low,high} buffer pairs whose magnitude > 5
    (these are the runaway buffers that crush a block's output to ~0)
  - resetting drift.output_scale and drift.time_scales when they drift past
    ~1.5× their default (0.1) — the scaling stack that amplified the 2026-05-27
    collapse to drift_norm ~60
  - resetting drift.{drift_mean,drift_std,n_samples} so adaptive clipping
    starts from a clean slate
  - dropping optimizer + scheduler states so resume creates fresh ones (avoids
    the parameter-group-mismatch error fixed in data_management.py)

Writes <ckpt>.repaired alongside the input. Does NOT modify the input.

Usage:
  python scripts/repair_checkpoint.py [path/to/latest.pt]

Default path: enhanced_label_sb/checkpoints/latest.pt
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import models  # noqa: E402


def fix(state, live, name):
    fixed = []

    # 1) drift.head: spectral_norm wrapper removed in current model.
    if "head.weight_orig" in state and "head.weight" in live and "head.weight" not in state:
        state["head.weight"] = state.pop("head.weight_orig")
        state.pop("head.weight_u", None)
        state.pop("head.weight_v", None)
        fixed.append("head: spectral_norm → plain (renamed weight_orig→weight)")

    # 2) Drop any keys the live model no longer has.
    extras = [k for k in list(state.keys()) if k not in live]
    for k in extras:
        state.pop(k)
    if extras:
        fixed.append(f"dropped {len(extras)} stale keys (first: {extras[:3]})")

    # 3) PercentileRescale buffers — reset any pair with |.| > 5.
    rescale_resets = 0
    for k in list(state.keys()):
        if not k.endswith(".rescale.low"):
            continue
        base = k[: -len(".low")]
        high_key = base + ".high"
        if high_key not in state:
            continue
        n = state[k].shape[0]
        if state[k].abs().max() > 5 or state[high_key].abs().max() > 5:
            state[k] = torch.zeros(n)
            state[high_key] = torch.ones(n)
            rescale_resets += 1
    if rescale_resets:
        fixed.append(f"reset {rescale_resets} runaway PercentileRescale buffer pair(s)")

    # 4) Trainable scaling that's drifted past sane bounds.
    for k, default in [("output_scale", 0.1), ("time_scales", 0.1)]:
        if k in state and state[k].abs().max() > 0.15:
            old = state[k].abs().max().item()
            state[k] = torch.full_like(state[k], default)
            fixed.append(f"reset {k} (was max={old:.3f}) → {default}")

    # 5) Adaptive-clip running stats (drift module only).
    reset_stats = False
    for k, dval in [("drift_mean", 0.0), ("drift_std", 1.0), ("n_samples", 0.0)]:
        if k in state:
            state[k] = torch.full_like(state[k], dval)
            reset_stats = True
    if reset_stats:
        fixed.append("reset drift_mean / drift_std / n_samples")

    print(f"=== {name} ===")
    if fixed:
        for line in fixed:
            print(f"  {line}")
    else:
        print("  (no changes)")


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "enhanced_label_sb/checkpoints/latest.pt"
    out_path = ckpt_path + ".repaired"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if "drift_state" in ckpt:
        fix(ckpt["drift_state"], models.LabelConditionedDrift().state_dict(), "DRIFT")
    if "vae_state" in ckpt:
        fix(ckpt["vae_state"], models.LabelConditionedVAE().state_dict(), "VAE")

    dropped = []
    for k in ("opt_vae_state", "opt_drift_state",
              "scheduler_vae_state", "scheduler_drift_state"):
        if k in ckpt:
            del ckpt[k]
            dropped.append(k)
    if dropped:
        print(f"\n=== Dropped (so resume builds fresh) ===\n  {dropped}")

    torch.save(ckpt, out_path)
    print(f"\n✅ Wrote {out_path}")
    print(f"   To activate: mv {ckpt_path}{{,.broken-$(date +%s)}}")
    print(f"                mv {out_path} {ckpt_path}")


if __name__ == "__main__":
    main()
