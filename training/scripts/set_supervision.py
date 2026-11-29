#!/usr/bin/env python3
"""
set_supervision.py — Remote & Local Supervision Controller for Schrödinger Bridge & VAE Training.

Allows querying and updating supervision hyperparameters on-the-fly without restarting training:
- Supervision mode: manual, auto, joint, recon_priority, drift_priority, frozen_decoder
- Manual control: --force-manual (locks manual mode and disables internal auto-supervision)
- Reconstruction scale (PHASE3_RECON_SCALE, RECON_WEIGHT)
- Consistency anchor (CONSISTENCY_WEIGHT)
- ODE Drift weight (DRIFT_WEIGHT, DRIFT_LR_MULTIPLIER)
- Latent floor & dispersion (MU_STD_FLOOR, MU_STD_FLOOR_WEIGHT, DIVERSITY_WEIGHT)
- LR boost & EMA (LR_BOOST_FACTOR, EMA_DECAY)
- Target PSNR & mu_std windows (TARGET_PSNR_MIN/MAX, TARGET_MU_STD_MIN/MAX)

Usage Examples:
    # 1. Inspect current active knobs:
    python3 scripts/set_supervision.py --remote --status

    # 2. Force manual supervision & disable internal auto-modifications:
    python3 scripts/set_supervision.py --remote --force-manual

    # 3. Fine-tune reconstruction scale and consistency anchor:
    python3 scripts/set_supervision.py --remote --recon-scale 0.05 --consistency 4.2

    # 4. Set complete manual strategy in one command:
    python3 scripts/set_supervision.py --remote --force-manual --recon-scale 0.05 --consistency 4.2 --floor-weight 2.5 --mu-floor 0.72 --lr-boost 1.0 --ema-decay 0.9995
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OVERRIDES_PATH = ROOT / "enhanced_label_sb" / "config_overrides.json"

DEFAULT_SSH_HOST = "ssh8.vast.ai"
DEFAULT_SSH_PORT = 24850
DEFAULT_SSH_USER = "root"
REMOTE_OVERRIDES_PATH = "/root/sbridge/enhanced_label_sb/config_overrides.json"


def get_current_overrides(remote=False, host=DEFAULT_SSH_HOST, port=DEFAULT_SSH_PORT, user=DEFAULT_SSH_USER):
    if remote:
        cmd = f"cat {REMOTE_OVERRIDES_PATH} 2>/dev/null || echo '{{}}'"
        ssh_cmd = ["ssh", "-p", str(port), "-o", "StrictHostKeyChecking=no", f"{user}@{host}", cmd]
        res = subprocess.run(ssh_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and res.stdout.strip():
            try:
                return json.loads(res.stdout.strip())
            except Exception:
                return {}
        return {}
    else:
        if OVERRIDES_PATH.exists():
            try:
                with open(OVERRIDES_PATH) as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}


def save_overrides(data, remote=False, host=DEFAULT_SSH_HOST, port=DEFAULT_SSH_PORT, user=DEFAULT_SSH_USER):
    json_str = json.dumps(data, indent=2)
    if remote:
        escaped = json_str.replace("'", "'\\''")
        cmd = f"mkdir -p $(dirname {REMOTE_OVERRIDES_PATH}) && echo '{escaped}' > {REMOTE_OVERRIDES_PATH}"
        ssh_cmd = ["ssh", "-p", str(port), "-o", "StrictHostKeyChecking=no", f"{user}@{host}", cmd]
        res = subprocess.run(ssh_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"❌ Failed to write remote overrides: {res.stderr.strip()}", file=sys.stderr)
            return False
        print(f"✅ Remote supervision updated at {REMOTE_OVERRIDES_PATH}")
        return True
    else:
        OVERRIDES_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = OVERRIDES_PATH.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            f.write(json_str + "\n")
        os.replace(tmp, OVERRIDES_PATH)
        print(f"✅ Local supervision updated at {OVERRIDES_PATH}")
        return True


def main():
    parser = argparse.ArgumentParser(description="Dynamic Supervision Controller for SB & VAE Training")
    parser.add_argument("--status", action="store_true", help="Print current active supervision knobs")
    parser.add_argument("--remote", action="store_true", help="Apply to remote Vast.ai instance")
    parser.add_argument("--host", type=str, default=DEFAULT_SSH_HOST, help="Remote SSH host")
    parser.add_argument("--port", type=int, default=DEFAULT_SSH_PORT, help="Remote SSH port")
    parser.add_argument("--user", type=str, default=DEFAULT_SSH_USER, help="Remote SSH user")

    # Supervision mode switches
    parser.add_argument("--mode", type=str,
                        choices=["manual", "auto", "joint", "recon_priority", "drift_priority", "frozen_decoder"],
                        help="Set supervision mode (manual gives 100% external control)")
    parser.add_argument("--force-manual", action="store_true",
                        help="Force manual mode and disable dynamic supervision in one flag")
    parser.add_argument("--enable-dynamic", action="store_true", help="Enable closed-loop dynamic regulation")
    parser.add_argument("--disable-dynamic", action="store_true", help="Disable closed-loop dynamic regulation")

    # Target windows
    parser.add_argument("--target-psnr", nargs=2, type=float, metavar=("MIN", "MAX"),
                        help="Set target PSNR window in dB (e.g. 16.5 19.5)")
    parser.add_argument("--target-mu-std", nargs=2, type=float, metavar=("MIN", "MAX"),
                        help="Set target latent mu_std window (e.g. 0.70 0.85)")

    # Loss weights and scales
    parser.add_argument("--recon-scale", type=float, help="Set PHASE3_RECON_SCALE (e.g. 0.05)")
    parser.add_argument("--recon-weight", type=float, help="Set RECON_WEIGHT (e.g. 6.0)")
    parser.add_argument("--consistency", type=float, help="Set CONSISTENCY_WEIGHT (e.g. 4.2)")
    parser.add_argument("--drift-weight", type=float, help="Set DRIFT_WEIGHT (e.g. 3.0)")
    parser.add_argument("--drift-lr-mult", type=float, help="Set DRIFT_LR_MULTIPLIER (e.g. 0.35)")
    parser.add_argument("--diversity", type=float, help="Set DIVERSITY_WEIGHT (e.g. 0.35)")
    parser.add_argument("--mu-floor", type=float, help="Set MU_STD_FLOOR (e.g. 0.72)")
    parser.add_argument("--floor-weight", type=float, help="Set MU_STD_FLOOR_WEIGHT (e.g. 2.5)")
    parser.add_argument("--contrastive-factor", type=float, help="Set PHASE2_CONTRASTIVE_FACTOR (e.g. 0.0)")
    parser.add_argument("--lr-boost", type=float, help="Set LR_BOOST_FACTOR (e.g. 1.0)")
    parser.add_argument("--ema-decay", type=float, help="Set EMA_DECAY (e.g. 0.9995)")

    args = parser.parse_args()

    current = get_current_overrides(remote=args.remote, host=args.host, port=args.port, user=args.user)

    if args.status or len(sys.argv) == 1:
        loc = f"Remote ({args.host}:{args.port})" if args.remote else "Local"
        print(f"\n📋 Active Dynamic Supervision Knobs [{loc}]:")
        print("=" * 55)
        for k, v in sorted(current.items()):
            print(f"  • {k:28s}: {v}")
        if not current:
            print("  (Using default configuration from config.py)")
        print("=" * 55)
        return

    updates = {}
    if args.force_manual:
        updates["SUPERVISION_MODE"] = "manual"
        updates["DYNAMIC_SUPERVISION_ENABLED"] = False
    else:
        if args.mode:
            updates["SUPERVISION_MODE"] = args.mode
        if args.enable_dynamic:
            updates["DYNAMIC_SUPERVISION_ENABLED"] = True
        elif args.disable_dynamic:
            updates["DYNAMIC_SUPERVISION_ENABLED"] = False

    if args.target_psnr:
        updates["TARGET_PSNR_MIN"] = float(args.target_psnr[0])
        updates["TARGET_PSNR_MAX"] = float(args.target_psnr[1])
    if args.target_mu_std:
        updates["TARGET_MU_STD_MIN"] = float(args.target_mu_std[0])
        updates["TARGET_MU_STD_MAX"] = float(args.target_mu_std[1])
    if args.recon_scale is not None:
        updates["PHASE3_RECON_SCALE"] = float(args.recon_scale)
    if args.recon_weight is not None:
        updates["RECON_WEIGHT"] = float(args.recon_weight)
    if args.consistency is not None:
        updates["CONSISTENCY_WEIGHT"] = float(args.consistency)
    if args.drift_weight is not None:
        updates["DRIFT_WEIGHT"] = float(args.drift_weight)
    if args.drift_lr_mult is not None:
        updates["DRIFT_LR_MULTIPLIER"] = float(args.drift_lr_mult)
    if args.diversity is not None:
        updates["DIVERSITY_WEIGHT"] = float(args.diversity)
    if args.mu_floor is not None:
        updates["MU_STD_FLOOR"] = float(args.mu_floor)
    if args.floor_weight is not None:
        updates["MU_STD_FLOOR_WEIGHT"] = float(args.floor_weight)
    if args.contrastive_factor is not None:
        updates["PHASE2_CONTRASTIVE_FACTOR"] = float(args.contrastive_factor)
    if args.lr_boost is not None:
        updates["LR_BOOST_FACTOR"] = float(args.lr_boost)
    if args.ema_decay is not None:
        updates["EMA_DECAY"] = float(args.ema_decay)

    if updates:
        current.update(updates)
        save_overrides(current, remote=args.remote, host=args.host, port=args.port, user=args.user)
        print("\nUpdated settings:")
        for k, v in updates.items():
            print(f"  • {k} -> {v}")
    else:
        print("No changes specified. Use --help to view available options.")


if __name__ == "__main__":
    main()
