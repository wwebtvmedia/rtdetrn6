"""
train.py — 3-Pass Training Loop for Latent Auto-Encoder Transformer.

Passes:
  1. mae      — Spatio-temporal MAE pre-training: encoder + Transformer + latent
                gate learn to predict masked tokens (cosine + L1 against EMA
                target), 64x64 metric depth, and motion-weighted consistency.
  2. rollout  — Multi-step rollout (K = 8-16 steps) with random drop-memory and
                light Gaussian noise on `mem` to prevent drift.
  3. finetune — Task fine-tuning: freezes or lowers LR on encoder/memory and
                trains the priority task head (keypoints / gesture / count)
                using strict video-level train/val splits.

Usage (smoke test on synthetic ray-traced-like sequences):
    python3 -m training.latent_ae.train --pass all --synthetic --epochs 1 --img-size 128

Usage (real/ray-traced .npz video directory):
    python3 -m training.latent_ae.train --pass all --data-dir path/to/npz_videos \
        --config training/configs/latent_ae_staircase.yaml
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import StaircaseVideoDataset, SyntheticRaySequenceDataset, strict_video_split
from .losses import LatentAELoss
from .model import LatentAutoEncoderTransformer


def _load_yaml_config(path: Optional[str]) -> Dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p}")
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load --config files.") from exc
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _build_dataloaders(
    args: argparse.Namespace,
    clip_len: int,
) -> tuple[DataLoader, DataLoader]:
    if args.synthetic:
        train_ds = SyntheticRaySequenceDataset(
            num_samples=args.synthetic_samples,
            clip_len=clip_len,
            img_size=args.img_size,
            seed=args.seed,
        )
        val_ds = SyntheticRaySequenceDataset(
            num_samples=max(4, args.synthetic_samples // 4),
            clip_len=clip_len,
            img_size=args.img_size,
            seed=args.seed + 99,
        )
    else:
        data_dir = Path(args.data_dir)
        npz_files = sorted(data_dir.glob("*.npz"))
        if not npz_files:
            raise FileNotFoundError(f"No .npz video files found in {data_dir}")
        by_id = {p.stem: p for p in npz_files}
        train_ids, val_ids, _ = strict_video_split(
            list(by_id.keys()),
            train_ratio=0.7,
            val_ratio=0.15,
            seed=args.seed,
        )
        train_ds = StaircaseVideoDataset([by_id[i] for i in train_ids], clip_len=clip_len, stride=2)
        val_ds = StaircaseVideoDataset([by_id[i] for i in val_ids], clip_len=clip_len, stride=clip_len)
        print(f"[SPLIT] Strict video split: train={len(train_ids)} videos ({len(train_ds)} clips), "
              f"val={len(val_ids)} videos ({len(val_ds)} clips)")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
    return train_loader, val_loader


def _move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def _amp_ctx(device: torch.device, amp: str):
    use_amp = device.type == "cuda" and amp in ("fp16", "bf16")
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp)


def run_pass_mae(
    model: LatentAutoEncoderTransformer,
    criterion: LatentAELoss,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    mask_ratio: float,
    tube_mask_prob: float,
    ema_momentum: float = 0.996,
    amp: str = "bf16",
) -> float:
    print(f"\n=== PASS 1: Spatio-Temporal MAE Pre-training (epochs={epochs}, mask_ratio={mask_ratio}, amp={amp}) ===")
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp == "fp16"))
    last_loss = math.nan
    for epoch in range(epochs):
        total = 0.0
        steps = 0
        for batch in train_loader:
            batch = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _amp_ctx(device, amp):
                out = model(
                    batch["frames"],
                    delta_t=batch.get("delta_t"),
                    valid_mask=batch.get("valid_mask"),
                    mask_ratio=mask_ratio,
                    tube_mask_prob=tube_mask_prob,
                )
                losses = criterion.forward_single(out, batch, mode="mae")
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            model.update_ema_target(momentum=ema_momentum)
            total += float(losses["total"].item())
            steps += 1
        last_loss = total / max(1, steps)
        print(f"[MAE] epoch={epoch + 1}/{epochs} total={last_loss:.4f} "
              f"mae={losses['mae'].item():.4f} depth={losses['depth'].item():.4f} "
              f"motion={losses['motion'].item():.4f}")
    return last_loss


def run_pass_rollout(
    model: LatentAutoEncoderTransformer,
    criterion: LatentAELoss,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    window_size: int,
    drop_memory_prob: float,
    mem_noise_std: float,
) -> float:
    print(
        f"\n=== PASS 2: Multi-Step Rollout Anti-Drift (epochs={epochs}, "
        f"drop_mem={drop_memory_prob}, noise={mem_noise_std}) ==="
    )
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    last_loss = math.nan
    for epoch in range(epochs):
        total = 0.0
        steps = 0
        for batch in train_loader:
            batch = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            ro = model.forward_rollout(
                batch["frames"],
                delta_t=batch.get("delta_t"),
                valid_mask=batch.get("valid_mask"),
                window_size=window_size,
                drop_memory_prob=drop_memory_prob,
                mem_noise_std=mem_noise_std,
            )
            losses = criterion.forward_rollout(
                ro,
                clip=batch["frames"],
                depth_seq=batch.get("depth_seq"),
                flow_seq=batch.get("flow_seq"),
                kp_seq=batch.get("kp_seq"),
                gesture_seq=batch.get("gesture_seq"),
                count_seq=batch.get("count_seq"),
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(losses["total"].item())
            steps += 1
        last_loss = total / max(1, steps)
        print(f"[ROLLOUT] epoch={epoch + 1}/{epochs} total={last_loss:.4f} "
              f"motion={losses['motion'].item():.4f} depth={losses['depth'].item():.4f}")
    return last_loss


def run_pass_finetune(
    model: LatentAutoEncoderTransformer,
    criterion: LatentAELoss,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    head_lr: float,
    mem_lr_scale: float = 0.1,
    freeze_memory: bool = False,
) -> float:
    print(
        f"\n=== PASS 3: Task Fine-Tuning (epochs={epochs}, head_lr={head_lr}, "
        f"mem_lr_scale={mem_lr_scale}, freeze_memory={freeze_memory}) ==="
    )
    mem_modules: List[nn.Module] = [
        model.backbone,
        model.transformer_encoder,
        model.transformer_decoder,
        model.memory_gate,
    ]
    head_modules: List[nn.Module] = [
        model.task_head,
        model.det_head,
        model.depth_head,
        model.depth_sigma_head,
        model.proj3,
        model.proj4,
        model.proj5,
        model.enc_to_dec,
    ]

    if freeze_memory:
        for mod in mem_modules:
            for p in mod.parameters():
                p.requires_grad_(False)
        param_groups = [{"params": [p for m in head_modules for p in m.parameters() if p.requires_grad], "lr": head_lr}]
    else:
        param_groups = [
            {"params": [p for m in mem_modules for p in m.parameters() if p.requires_grad], "lr": head_lr * mem_lr_scale},
            {"params": [p for m in head_modules for p in m.parameters() if p.requires_grad], "lr": head_lr},
        ]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    last_val = math.nan
    for epoch in range(epochs):
        model.train()
        tr_total, tr_steps = 0.0, 0
        for batch in train_loader:
            batch = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = model(
                batch["frames"],
                delta_t=batch.get("delta_t"),
                valid_mask=batch.get("valid_mask"),
                mask_ratio=0.0,
            )
            losses = criterion.forward_single(out, batch, mode="finetune")
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_total += float(losses["total"].item())
            tr_steps += 1

        model.eval()
        va_total, va_steps = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = _move_batch(batch, device)
                out = model(
                    batch["frames"],
                    delta_t=batch.get("delta_t"),
                    valid_mask=batch.get("valid_mask"),
                    mask_ratio=0.0,
                )
                losses = criterion.forward_single(out, batch, mode="finetune")
                va_total += float(losses["total"].item())
                va_steps += 1
        last_val = va_total / max(1, va_steps)
        det_msg = ""
        if "det_cls" in losses:
            det_msg = (
                f" det_cls={losses['det_cls'].item():.3f}"
                f" box={losses['det_box'].item():.3f}"
                f" obj_d={losses['det_depth'].item():.3f}"
                f" occ={losses['det_occ'].item():.3f}"
            )
        print(f"[FINETUNE] epoch={epoch + 1}/{epochs} train={tr_total / max(1, tr_steps):.4f} "
              f"val={last_val:.4f}{det_msg}")
    return last_val


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3-Pass Latent Auto-Encoder Transformer Trainer")
    p.add_argument("--pass", dest="stage", choices=["mae", "rollout", "finetune", "all"], default="all")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--data-dir", type=str, default="data/staircase_npz")
    p.add_argument("--synthetic", action="store_true", help="Use synthetic staircase sequences for smoke test")
    p.add_argument("--synthetic-samples", type=int, default=8)
    p.add_argument("--variant", choices=["nano", "small", "base"], default="nano")
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--clip-len", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-path", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--freeze-memory", action="store_true")
    p.add_argument("--dec-layers", type=int, default=2)
    p.add_argument("--amp", choices=["none", "fp16", "bf16"], default="bf16",
                   help="Mixed precision mode for Vast.ai GPU (auto-disabled on CPU)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = _load_yaml_config(args.config)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = cfg.get("model", {})
    model_kwargs = {
        "variant": model_cfg.get("variant", args.variant),
        "img_size": model_cfg.get("img_size", args.img_size),
        "max_frames": model_cfg.get("max_frames", max(16, args.clip_len)),
        "num_layers": model_cfg.get("num_layers", 4),
        "dec_layers": model_cfg.get("dec_layers", args.dec_layers),
        "num_heads": model_cfg.get("num_heads", 8 if model_cfg.get("variant", args.variant) != "nano" else 4),
        "dropout": model_cfg.get("dropout", 0.1),
        "num_keypoints": model_cfg.get("num_keypoints", 6),
        "num_gestures": model_cfg.get("num_gestures", 4),
        "num_det_queries": model_cfg.get("num_det_queries", 16),
        "num_det_classes": model_cfg.get("num_det_classes", 3),
        "max_depth_m": model_cfg.get("max_depth_m", 10.0),
    }
    model = LatentAutoEncoderTransformer(**model_kwargs).to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
        print(f"[RESUME] Loaded checkpoint: {args.resume}")

    loss_cfg = cfg.get("loss", {})
    criterion = LatentAELoss(**loss_cfg)

    train_loader, val_loader = _build_dataloaders(args, clip_len=args.clip_len)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] LatentAutoEncoderTransformer({model.variant}) | params={n_params / 1e6:.2f}M | device={device}")

    p1 = cfg.get("pass1_mae", {})
    p2 = cfg.get("pass2_rollout", {})
    p3 = cfg.get("pass3_finetune", {})

    if args.stage in ("mae", "all"):
        run_pass_mae(
            model,
            criterion,
            train_loader,
            device,
            epochs=p1.get("epochs", args.epochs),
            lr=p1.get("lr", 3e-4),
            mask_ratio=p1.get("mask_ratio", 0.6),
            tube_mask_prob=p1.get("tube_mask_prob", 0.5),
            ema_momentum=p1.get("ema_momentum", 0.996),
            amp=args.amp,
        )

    if args.stage in ("rollout", "all"):
        run_pass_rollout(
            model,
            criterion,
            train_loader,
            device,
            epochs=p2.get("epochs", args.epochs),
            lr=p2.get("lr", 1e-4),
            window_size=p2.get("window_size", 4),
            drop_memory_prob=p2.get("drop_memory_prob", 0.15),
            mem_noise_std=p2.get("mem_noise_std", 0.02),
        )

    if args.stage in ("finetune", "all"):
        run_pass_finetune(
            model,
            criterion,
            train_loader,
            val_loader,
            device,
            epochs=p3.get("epochs", args.epochs),
            head_lr=p3.get("head_lr", 3e-4),
            mem_lr_scale=p3.get("mem_lr_scale", 0.1),
            freeze_memory=p3.get("freeze_memory", args.freeze_memory),
        )

    if args.save_path:
        out = Path(args.save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "model_kwargs": model_kwargs, "config": cfg}, out)
        print(f"[SAVE] Checkpoint saved to {out}")


if __name__ == "__main__":
    main()
