#!/usr/bin/env python3
"""track_convergence.py — objective convergence metrics for generated grids.

Reads the per-label generation grids (gen_*_epoch*.png) pulled from the
training box and scores each against the two failure signatures we have seen:

  beige_score    mean(R)-mean(B) over the image. The attractor regime renders
                 flat beige-grey textures (R≈G>B); healthy CIFAR-like output
                 is chromatically diverse.
  periodicity    normalized energy of the 2-D FFT of luminance away from DC,
                 folded into a few low-frequency radial bands. The checkerboard
                 pre-pattern (regular spot-grid) produces sharp off-DC peaks;
                 natural textures spread energy more evenly.
  structure      std of luminance + mean |gradient|. Flat blobs -> low;
                 recognizable objects -> high.

Usage:
    python3 scripts/track_convergence.py /tmp/sb_samples/epoch301/*.png
    python3 scripts/track_convergence.py --history   # summarize saved history

Each run appends a JSON line to enhanced_label_sb/convergence_history.jsonl
(epoch, per-image and mean metrics) so successive sweeps can be compared.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HISTORY = Path(__file__).resolve().parent.parent / "enhanced_label_sb" / "convergence_history.jsonl"


def load_gray_rgb(path):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, dtype=np.float32) / 255.0
    gray = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return a, gray


def beige_score(rgb):
    return float(rgb[..., 0].mean() - rgb[..., 2].mean())


def periodicity(gray):
    g = gray - gray.mean()
    # window to kill edge wrap artifacts
    h, w = g.shape
    wy = np.hanning(h).astype(np.float32)[:, None]
    wx = np.hanning(w).astype(np.float32)[None, :]
    g = g * wy * wx
    F = np.abs(np.fft.fft2(g)) ** 2
    F = np.fft.fftshift(F)
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    total = F.sum() + 1e-9
    # low-frequency bands (the spot-grid of the attractor is coarse)
    bands = [(1, 3), (3, 6), (6, 12)]
    energy = sum(F[(r >= a) & (r < b)].sum() for a, b in bands)
    peak = max(F[(r >= 1) & (r < 12)].max(), 1e-9)
    # combine band energy concentration and max peak sharpness
    return float(0.5 * energy / total + 0.5 * peak / (total + 1e-9))


def structure(gray):
    gy, gx = np.gradient(gray)
    return float(gray.std() + 0.5 * (np.abs(gx).mean() + np.abs(gy).mean()) * 10)


def score(path):
    rgb, gray = load_gray_rgb(path)
    return {
        "file": Path(path).name,
        "beige": round(beige_score(rgb), 4),
        "period": round(periodicity(gray), 5),
        "struct": round(structure(gray), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pngs", nargs="*", help="grid PNGs (one epoch sweep)")
    ap.add_argument("--epoch", type=int, default=None, help="epoch tag if not in filenames")
    ap.add_argument("--history", action="store_true", help="print saved history and exit")
    args = ap.parse_args()

    if args.history:
        if not HISTORY.exists():
            print("no history yet")
            return
        for line in HISTORY.read_text().splitlines():
            r = json.loads(line)
            m = r["mean"]
            print(f"ep{r['epoch']:<4} beige={m['beige']:+.3f} period={m['period']:.4f} struct={m['struct']:.3f}  n={r['n']}")
        return

    if not args.pngs:
        ap.error("give PNGs or --history")

    rows = [score(p) for p in sorted(args.pngs)]
    mean = {k: round(sum(r[k] for r in rows) / len(rows), 5) for k in ("beige", "period", "struct")}
    eps = [re.search(r"epoch(\d+)", r["file"]) for r in rows]
    epoch = args.epoch if args.epoch is not None else (int(eps[0].group(1)) if eps and eps[0] else -1)

    record = {"epoch": epoch, "n": len(rows), "mean": mean, "images": rows}
    print(json.dumps(record, indent=2))

    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY, "a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    sys.exit(main())
