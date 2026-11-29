#!/usr/bin/env python3
"""
download_coco.py — Fast, resumable COCO 2017 downloader for Vast.ai GPU boxes.

Downloads and extracts:
  - train2017.zip        (18 GB, 118,287 images)
  - val2017.zip          (1 GB, 5,000 images)
  - annotations_trainval2017.zip (241 MB)

Usage:
  python3 training/rtdetr_n6/download_coco.py --out /workspace/datasets/coco2017
  python3 training/rtdetr_n6/download_coco.py --out /workspace/datasets/coco2017 --val-only
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

URLS = {
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
    "train2017": "http://images.cocodataset.org/zips/train2017.zip",
}


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("aria2c"):
        cmd = [
            "aria2c", "-x", "16", "-s", "16", "-c",
            "--summary-interval=10",
            "-d", str(dst.parent), "-o", dst.name, url,
        ]
    elif shutil.which("wget"):
        cmd = ["wget", "-c", "--progress=dot:giga", "-O", str(dst), url]
    else:
        cmd = ["curl", "-L", "-C", "-", "-o", str(dst), url]
    print(f"[DOWNLOAD] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def extract_zip(zpath: Path, out_dir: Path, remove_zip: bool = True) -> None:
    print(f"[EXTRACT] {zpath} -> {out_dir}")
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(out_dir)
    if remove_zip:
        zpath.unlink()
        print(f"[CLEAN] Removed {zpath.name} to save disk space")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download COCO 2017 dataset")
    ap.add_argument("--out", type=str, default="/workspace/datasets/coco2017", help="Output directory")
    ap.add_argument("--val-only", action="store_true", help="Download only val2017 + annotations (fast test)")
    ap.add_argument("--keep-zips", action="store_true", help="Do not delete zip archives after extraction")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = ["annotations", "val2017"] if args.val_only else ["annotations", "val2017", "train2017"]
    for key in targets:
        expected = out_dir / ("annotations" if key == "annotations" else key)
        if expected.exists() and any(expected.iterdir()):
            print(f"[SKIP] {expected} already exists.")
            continue
        zpath = out_dir / f"{key}.zip"
        download_file(URLS[key], zpath)
        extract_zip(zpath, out_dir, remove_zip=not args.keep_zips)

    print(f"[DONE] COCO 2017 ready in {out_dir}")


if __name__ == "__main__":
    main()
