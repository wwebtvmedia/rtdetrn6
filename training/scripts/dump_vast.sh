#!/bin/bash
# dump_vast.sh — full safety dump on the vast.ai box before stopping the
# instance: checkpoint + samples + diag + logs, one tar.gz.
set -e
cd ~/sbridge/enhanced_label_sb
OUT=~/dump_$(date +%Y%m%d_%H%M).tar.gz
tar -czf "$OUT" \
    checkpoints/latest.pt \
    samples/*.png \
    diag/ \
    logs/*.log 2>/dev/null || true
echo "DUMP OK: $OUT"
ls -la "$OUT"
