#!/usr/bin/env bash
# frames.sh <render.mp4> [outdir=analysis/mine]
# Extracts your render's frames with the same naming as the reference (f_0000.png).
set -euo pipefail
VID="${1:?usage: frames.sh <video> [outdir]}"; OUT="${2:-analysis/mine}"
rm -rf "$OUT"; mkdir -p "$OUT"
ffmpeg -v error -y -i "$VID" -fps_mode passthrough -start_number 0 "$OUT/f_%04d.png"
echo "$(ls "$OUT" | grep -c '^f_') frames -> $OUT"
