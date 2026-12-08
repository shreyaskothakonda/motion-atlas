#!/usr/bin/env bash
# atlas encode <job> [crf] [poster-second]   final files with ffmpeg, from the Remotion render.
# jobs/<job>/out/<job>.mp4  ->  <job>-web.mp4 (H.264 yuv420p, AAC, +faststart, CRF default 23)
#                               <job>.jpg (poster frame, default at 40% of the length)
set -euo pipefail
A="$(cd "$(dirname "$0")/.." && pwd)"
J="${1:-}"; CRF="${2:-23}"; POS="${3:-}"
SRC="$A/jobs/$J/out/$J.mp4"
[ -f "$SRC" ] || { echo "usage: atlas encode <job> [crf] [poster-second]  (render first: atlas render <job>)"; exit 2; }
OUT="$A/jobs/$J/out"
AUDIO=(-an); ffprobe -v error -select_streams a -show_entries stream=index -of csv=p=0 "$SRC" | grep -q . && AUDIO=(-c:a aac -b:a 128k -ar 48000)
ffmpeg -y -v error -i "$SRC" -vf "scale=out_range=tv:out_color_matrix=bt709,format=yuv420p" -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:v libx264 -preset slow -crf "$CRF" -movflags +faststart "${AUDIO[@]}" "$OUT/$J-web.mp4"
if [ -z "$POS" ]; then D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$SRC"); POS=$(python3 -c "print(round($D*0.4,2))"); fi
ffmpeg -y -v error -ss "$POS" -i "$SRC" -frames:v 1 -q:v 2 "$OUT/$J.jpg"
ls -lh "$OUT/$J-web.mp4" "$OUT/$J.jpg" | awk '{print $5, $NF}'
