#!/usr/bin/env bash
# atlas render <job> [extra remotion render flags]   render the job's composition
# to jobs/<job>/out/<job>.mp4 (h264, with audio).
set -euo pipefail
A="$(cd "$(dirname "$0")/.." && pwd)"
J="${1:-}"; shift || true
[ -d "$A/studio/src/jobs/$J" ] || { echo "usage: atlas render <job>"; exit 2; }
mkdir -p "$A/jobs/$J/out"
cd "$A/studio"
npx remotion render "$J" "$A/jobs/$J/out/$J.mp4" --codec=h264 "$@"
echo "$A/jobs/$J/out/$J.mp4"
