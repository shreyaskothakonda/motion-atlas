#!/usr/bin/env bash
# atlas board <job> <frame> [frame ...]   render stills of a job's composition at
# those frames into jobs/<job>/board/, plus board.png (all of them, labelled).
# Use each shot's key frame from the beat sheet.
set -euo pipefail
A="$(cd "$(dirname "$0")/.." && pwd)"
J="${1:-}"; shift || true
[ -n "$J" ] && [ $# -gt 0 ] || { echo "usage: atlas board <job> <frame> [frame ...]"; exit 2; }
[ -d "$A/studio/src/jobs/$J" ] || { echo "no studio/src/jobs/$J"; exit 2; }
B="$A/jobs/$J/board"; mkdir -p "$B"; rm -f "$B"/f_*.jpg
cd "$A/studio"
for f in "$@"; do
  npx remotion still "$J" "$B/f_$(printf %05d "$f").jpg" --frame="$f" --image-format=jpeg --log=error
done
"$A/tools/.venv/bin/python" - "$B" <<'PY'
import glob, os, sys
from PIL import Image, ImageDraw
b = sys.argv[1]; fs = sorted(glob.glob(os.path.join(b, "f_*.jpg")))
ims = [Image.open(f) for f in fs]; w = 480; h = int(ims[0].height * w / ims[0].width)
cols = min(4, len(ims)); rows = (len(ims) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * (h + 28)), "white"); d = ImageDraw.Draw(sheet)
for i, (f, im) in enumerate(zip(fs, ims)):
    x, y = (i % cols) * w, (i // cols) * (h + 28)
    sheet.paste(im.convert("RGB").resize((w, h)), (x, y + 28))
    d.text((x + 6, y + 8), f"frame {int(os.path.basename(f)[2:7])}", fill="black")
sheet.save(os.path.join(b, "board.png")); print(os.path.join(b, "board.png"))
PY
