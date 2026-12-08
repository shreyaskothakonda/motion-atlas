"""sheet.py <work> <out.png> <frames> [cols=4] [--pair|--mine]
Contact sheet of numbered frames. frames: '100:140', '100:200:4' or '12,40,96'.
--pair puts the reference (R) above your render (M) for every frame.
--mine shows only your render."""
import sys

import cv2
import numpy as np

from common import die, grid, label, parse_frames, read

args = [a for a in sys.argv[1:] if not a.startswith("--")]
flags = {a for a in sys.argv[1:] if a.startswith("--")}
if len(args) < 3:
    die(__doc__)
W, out, frames = args[0], args[1], parse_frames(args[2])
cols = int(args[3]) if len(args) > 3 else 4
small = (480, 270)


def tile(src, f, tag):
    return label(cv2.resize(read(W, src, f), small, interpolation=cv2.INTER_AREA), f"{tag}{f}")


tiles = []
for f in frames:
    if "--pair" in flags:
        tiles.append(np.vstack([tile("ref", f, "R"), tile("mine", f, "M")]))
    else:
        tiles.append(tile("mine" if "--mine" in flags else "ref", f, ""))
cv2.imwrite(out, grid(tiles, cols))
print(out)
