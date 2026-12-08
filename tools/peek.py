"""peek.py <slug> <frames> [cols=6] [out]
Contact sheet of any frames of an audited video, numbered, for checking a
boundary or a move by eye. Frames: 100:140 (range), 100:200:5 (step), 12,40,96 (list).
Writes videos/<slug>/sheets/peek.png (or [out]) and prints the path."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas.core import Entry, die  # noqa: E402


def parse(spec):
    if "," in spec:
        return [int(x) for x in spec.split(",")]
    p = [int(x) for x in spec.split(":")]
    return list(range(*p)) if len(p) > 1 else p


if len(sys.argv) < 3:
    die(__doc__)
e = Entry(sys.argv[1])
fr = [f for f in parse(sys.argv[2]) if 0 <= f < e.n]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 6
out = sys.argv[4] if len(sys.argv) > 4 else os.path.join(e.sheets, "peek.png")
w = 1920 // cols if cols > 3 else 480
h = int(w * e.size[1] / e.size[0])
tiles = []
for f in fr:
    im = cv2.resize(e.frame(f), (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (70, 24), (255, 255, 255), -1)
    cv2.putText(im, str(f), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)
    tiles.append(im)
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
print(out)
