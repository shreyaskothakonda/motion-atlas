"""cuts.py <work> [threshold=12]
Finds hard cuts: frames where the mean difference to the previous frame spikes.
If <work>/mine exists too, pairs each reference cut with your nearest one, so
shot boundaries can be checked to +/-1 frame.  Also prints a motion-activity
strip (useful for spotting holds, which are where an ease settles)."""
import sys

import cv2
import numpy as np

from common import count, die, frame_path

if len(sys.argv) < 2:
    die(__doc__)
W = sys.argv[1]
TH = float(sys.argv[2]) if len(sys.argv) > 2 else 12


def series(src):
    n = count(W, src)
    prev, out = None, []
    for f in range(n):
        im = cv2.resize(cv2.imread(frame_path(W, src, f), cv2.IMREAD_GRAYSCALE), (240, 135),
                        interpolation=cv2.INTER_AREA).astype(np.float32)
        out.append(0.0 if prev is None else float(np.abs(im - prev).mean()))
        prev = im
    return np.array(out)


def peaks(d):
    return [f for f in range(1, len(d) - 1) if d[f] > TH and d[f] >= d[f - 1] and d[f] >= d[f + 1]]


r = series("ref")
rp = peaks(r)
print(f"REF cuts (diff>{TH}): {rp}")
print("activity (frame:diff, 0 = hold):")
row = [f"{i}:{v:.0f}" for i, v in enumerate(r)]
for i in range(0, len(row), 20):
    print("  " + " ".join(row[i:i + 20]))
if count(W, "mine"):
    m = series("mine")
    mp = peaks(m)
    print(f"MINE cuts: {mp}")
    for f in rp:
        n = min(mp, key=lambda x: abs(x - f)) if mp else None
        flag = "" if n is not None and abs(n - f) <= 1 else "   <-- off by more than 1"
        print(f"ref {f:4d} -> mine {n} ({(n - f):+d}){flag}" if n is not None else f"ref {f:4d} -> none")
