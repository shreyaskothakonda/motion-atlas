"""words.py <work> <frames> [thr=128] [gap=40] [--mine]
Splits bright text into words per frame (column gaps wider than `gap` px).
Use it to time word-by-word reveals and to find where each word sits."""
import sys

import numpy as np

from common import die, parse_frames, read

args = [a for a in sys.argv[1:] if not a.startswith("--")]
src = "mine" if "--mine" in sys.argv else "ref"
if len(args) < 2:
    die(__doc__)
W, frames = args[0], parse_frames(args[1])
thr = int(args[2]) if len(args) > 2 else 128
gap = int(args[3]) if len(args) > 3 else 40
for f in frames:
    m = read(W, src, f, gray=True) > thr
    if m.sum() < 30:
        print(f, "-")
        continue
    ys = np.nonzero(m.any(1))[0]
    xs = np.nonzero(m.any(0))[0]
    segs, s, p = [], xs[0], xs[0]
    for x in xs[1:]:
        if x - p > gap:
            segs.append((s, p))
            s = x
        p = x
    segs.append((s, p))
    print(f, f"y[{ys[0]},{ys[-1]}]", " ".join(f"[{a}-{b}]" for a, b in segs))
