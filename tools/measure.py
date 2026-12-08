"""measure.py <work> <frames> [thr=128] [y0 y1 x0 x1] [--both|--mine]
Per-frame bounding box of pixels brighter than thr (optionally inside a region):
x/y range, width, height, centre, pixel count. --both prints reference and your
render side by side with the centre and height deltas.

For type, compare cap height by measuring a stem (a region around one capital
letter), not the whole-word bbox: your copy differs, so widths will too.
Inter: font-size = cap height / 0.727."""
import sys

import numpy as np

from common import die, parse_frames, read, roi_arg

args = [a for a in sys.argv[1:] if not a.startswith("--")]
flags = {a for a in sys.argv[1:] if a.startswith("--")}
if len(args) < 2:
    die(__doc__)
W, frames = args[0], parse_frames(args[1])
thr = int(args[2]) if len(args) > 2 else 128
roi = roi_arg(args, 3) or [0, 100000, 0, 100000]


def bb(src, f):
    g = read(W, src, f, gray=True)[roi[0]:roi[1], roi[2]:roi[3]]
    m = g > thr
    if m.sum() < 20:
        return None
    ys, xs = np.nonzero(m)
    return xs.min() + roi[2], xs.max() + roi[2], ys.min() + roi[0], ys.max() + roi[0], int(m.sum())


def fmt(r):
    if r is None:
        return "            ---             "
    x0, x1, y0, y1, n = r
    return f"x{x0:4d}-{x1:4d} y{y0:4d}-{y1:4d} w{x1 - x0:4d} h{y1 - y0:4d} c({(x0 + x1) // 2},{(y0 + y1) // 2})"


for f in frames:
    if "--both" in flags:
        a, b = bb("ref", f), bb("mine", f)
        d = ""
        if a and b:
            d = f"  dcx{(b[0] + b[1] - a[0] - a[1]) // 2:+d} dcy{(b[2] + b[3] - a[2] - a[3]) // 2:+d} dh{(b[3] - b[2]) - (a[3] - a[2]):+d}"
        print(f"{f:4d} REF {fmt(a)} | MINE {fmt(b)}{d}")
    else:
        print(f"{f:4d} {fmt(bb('mine' if '--mine' in flags else 'ref', f))}")
