"""fit_ease.py "frame:value frame:value ..." [fps=24000/1001]
Fits a measured motion (positions, scales, opacities you read off with
measure.py / track.py) to a cubic-bezier and to a Remotion-style spring.
Normalises first->last, so overshoot shows as values past 1.0.

    fit_ease.py "160:0.845 161:0.911 162:0.929 163:1.006 164:1.216 165:1.414 166:1.872"
"""
import sys
from fractions import Fraction

import numpy as np
from scipy.optimize import least_squares

if len(sys.argv) < 2:
    sys.exit(__doc__)
fps = float(Fraction(sys.argv[2])) if len(sys.argv) > 2 else 24000 / 1001
pts = [tuple(map(float, p.split(":"))) for p in sys.argv[1].split()]
F = np.array([p[0] for p in pts])
V = np.array([p[1] for p in pts])
f0, f1, v0, v1 = F[0], F[-1], V[0], V[-1]
t = (F - f0) / (f1 - f0)
y = (V - v0) / (v1 - v0)


def bez(t, x1, y1, x2, y2):
    s = np.linspace(0, 1, 4001)
    bx = 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s ** 2 * x2 + s ** 3
    by = 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s ** 2 * y2 + s ** 3
    return np.interp(t, bx, by)


best = None
for init in [(.25, .1, .25, 1), (.42, 0, .58, 1), (0, 0, .2, 1), (.6, 0, 1, .4), (.2, .8, .2, 1), (.7, 0, .9, .2)]:
    r = least_squares(lambda p: bez(t, *p) - y, init, bounds=([0, -1, 0, -1], [1, 2, 1, 2]))
    if best is None or r.cost < best.cost:
        best = r


def spring(n, stiff, damp):
    dt, x, v, out = 1 / fps, 0.0, 0.0, []
    for _ in range(int(n) + 1):
        out.append(x)
        for _ in range(50):
            v += (-stiff * (x - 1) - damp * v) * dt / 50
            x += v * dt / 50
    return np.array(out)


N = int(round(f1 - f0))
idx = np.round(F - f0).astype(int)
bs = None
for st in [50, 100, 200, 400]:
    for dm in [8, 14, 20, 30, 40]:
        r = least_squares(lambda p: spring(N, *p)[idx] - y, [st, dm], bounds=([1, 0.5], [3000, 300]))
        if bs is None or r.cost < bs.cost:
            bs = r
print(f"frames {f0:g}->{f1:g} ({N}f)  value {v0:g}->{v1:g}")
print("normalised:", " ".join(f"{a:.2f}" for a in y))
print("Easing.bezier(%.2f, %.2f, %.2f, %.2f)  rms=%.3f" % (*best.x, np.sqrt(np.mean(best.fun ** 2))))
print("spring({stiffness: %.0f, damping: %.1f, mass: 1})  rms=%.3f  peak=%.3f"
      % (bs.x[0], bs.x[1], np.sqrt(np.mean(bs.fun ** 2)), spring(N, *bs.x)[idx].max()))
print("(lower rms wins; a measured max above 1.0 means overshoot, which only the spring can make)")
