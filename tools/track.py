"""track.py <work> <from> <to> [--mine]
Camera-style move between consecutive frames (ORB features + partial affine):
per-frame scale, cumulative scale, and translation. Use it for push-ins,
pull-backs and pans where no single element is easy to box."""
import sys

import cv2
import numpy as np

from common import die, read

args = [a for a in sys.argv[1:] if not a.startswith("--")]
src = "mine" if "--mine" in sys.argv else "ref"
if len(args) < 3:
    die(__doc__)
W, a, b = args[0], int(args[1]), int(args[2])
orb = cv2.ORB_create(3000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
kp0, d0 = orb.detectAndCompute(read(W, src, a, gray=True), None)
cum, tx, ty = 1.0, 0.0, 0.0
print(f"{a}: scale 1.000 (start)")
for f in range(a + 1, b + 1):
    kp1, d1 = orb.detectAndCompute(read(W, src, f, gray=True), None)
    M = None
    if d0 is not None and d1 is not None:
        m = sorted(bf.match(d0, d1), key=lambda x: x.distance)[:400]
        if len(m) >= 12:
            p0 = np.float32([kp0[x.queryIdx].pt for x in m])
            p1 = np.float32([kp1[x.trainIdx].pt for x in m])
            M, inl = cv2.estimateAffinePartial2D(p0, p1, ransacReprojThreshold=2)
    if M is None:
        print(f"{f}: ? (too few features; a cut, or a flat frame)")
    else:
        s = float(np.hypot(M[0, 0], M[1, 0]))
        cum *= s
        tx += M[0, 2]
        ty += M[1, 2]
        print(f"{f}: step x{s:.4f}  total x{cum:.3f}  move ({tx:+.0f},{ty:+.0f})px  inliers {int(inl.sum())}")
    kp0, d0 = kp1, d1
