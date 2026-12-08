"""match_stills.py <work> <stills_dir>
For a folder of loose stills (a frames zip, screenshots), finds which video
frame each one is. Reveals a frame offset or a different sampling rate between
the stills and the video before you rely on either."""
import os
import sys

import cv2
import numpy as np

from common import count, die, frame_path

if len(sys.argv) < 3:
    die(__doc__)
W, D = sys.argv[1], sys.argv[2]


def small(p):
    return cv2.resize(cv2.imread(p), (192, 108), interpolation=cv2.INTER_AREA).astype(np.float32)


A = np.stack([small(frame_path(W, "ref", f)) for f in range(count(W))])
names = sorted(n for n in os.listdir(D) if n.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
idx = []
for n in names:
    d = ((A - small(os.path.join(D, n))) ** 2).mean(axis=(1, 2, 3))
    i = int(d.argmin())
    idx.append(i)
    print(f"{n} -> frame {i}  (error {d[i]:.1f})")
if len(idx) > 1:
    print("spacing between matched frames:", sorted(set(np.diff(idx).tolist())))
