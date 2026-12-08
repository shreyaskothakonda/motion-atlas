"""colors.py <work> <frames> [--all] [y0 y1 x0 x1]
Dominant colours (k-means, 3 clusters) of the saturated bright pixels in each
frame, as hex with their share. --all includes greys/whites (for text and
backgrounds). Sample a few frames per shot and take the stable values."""
import sys

import cv2
import numpy as np

from common import die, parse_frames, read, roi_arg

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if len(args) < 2:
    die(__doc__)
W, frames = args[0], parse_frames(args[1])
roi = roi_arg(args, 2) or [0, 100000, 0, 100000]
allpx = "--all" in sys.argv
for f in frames:
    im = read(W, "ref", f)[roi[0]:roi[1], roi[2]:roi[3]]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = hsv[..., 2] > 60 if allpx else (hsv[..., 2] > 90) & (hsv[..., 1] > 90)
    print(f"{f:4d} bg corner #{im[5, 5][2]:02X}{im[5, 5][1]:02X}{im[5, 5][0]:02X}", end="  ")
    if m.sum() < 50:
        print("(no matching pixels)")
        continue
    Z = np.float32(im[m])
    _, lab, c = cv2.kmeans(Z, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1), 3, cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lab.ravel(), minlength=3)
    print(" ".join("#%02X%02X%02X (%d%%)" % (int(c[i][2]), int(c[i][1]), int(c[i][0]), 100 * cnt[i] // cnt.sum())
                   for i in np.argsort(-cnt)))
