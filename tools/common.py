"""Shared helpers. Every tool works on a work folder laid out like this:

    <work>/probe.json      written by probe.sh (fps, size, duration)
    <work>/ref/f_0000.png  reference frames, numbered from 0
    <work>/mine/f_0000.png your render's frames (frames.sh out/video.mp4 <work>/mine)
    <work>/ref_audio.wav   reference audio (analysis only, never ship it)
"""
import json
import os
import sys
from fractions import Fraction

import cv2
import numpy as np


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(2)


def frame_path(work, src, f):
    return os.path.join(work, src, f"f_{f:04d}.png")


def read(work, src, f, gray=False):
    p = frame_path(work, src, f)
    im = cv2.imread(p)
    if im is None:
        die(f"missing frame {p}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if gray else im


def count(work, src="ref"):
    d = os.path.join(work, src)
    if not os.path.isdir(d):
        return 0
    return len([n for n in os.listdir(d) if n.startswith("f_") and n.endswith(".png")])


def fps(work, default="24000/1001"):
    """Exact video fps from probe.json (as float), e.g. 23.976..."""
    p = os.path.join(work, "probe.json")
    rate = default
    if os.path.exists(p):
        for s in json.load(open(p))["streams"]:
            if s.get("codec_type") == "video":
                rate = s["r_frame_rate"]
                break
    return float(Fraction(rate))


def parse_frames(spec):
    """'10:20' -> 10..19, '10:40:5' -> every 5th, '3,9,27' -> list."""
    if "," in spec:
        return [int(x) for x in spec.split(",")]
    parts = [int(x) for x in spec.split(":")]
    return list(range(*parts)) if len(parts) > 1 else parts


def roi_arg(args, start):
    """Optional 'y0 y1 x0 x1' region after positional args."""
    if len(args) >= start + 4:
        return [int(v) for v in args[start:start + 4]]
    return None


def label(im, text, w=110):
    cv2.rectangle(im, (0, 0), (w, 26), (255, 255, 255), -1)
    cv2.putText(im, text, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    cv2.rectangle(im, (0, 0), (im.shape[1] - 1, im.shape[0] - 1), (90, 90, 90), 1)
    return im


def grid(tiles, cols):
    blank = np.zeros_like(tiles[0])
    while len(tiles) % cols:
        tiles.append(blank)
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
