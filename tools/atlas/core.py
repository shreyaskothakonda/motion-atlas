"""Shared plumbing for the auditor.

One video = one Entry:

    videos/<slug>/            small, readable, goes into the chat project
        source.json           where it came from (path or URL)
        AUDIT.md              the report
        audit/<stage>.json    one file per stage
        sheets/*.png          contact sheets and charts
        PROMPT.md, SKILL.md   written after the audit
    cache/<slug>/             big, never shipped, safe to delete
        source.<ext>          the video itself
        frames/00000.jpg      every frame, numbered from 0 (SAM 2 reads this folder)
        audio.wav             48 kHz stereo
        stems/<name>.wav      Demucs stems
        small.npy             every frame at 240x135 grey (float32), for fast diffs
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VIDEOS = os.path.join(ROOT, "videos")
CACHE = os.path.join(ROOT, "cache")
FONTS = os.path.join(ROOT, "fonts")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(2)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


class Entry:
    def __init__(self, slug: str):
        self.slug = slug
        self.dir = os.path.join(VIDEOS, slug)
        self.audit_dir = os.path.join(self.dir, "audit")
        self.sheets = os.path.join(self.dir, "sheets")
        self.cache = os.path.join(CACHE, slug)
        self.frames_dir = os.path.join(self.cache, "frames")
        self.stems_dir = os.path.join(self.cache, "stems")
        for d in (self.audit_dir, self.sheets, self.frames_dir, self.stems_dir):
            os.makedirs(d, exist_ok=True)
        self._facts = None
        self._small = None

    # ---- json -------------------------------------------------------------
    def path(self, stage):
        return os.path.join(self.audit_dir, f"{stage}.json")

    def has(self, stage):
        return os.path.exists(self.path(stage))

    def load(self, stage, default=None):
        p = self.path(stage)
        if not os.path.exists(p):
            if default is not None:
                return default
            die(f"[{self.slug}] stage '{stage}' has not run yet")
        with open(p) as fh:
            return json.load(fh)

    def save(self, stage, data):
        with open(self.path(stage), "w") as fh:
            json.dump(data, fh, indent=1, default=_jsonable)
        log(f"  wrote audit/{stage}.json")

    # ---- facts ------------------------------------------------------------
    @property
    def facts(self):
        if self._facts is None:
            self._facts = self.load("facts")
        return self._facts

    @property
    def fps(self) -> float:
        return float(self.facts["fps"])

    @property
    def n(self) -> int:
        return int(self.facts["frames"])

    @property
    def size(self):
        return int(self.facts["width"]), int(self.facts["height"])

    @property
    def source(self):
        return self.facts["cache_source"]

    @property
    def audio(self):
        return os.path.join(self.cache, "audio.wav")

    def stem(self, name):
        return os.path.join(self.stems_dir, f"{name}.wav")

    # ---- frames -----------------------------------------------------------
    def frame_path(self, f):
        return os.path.join(self.frames_dir, f"{f:05d}.jpg")

    def frame(self, f, gray=False):
        import cv2
        im = cv2.imread(self.frame_path(f), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
        if im is None:
            die(f"missing frame {self.frame_path(f)}")
        return im

    @property
    def small(self) -> np.ndarray:
        """All frames, 240x135 grey float32, shape (n, 135, 240)."""
        if self._small is None:
            p = os.path.join(self.cache, "small.npy")
            if not os.path.exists(p):
                import cv2
                arr = np.zeros((self.n, 135, 240), np.float32)
                for f in range(self.n):
                    arr[f] = cv2.resize(self.frame(f, gray=True), (240, 135), interpolation=cv2.INTER_AREA)
                np.save(p, arr)
            self._small = np.load(p)
        return self._small

    def diff(self) -> np.ndarray:
        """Mean absolute grey difference to the previous frame (0..255), d[0] = 0."""
        s = self.small
        d = np.zeros(len(s), np.float32)
        d[1:] = np.abs(s[1:] - s[:-1]).mean(axis=(1, 2))
        return d

    # ---- time -------------------------------------------------------------
    def t2f(self, t):
        return t * self.fps

    def f2t(self, f):
        return f / self.fps


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if math.isnan(v) or math.isinf(v) else round(v, 5)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Fraction):
        return float(o)
    raise TypeError(type(o))


def r(x, n=3):
    """Round for json; NaN -> None."""
    if x is None:
        return None
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, n)


def torch_device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def segments(mask: np.ndarray, min_len=1, join=0):
    """Runs of True in a boolean array as (start, end_inclusive), joining gaps <= join."""
    out = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for s in out:
        if merged and s[0] - merged[-1][1] - 1 <= join:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(a, b) for a, b in merged if b - a + 1 >= min_len]
