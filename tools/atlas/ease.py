"""Easing recovery: split a measured curve into moves, then fit each move.

A "move" is a run of frames where the value changes, bounded by holds. Each
move is normalised first->last (so overshoot reads as values past 1.0) and
fitted three ways:

  * a free cubic-bezier (what Remotion's Easing.bezier, CSS and AE all use)
  * the nearest named ease (easings.net set + CSS keywords)
  * a damped spring (Remotion's spring(); the only one that can overshoot
    and settle)

Every fit carries its rms error in normalised units, so the report can say
how sure it is. Also converts the bezier to After Effects keyframe influence.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

NAMED = {
    "linear": (0, 0, 1, 1),
    "ease": (0.25, 0.1, 0.25, 1),
    "ease-in": (0.42, 0, 1, 1),
    "ease-out": (0, 0, 0.58, 1),
    "ease-in-out": (0.42, 0, 0.58, 1),
    "easeInSine": (0.12, 0, 0.39, 0),
    "easeOutSine": (0.61, 1, 0.88, 1),
    "easeInOutSine": (0.37, 0, 0.63, 1),
    "easeInQuad": (0.11, 0, 0.5, 0),
    "easeOutQuad": (0.5, 1, 0.89, 1),
    "easeInOutQuad": (0.45, 0, 0.55, 1),
    "easeInCubic": (0.32, 0, 0.67, 0),
    "easeOutCubic": (0.33, 1, 0.68, 1),
    "easeInOutCubic": (0.65, 0, 0.35, 1),
    "easeInQuart": (0.5, 0, 0.75, 0),
    "easeOutQuart": (0.25, 1, 0.5, 1),
    "easeInOutQuart": (0.76, 0, 0.24, 1),
    "easeInQuint": (0.64, 0, 0.78, 0),
    "easeOutQuint": (0.22, 1, 0.36, 1),
    "easeInOutQuint": (0.83, 0, 0.17, 1),
    "easeInExpo": (0.7, 0, 0.84, 0),
    "easeOutExpo": (0.16, 1, 0.3, 1),
    "easeInOutExpo": (0.87, 0, 0.13, 1),
    "easeInCirc": (0.55, 0, 1, 0.45),
    "easeOutCirc": (0, 0.55, 0.45, 1),
    "easeInOutCirc": (0.85, 0, 0.15, 1),
    "easeInBack": (0.36, 0, 0.66, -0.56),
    "easeOutBack": (0.34, 1.56, 0.64, 1),
    "easeInOutBack": (0.68, -0.6, 0.32, 1.6),
}

_S = np.linspace(0, 1, 2001)


def bezier(t, x1, y1, x2, y2):
    s = _S
    bx = 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s ** 2 * x2 + s ** 3
    by = 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s ** 2 * y2 + s ** 3
    return np.interp(t, bx, by)


def spring_curve(n_frames, fps, stiffness, damping, mass=1.0):
    """Remotion-style spring from 0 to 1, sampled once per frame (0..n_frames)."""
    dt, x, v, out = 1 / fps, 0.0, 0.0, []
    sub = 40
    for _ in range(int(n_frames) + 1):
        out.append(x)
        for _ in range(sub):
            a = (-stiffness * (x - 1) - damping * v) / mass
            v += a * dt / sub
            x += v * dt / sub
    return np.array(out)


def _rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def ae_influence(x1, y1, x2, y2, dv, dur_s):
    """After Effects equivalent of a cubic-bezier between two keyframes.
    Influence = how far along time the handle reaches; speed = slope at the key
    in value units per second."""
    v = dv / dur_s if dur_s else 0
    out_speed = (y1 / x1) * v if x1 > 1e-6 else None
    in_speed = ((1 - y2) / (1 - x2)) * v if (1 - x2) > 1e-6 else None
    return {
        "out_influence_pct": round(x1 * 100, 1),
        "in_influence_pct": round((1 - x2) * 100, 1),
        "out_speed": None if out_speed is None else round(out_speed, 2),
        "in_speed": None if in_speed is None else round(in_speed, 2),
    }


def fit(frames, values, fps, want_spring=True):
    """Fit one move. frames/values are the measured samples, first and last
    being the move's start and end (holds)."""
    F = np.asarray(frames, float)
    V = np.asarray(values, float)
    ok = ~np.isnan(V)
    F, V = F[ok], V[ok]
    if len(F) < 3:
        return None
    f0, f1, v0, v1 = F[0], F[-1], V[0], V[-1]
    if f1 <= f0 or abs(v1 - v0) < 1e-9:
        return None
    t = (F - f0) / (f1 - f0)
    y = (V - v0) / (v1 - v0)

    best = None
    for init in [(.25, .1, .25, 1), (.42, 0, .58, 1), (.16, 1, .3, 1), (.7, 0, .84, 0), (.2, .8, .2, 1), (.34, 1.5, .64, 1)]:
        res = least_squares(lambda p: bezier(t, *p) - y, init, bounds=([0, -1, 0, -1], [1, 2.5, 1, 2.5]))
        if best is None or res.cost < best.cost:
            best = res
    bx = [float(v) for v in best.x]
    b_rms = _rms(best.fun)

    named = sorted(((_rms(bezier(t, *p) - y), k) for k, p in NAMED.items()))[:3]

    sp = None
    if want_spring:
        n = int(round(f1 - f0))
        idx = np.clip(np.round(F - f0).astype(int), 0, n)
        bs = None
        for st in (60, 120, 250, 500):
            for dm in (8, 15, 25, 40):
                res = least_squares(lambda p: spring_curve(n, fps, *p)[idx] - y, [st, dm], bounds=([1, 0.5], [5000, 400]))
                if bs is None or res.cost < bs.cost:
                    bs = res
        sp = {"stiffness": round(float(bs.x[0]), 1), "damping": round(float(bs.x[1]), 2), "mass": 1, "rms": round(_rms(bs.fun), 4)}

    overshoot = float(y.max() - 1) if y.max() > 1.02 else 0.0
    undershoot = float(-y.min()) if y.min() < -0.02 else 0.0
    dur_s = (f1 - f0) / fps
    best_kind = "bezier"
    if sp and sp["rms"] < b_rms * 0.8:
        best_kind = "spring"
    return {
        "start": int(f0), "end": int(f1), "frames": int(f1 - f0),
        "from": round(float(v0), 4), "to": round(float(v1), 4),
        "bezier": [round(v, 3) for v in bx], "bezier_rms": round(b_rms, 4),
        "named": [{"name": k, "rms": round(e, 4)} for e, k in named],
        "spring": sp,
        "best": best_kind,
        "overshoot": round(overshoot, 3), "anticipation": round(undershoot, 3),
        "ae": ae_influence(*bx, dv=float(v1 - v0), dur_s=dur_s),
        "samples": [[int(a), round(float(b), 4)] for a, b in zip(F, y)],
    }


def find_moves(values, min_change, noise=None, min_len=3, join=2, settle=1):
    """Split a per-frame series (NaN = not visible) into moves.
    Returns (start, end) frame pairs, each including one held frame either side
    when available. min_change: smallest total change worth reporting (units of
    the series). noise: per-frame jitter to ignore (default: from the data)."""
    v = np.asarray(values, float)
    n = len(v)
    if n < 3:
        return []
    filled = v.copy()
    good = ~np.isnan(filled)
    if good.sum() < 3:
        return []
    # median-of-3 to kill single-frame jitter without bending the curve shape
    med = filled.copy()
    for i in range(1, n - 1):
        w = filled[i - 1:i + 2]
        if not np.isnan(w).any():
            med[i] = np.median(w)
    dv = np.abs(np.diff(med))
    dv[np.isnan(dv)] = 0
    if noise is None:
        quiet = dv[dv > 0]
        noise = float(np.median(quiet)) * 2.5 if len(quiet) else 0
        noise = max(noise, min_change * 0.02)
    moving = dv > noise
    from .core import segments
    out = []
    sdv = np.diff(med)
    sdv[np.isnan(sdv)] = 0
    for a, b in segments(moving, min_len=1, join=join):
        s, e = a, b + 1  # dv[i] is between i and i+1
        s = max(0, s - settle + 1) if settle > 1 else s
        # Slow ease tails sit under the noise threshold. Walk outwards while the
        # value keeps going the same way and the speed keeps falling: that is
        # the tail of the ease. Stop at the speed minimum, which also separates
        # an ease from a linear drift that follows it.
        direction = np.sign(np.nansum(sdv[a:b + 1]))
        while s > 0 and np.sign(sdv[s - 1]) == direction and 0 < abs(sdv[s - 1]) <= abs(sdv[s]):
            s -= 1
        while e < n - 1 and np.sign(sdv[e]) == direction and 0 < abs(sdv[e]) <= abs(sdv[e - 1]):
            e += 1
        if e - s < min_len - 1:
            continue
        for s2, e2 in _split_plateaus(sdv, s, e):
            seg = med[s2:e2 + 1]
            seg = seg[~np.isnan(seg)]
            if e2 - s2 < min_len - 1 or len(seg) < 2 or (np.nanmax(seg) - np.nanmin(seg)) < min_change:
                continue
            out.append((int(s2), int(e2)))
    return out


def _split_plateaus(sdv, s, e):
    """A move that rises, holds and rises again is two animations. Split where
    speed stays under 5% of the move's peak speed for 4+ frames in the middle."""
    sp = np.abs(sdv[s:e])
    if len(sp) < 10 or sp.max() == 0:
        return [(s, e)]
    slow = sp < 0.05 * sp.max()
    from .core import segments as _seg
    parts, cur = [], s
    for a, b in _seg(slow, min_len=4):
        if a == 0 or b == len(sp) - 1:
            continue  # tails are part of the ease
        parts.append((cur, s + a))
        cur = s + b + 1
    parts.append((cur, e))
    return [(a, b) for a, b in parts if b > a]


def describe(fitres):
    """One-line human summary of a fit."""
    if not fitres:
        return "-"
    b = fitres["bezier"]
    nm = fitres["named"][0]
    s = f"bezier({b[0]}, {b[1]}, {b[2]}, {b[3]}) rms {fitres['bezier_rms']:.3f}; nearest {nm['name']} (rms {nm['rms']:.3f})"
    if fitres.get("best") == "spring" and fitres.get("spring"):
        sp = fitres["spring"]
        s = f"spring(stiffness {sp['stiffness']}, damping {sp['damping']}) rms {sp['rms']:.3f}; " + s
    if fitres.get("overshoot"):
        s += f"; overshoots {fitres['overshoot'] * 100:.0f}%"
    return s


def medoid(beziers):
    """The measured curve closest to all the others (a real curve, unlike an
    average of control points)."""
    B = [list(b) for b in beziers]
    if len(B) <= 2:
        return B[0]
    t = np.linspace(0, 1, 41)
    Y = np.array([bezier(t, *b) for b in B])
    D = np.abs(Y[:, None, :] - Y[None, :, :]).mean(axis=2).sum(axis=1)
    return B[int(np.argmin(D))]
