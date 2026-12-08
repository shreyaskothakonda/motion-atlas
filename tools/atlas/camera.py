"""Stage `camera`: the dominant motion of each shot (push-in, pull-back, pan,
roll), as cumulative scale / x / y / rotation curves with fitted eases.

Tracks corner features frame to frame (Lucas-Kanade at half resolution) and
fits a similarity transform with RANSAC. "Camera" here means whatever most of
the frame does together; on flat motion graphics with no texture the tracker
has nothing to hold and says so (confidence per frame)."""
from __future__ import annotations

import cv2
import numpy as np

from . import ease
from .core import Entry, log, r


def _gray(e, f, scale):
    g = e.frame(f, gray=True)
    return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def run(e: Entry):
    shots = e.load("shots")["shots"]
    fps = e.fps
    w, h = e.size
    sc = 960 / w
    d = e.diff()
    out = []
    for s in shots:
        a, b = s["start"], s["end"]
        if b - a < 4:
            continue
        S, X, Y, R, C, SP = [1.0], [0.0], [0.0], [0.0], [1.0], [1.0]
        prev = _gray(e, a, sc)
        for f in range(a + 1, b + 1):
            cur = _gray(e, f, sc) if d[f] >= 0.05 else prev
            M, conf = None, 0.0
            if d[f] >= 0.05:
                pts = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8)
                if pts is not None and len(pts) >= 12:
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
                    ok = st.reshape(-1) == 1
                    if ok.sum() >= 12:
                        M, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], ransacReprojThreshold=1.0)
                        if M is not None:
                            conf = float(inl.sum()) / len(pts)
                            ip = pts[ok][inl.reshape(-1) == 1].reshape(-1, 2)
                            spread = 0.0
                            if len(ip) >= 3:
                                hull = cv2.convexHull(ip.astype(np.float32))
                                spread = float(cv2.contourArea(hull)) / (prev.shape[0] * prev.shape[1])
            if M is None or conf < 0.3:
                # no trustworthy global motion: hold the camera, mark low confidence
                S.append(S[-1]); X.append(X[-1]); Y.append(Y[-1]); R.append(R[-1]); C.append(conf); SP.append(0.0)
            else:
                step = float(np.hypot(M[0, 0], M[1, 0]))
                rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                # translation measured about the frame centre, in full-res px
                cx, cy = prev.shape[1] / 2, prev.shape[0] / 2
                tx = (M[0, 0] * cx + M[0, 1] * cy + M[0, 2] - cx) / sc
                ty = (M[1, 0] * cx + M[1, 1] * cy + M[1, 2] - cy) / sc
                S.append(S[-1] * step); X.append(X[-1] + tx); Y.append(Y[-1] + ty); R.append(R[-1] + rot); C.append(conf); SP.append(spread)
            prev = cur
        frames = list(range(a, b + 1))
        moves = []
        for prop, series, mc in (("scale", S, 0.02), ("x", X, 20), ("y", Y, 20), ("rotation", R, 1.0)):
            for m0, m1 in ease.find_moves(series, min_change=mc):
                fr = frames[m0:m1 + 1]
                fit = ease.fit(fr, series[m0:m1 + 1], fps)
                if fit:
                    fit["property"] = prop
                    # share of the frame covered by the points that agree; a
                    # move held by one small object is that object, not the camera
                    fit["spread"] = r(float(np.median(SP[m0 + 1:m1 + 1] or [0])), 3)
                    fit["likely_element"] = fit["spread"] < 0.25
                    fit["describe"] = ease.describe(fit)
                    moves.append(fit)
        kind = []
        if abs(S[-1] - 1) > 0.02 or max(S) - min(S) > 0.03:
            kind.append("push-in" if S[-1] > 1 else "pull-back")
        if max(np.abs(X)) > 30:
            kind.append("pan " + ("left" if X[-1] < 0 else "right"))
        if max(np.abs(Y)) > 30:
            kind.append("tilt " + ("up" if Y[-1] < 0 else "down"))
        if max(np.abs(R)) > 1.5:
            kind.append("roll")
        conf_mean = float(np.mean(C))
        out.append({"shot": s["index"], "start": a, "end": b, "kind": kind or ["locked off"],
                    "confidence": r(conf_mean, 3),
                    "total": {"scale": r(S[-1], 4), "x_px": r(X[-1], 1), "y_px": r(Y[-1], 1), "rotation_deg": r(R[-1], 2)},
                    "curves": {"scale": [r(v, 4) for v in S], "x": [r(v, 1) for v in X], "y": [r(v, 1) for v in Y],
                               "rotation": [r(v, 2) for v in R]} if moves else None,
                    "moves": moves})
    moving = [o for o in out if o["kind"] != ["locked off"]]
    e.save("camera", {"method": "LK features + RANSAC similarity at 960 px wide; translation in full-res px",
                      "shots": out, "summary": {"shots_with_camera_motion": len(moving),
                                                "kinds": sorted({k for o in moving for k in o["kind"]})}})
    log(f"  camera moves in {len(moving)} of {len(out)} shots")
