"""Stage `shots`: where the picture changes, and how.

Votes from three detectors:
  * frame difference spikes (exact to the frame for hard cuts)
  * TransNetV2 (a shot-boundary network that also sees soft transitions)
  * PySceneDetect's adaptive and fade detectors

Every boundary is then classified by looking at the frames inside it:
  hard cut | dissolve | fade through black/white (flash) | wipe (with direction)
  | iris (circular reveal) | push/slide (with direction) | zoom in/out | whip
Plus pacing: shot lengths, cuts per minute, holds (frames where nothing moves).
"""
from __future__ import annotations

import subprocess

import cv2
import numpy as np

from .core import Entry, log, r, segments


def transnet(e: Entry):
    """Per-frame boundary probability and in-transition probability."""
    try:
        import torch
        from transnetv2_pytorch import TransNetV2
    except Exception as ex:  # pragma: no cover
        log(f"  TransNetV2 unavailable: {ex}")
        return None, None
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", e.source, "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", "48x27", "pipe:"], capture_output=True, check=True).stdout
    vid = np.frombuffer(raw, np.uint8).reshape(-1, 27, 48, 3)
    model = TransNetV2(device="cpu")
    model.eval()
    with torch.no_grad():
        single, many = model.predict_frames(torch.from_numpy(vid.copy()), quiet=True)
    s = single.cpu().numpy().reshape(-1)[: e.n]
    m = many.cpu().numpy().reshape(-1)[: e.n]
    return s, m


def scenedetect_votes(e: Entry):
    out = {"adaptive": [], "fades": []}
    try:
        from scenedetect import AdaptiveDetector, ThresholdDetector, detect
        for name, det in (("adaptive", AdaptiveDetector()), ("fades", ThresholdDetector(threshold=12))):
            scenes = detect(e.source, det)
            out[name] = [int(s[0].get_frames()) for s in scenes[1:]]
    except Exception as ex:  # pragma: no cover
        log(f"  PySceneDetect failed: {ex}")
    return out


def hist_jump(e: Entry, f: int) -> float:
    """Bhattacharyya distance between colour histograms of frames f-1 and f."""
    hs = []
    for g in (f - 1, f):
        hsv = cv2.cvtColor(cv2.resize(e.frame(g), (320, 180)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
        hs.append(cv2.normalize(h, h).flatten())
    return float(cv2.compareHist(hs[0], hs[1], cv2.HISTCMP_BHATTACHARYYA))


def unexplained(e: Entry) -> np.ndarray:
    """Per frame: % of pixels that optical flow from the previous frame can't
    explain (|warped - actual| > 24 grey levels at 240x135)."""
    S = e.small.astype(np.uint8)
    n = len(S)
    d = e.diff()
    out = np.zeros(n, np.float32)
    h, wd = S.shape[1:]
    gx, gy = np.meshgrid(np.arange(wd, dtype=np.float32), np.arange(h, dtype=np.float32))
    for f in range(1, n):
        if d[f] < 0.25:
            continue
        fl = cv2.calcOpticalFlowFarneback(S[f], S[f - 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        warp = cv2.remap(S[f - 1].astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        out[f] = float((np.abs(warp - S[f].astype(np.float32)) > 24).mean() * 100)
    return out


def cadence(dseg: np.ndarray):
    """Animation cadence while things move: on ones, twos or threes.
    Looks at runs of moving frames separated by exact repeats."""
    moving = dseg > 0.6
    rep = dseg < 0.25
    if moving.sum() < 6:
        return None
    # On twos, a repeat sits between two moving frames (move, repeat, move).
    # Slow drift gives runs of near-repeats instead, so count only sandwiched ones.
    n = len(dseg)
    sand2 = sum(1 for i in range(1, n - 1) if rep[i] and moving[i - 1] and moving[i + 1])
    sand3 = sum(1 for i in range(1, n - 2) if rep[i] and rep[i + 1] and moving[i - 1] and moving[i + 2])
    mv = int(moving.sum())
    s2, s3 = sand2 / mv, sand3 / mv
    label = "twos" if s2 > 0.5 else "threes" if s3 > 0.4 else "ones" if s2 + s3 < 0.15 else "mixed"
    return {"label": label, "twos_share": r(s2, 3), "threes_share": r(s3, 3)}


def _flow(a, b):
    return cv2.calcOpticalFlowFarneback(a.astype(np.uint8), b.astype(np.uint8), None, 0.5, 3, 15, 3, 5, 1.2, 0)


def classify(e: Entry, a: int, b: int):
    """Boundary spans frames a..b (inclusive): a-1 is the last clean frame of the
    outgoing shot, b+1 the first clean frame of the incoming one."""
    S = e.small
    n = len(S)
    A = S[max(0, a - 1)]
    B = S[min(n - 1, b + 1)]
    if b - a + 1 <= 1:
        # hard cut: look at motion either side (cut on action) and brightness flash
        f = a
        fl = _flow(S[max(0, f - 2)], S[max(0, f - 1)])
        mag = float(np.hypot(fl[..., 0], fl[..., 1]).mean()) * 8  # small is 1/8 of 1920
        return {"type": "cut", "detail": "cut on motion" if mag > 6 else "", "motion_px_per_frame_before": r(mag, 1)}
    mids = list(range(a, b + 1))
    dBA = B - A
    den = float((dBA ** 2).sum()) or 1.0
    alphas, resid, lum, frac, cents = [], [], [], [], []
    for f in mids:
        I = S[f]
        al = float(((I - A) * dBA).sum() / den)
        mix = (1 - al) * A + al * B
        alphas.append(al)
        resid.append(float(np.abs(I - mix).mean() / (np.abs(dBA).mean() + 1e-6)))
        lum.append(float(I.mean()))
        closer_b = np.abs(I - B) < np.abs(I - A)
        changed = np.abs(dBA) > 12
        m = closer_b & changed
        frac.append(float(m.sum() / max(1, changed.sum())))
        ys, xs = np.nonzero(m)
        cents.append((float(xs.mean()), float(ys.mean())) if len(xs) > 30 else None)
    lum_edges = (A.mean() + B.mean()) / 2
    out = {"alpha": [r(x, 2) for x in alphas], "residual": r(float(np.median(resid)), 3)}
    # fade to / from black at the edges of the video
    if S[min(n - 1, b + 1):].mean(axis=(1, 2)).max() < 12 and A.mean() > B.mean() + 4:
        return {**out, "type": "fade", "detail": "to black (end)"}
    if S[:max(1, a)].mean(axis=(1, 2)).max() < 12 and B.mean() > A.mean() + 4:
        return {**out, "type": "fade", "detail": "from black (start)"}
    # fade through black / white
    if min(lum) < min(A.mean(), B.mean()) - 25 and min(lum) < 30:
        return {**out, "type": "fade", "detail": "through black"}
    if max(lum) > max(A.mean(), B.mean()) + 25 and max(lum) > 225:
        return {**out, "type": "flash", "detail": "through white"}
    # flow over the span: push / zoom / whip
    flows = [_flow(S[f - 1], S[f]) for f in mids if f > 0]
    if flows:
        F = np.mean(flows, axis=0)
        mx, my = float(F[..., 0].mean()) * 8, float(F[..., 1].mean()) * 8
        h, w = F.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        rx, ry = xx - w / 2, yy - h / 2
        div = float(((F[..., 0] * rx + F[..., 1] * ry) / (np.hypot(rx, ry) + 1e-6)).mean()) * 8
        speed = float(np.hypot(F[..., 0], F[..., 1]).mean()) * 8
        if abs(div) > 4 and abs(div) > 0.6 * speed:
            return {**out, "type": "zoom", "detail": "zoom in" if div > 0 else "zoom out", "speed_px_per_frame": r(speed, 1)}
        if speed > 40:
            d = "left" if mx < -abs(my) else "right" if mx > abs(my) else "up" if my < 0 else "down"
            return {**out, "type": "whip", "detail": f"whip {d}", "speed_px_per_frame": r(speed, 1)}
        if speed > 6 and np.hypot(mx, my) > 0.7 * speed:
            d = "left" if mx < -abs(my) else "right" if mx > abs(my) else "up" if my < 0 else "down"
            return {**out, "type": "push", "detail": f"push {d}", "speed_px_per_frame": r(speed, 1)}
    # dissolve: frames are a straight mix of A and B
    if np.median(resid) < 0.35 and alphas[-1] > alphas[0] + 0.3:
        return {**out, "type": "dissolve", "detail": ""}
    # wipe / iris: a coherent region of B pixels that grows
    pts = [c for c in cents if c]
    if len(pts) >= 2 and frac[-1] > frac[0] + 0.3:
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        dx, dy = x1 - x0, y1 - y0
        if np.hypot(dx, dy) < 12:
            return {**out, "type": "iris", "detail": f"opens from ({x0 * 8:.0f}, {y0 * 8:.0f})"}
        d = "left-to-right" if dx > abs(dy) else "right-to-left" if -dx > abs(dy) else "top-to-bottom" if dy > 0 else "bottom-to-top"
        return {**out, "type": "wipe", "detail": d}
    return {**out, "type": "animated", "detail": "in-frame animation carries the change"}


def run(e: Entry):
    d = e.diff()
    n = e.n
    fps = e.fps
    log("  TransNetV2")
    single, many = transnet(e)
    log("  PySceneDetect")
    votes = scenedetect_votes(e)

    log("  motion-compensated residual")
    w = unexplained(e)
    dup = d < 0.25  # repeated frames (animation on twos/threes, holds)

    def nb(arr, f, step):
        g = f + step
        while 0 <= g < n and dup[g]:
            g += step
        return float(arr[g]) if 0 <= g < n else 0.0

    # Hard discontinuities. Two tests, either is enough:
    #  * residual: share of pixels that motion from the previous frame can't
    #    explain, peaking over its (non-duplicate) neighbours. Catches text and
    #    fill swaps on flat backgrounds, where the plain difference is tiny.
    #  * difference: a spike in mean difference. A one-sided spike (new shot
    #    opens on fast motion) needs TransNetV2 or a histogram jump to agree, so
    #    a big ease-out fly-in doesn't read as a cut.
    events = []
    for f in range(1, n - 1):
        if dup[f]:
            continue
        why = []
        ratio = w[f] / max(nb(w, f, -1), nb(w, f, 1), 0.4)
        if w[f] >= 2.0 and ratio >= 2.0:
            why.append("residual" if ratio >= 2.5 else "residual(weak)")
        dmax, dmin = max(nb(d, f, -1), nb(d, f, 1), 0.5), max(min(nb(d, f, -1), nb(d, f, 1)), 0.5)
        tn = float(single[max(0, f - 1):f + 1].max()) if single is not None else 0.0
        if d[f] > 12 and d[f] > 3 * dmax:
            why.append("difference")
        elif d[f] > 12 and d[f] >= dmax and d[f] > 3 * dmin and (tn >= 0.25 or hist_jump(e, f) > 0.3):
            why.append("difference+confirmed")
        elif d[f] > 6 and d[f] > 2 * dmax and tn > 0.5:
            why.append("transnet")
        elif d[f] > 1.5 and d[f] > 4 * dmin and hist_jump(e, f) > 0.5:
            # colour cut: the hue changes but brightness barely does (two
            # brand-colour cards of similar luma), invisible to the grey tests
            why.append("colour")
        if why:
            hj = hist_jump(e, f)
            area = float(w[f])
            by_diff = any(x.startswith("difference") or x in ("transnet", "colour") for x in why)
            kind = "cut" if (area >= 20 or hj > 0.3 or tn > 0.5 or by_diff) else "swap"
            conf = "low" if why == ["residual(weak)"] else "high"
            events.append({"frame": f, "kind": kind, "confidence": conf, "changed_pct": r(area, 1), "hist_jump": r(hj, 3),
                           "transnet": r(tn, 3), "evidence": why})
    # Busy spans: several frames in a row where most of the picture can't be
    # explained by motion (break-apart reveals, whips, glitch hits). These are
    # animated transitions even when no single frame is a cut.
    busy = [(a_, b_) for a_, b_ in segments((w > 15) & ~dup, min_len=3, join=1)
            if not any(a_ <= ev["frame"] <= b_ and ev["kind"] == "cut" for ev in events)]
    hard = [ev["frame"] for ev in events if ev["kind"] == "cut"]
    # soft spans from TransNetV2's in-transition output
    soft = []
    if many is not None:
        for a_, b_ in segments(many > 0.5, min_len=3, join=1):
            if any(a_ - 1 <= h <= b_ + 1 for h in hard):
                continue
            # motion straight after a cut is the new shot settling, not a transition
            if any(0 <= a_ - h <= fps * 0.25 for h in hard):
                continue
            soft.append((a_, b_))
    for a_, b_ in busy:
        if not any(x - 2 <= a_ <= y + 2 or x - 2 <= b_ <= y + 2 for x, y in soft):
            soft.append((a_, b_))
    bounds = sorted([(h, h) for h in hard] + soft)
    trans = []
    for a_, b_ in bounds:
        c = classify(e, a_, b_)
        trans.append({"start": a_, "end": b_, "frames": b_ - a_ + 1, "at_s": r(a_ / fps, 3),
                      "transnet": r(float(single[max(0, a_ - 1):b_ + 2].max()), 3) if single is not None else None,
                      "pyscenedetect": any(abs(v - a_) <= 2 for v in votes["adaptive"]), **c})
    swaps = [ev for ev in events if ev["kind"] == "swap"]

    # shots between boundaries
    shots, start = [], 0
    for t in trans:
        mid = t["start"] if t["frames"] == 1 else (t["start"] + t["end"] + 1) // 2
        if mid - start >= 1:
            shots.append([start, mid - 1])
        start = mid
    shots.append([start, n - 1])
    out_shots = []
    for i, (a, b) in enumerate(shots):
        seg = d[a + 1:b + 1] if b > a else np.array([0.0])
        lo = a + int((b - a) * 0.4)
        key = lo + int(np.argmin(d[lo:b + 1])) if b > lo else a
        holds = [(int(x + a + 1), int(y + a + 1)) for x, y in segments(seg < 0.35, min_len=max(6, int(fps * 0.2)))]
        out_shots.append({
            "index": i, "start": a, "end": b, "frames": b - a + 1, "seconds": r((b - a + 1) / fps, 3), "key": key,
            "moving_pct": r(100 * float((seg >= 0.35).mean()), 1), "activity_mean": r(float(seg.mean()), 2),
            "holds": [{"start": x, "end": y, "frames": y - x + 1} for x, y in holds],
            "cadence": cadence(d[a:b + 1]),
            "swaps": [ev["frame"] for ev in swaps if a <= ev["frame"] <= b],
            "transition_in": next((t["type"] for t in trans if (t["start"] if t["frames"] == 1 else (t["start"] + t["end"] + 1) // 2) == a), None),
        })
    lens = np.array([s["frames"] for s in out_shots], float)
    types = {}
    for t in trans:
        types[t["type"]] = types.get(t["type"], 0) + 1
    summary = {
        "shots": len(out_shots), "transitions": len(trans), "types": types,
        "avg_shot_frames": r(lens.mean(), 1), "avg_shot_s": r(lens.mean() / fps, 3),
        "median_shot_s": r(float(np.median(lens)) / fps, 3), "shortest_s": r(lens.min() / fps, 3), "longest_s": r(lens.max() / fps, 3),
        "cuts_per_minute": r(len(trans) / (n / fps) * 60, 1),
        "moving_pct": r(100 * float((d[1:] >= 0.35).mean()), 1),
    }
    e.save("shots", {"events": events, "unexplained_pct": [r(x, 2) for x in w], "detectors": {"diff": "mean abs grey diff at 240x135, cut if >12 and 3x neighbours",
                                   "transnetv2": single is not None, "pyscenedetect": votes},
                     "activity": [r(x, 2) for x in d],
                     "transitions": trans, "shots": out_shots, "summary": summary})
    log(f"  {len(out_shots)} shots, {len(trans)} transitions: {types}")
