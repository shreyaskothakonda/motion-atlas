"""Stage `look`: colour and image character, per shot and overall.

Per shot, from five frames spread across it: palette (k-means in Lab, with
share), black and white points, contrast, saturation, warmth, grain, vignette,
sharpness, and whether the background is flat or textured."""
from __future__ import annotations

import cv2
import numpy as np

from .core import Entry, log, r


def _hex(bgr):
    b, g, rr = [int(round(float(v))) for v in bgr]
    return f"#{rr:02X}{g:02X}{b:02X}"


def palette(imgs, k=6):
    px = np.vstack([cv2.cvtColor(cv2.resize(im, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).reshape(-1, 3) for im in imgs]).astype(np.float32)
    k = min(k, len(np.unique(px, axis=0)))
    _, lab, c = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lab.ravel(), minlength=k)
    out = []
    for i in np.argsort(-cnt):
        bgr = cv2.cvtColor(np.uint8([[c[i]]]), cv2.COLOR_LAB2BGR)[0, 0]
        out.append({"hex": _hex(bgr), "pct": r(100 * cnt[i] / cnt.sum(), 1), "lab": [r(v, 1) for v in c[i]]})
    return out


def measures(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    p = np.percentile(g, [1, 5, 50, 95, 99])
    h, w = g.shape
    cy, cx = h // 2, w // 2
    centre = g[cy - h // 6:cy + h // 6, cx - w // 6:cx + w // 6].mean()
    corners = np.mean([g[:h // 8, :w // 8].mean(), g[:h // 8, -w // 8:].mean(), g[-h // 8:, :w // 8].mean(), g[-h // 8:, -w // 8:].mean()])
    # grain: high-pass energy in flat areas
    blur = cv2.GaussianBlur(g, (0, 0), 2)
    hp = g - blur
    grad = cv2.Sobel(blur, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(blur, cv2.CV_32F, 0, 1) ** 2
    flat = grad < np.percentile(grad, 30)
    grain = float(hp[flat].std()) if flat.any() else None
    return {
        "black_point": r(p[0], 1), "white_point": r(p[4], 1), "median_luma": r(p[2], 1), "contrast_p95_p5": r(p[3] - p[1], 1),
        "saturation": r(float(hsv[..., 1].mean()) / 255, 3),
        "warmth_b": r(float(lab[..., 2].mean()) - 128, 2), "tint_a": r(float(lab[..., 1].mean()) - 128, 2),
        "grain": r(grain, 2), "vignette": r((centre - corners) / max(centre, 1), 3) if centre > 20 else None,
        "sharpness": r(float(cv2.Laplacian(g, cv2.CV_32F).var()), 1),
        "flat_background_pct": r(100 * float(flat.mean()), 1),
    }


def run(e: Entry):
    shots = e.load("shots")["shots"]
    res, allimgs, weights = [], [], []
    for s in shots:
        idx = sorted({s["key"], *np.linspace(s["start"], s["end"], 5).round().astype(int).tolist()})
        imgs = [e.frame(f) for f in idx]
        ms = [measures(im) for im in imgs]
        agg = {k: (r(float(np.median([m[k] for m in ms if m[k] is not None])), 3) if any(m[k] is not None for m in ms) else None) for k in ms[0]}
        res.append({"shot": s["index"], "start": s["start"], "end": s["end"], "frames_sampled": idx,
                    "palette": palette(imgs), **agg})
        allimgs.append(e.frame(s["key"]))
        weights.append(s["frames"])
    # overall palette weighted by shot length: repeat key frames by weight
    rep = []
    for im, wgt in zip(allimgs, weights):
        rep += [im] * max(1, int(round(10 * wgt / max(weights))))
    overall = palette(rep, k=8)
    keys = ["median_luma", "contrast_p95_p5", "saturation", "warmth_b", "grain", "sharpness"]
    summary = {k: r(float(np.average([x[k] for x in res if x[k] is not None], weights=[w for x, w in zip(res, weights) if x[k] is not None])), 3)
               for k in keys if any(x[k] is not None for x in res)}
    dark = sum(w for x, w in zip(res, weights) if x["median_luma"] is not None and x["median_luma"] < 60) / sum(weights)
    summary["dark_share_pct"] = r(100 * dark, 1)
    e.save("look", {"overall_palette": overall, "summary": summary, "shots": res,
                    "units": "luma 0-255; saturation 0-1; warmth = Lab b* (+ warm / - cool); grain = high-pass std in flat areas; "
                             "vignette = (centre - corners) / centre"})
    log("  palette " + " ".join(f"{p['hex']}({p['pct']}%)" for p in overall[:6]))
