"""text: every piece of on-screen text, when and how it arrives and leaves,
its size, colour and the closest font.

Pipeline
  1. OCR (Apple Vision via ocrmac, accurate, en) every k = round(fps/12) frames.
  2. Track detections across samples (string similarity, digits folded so
     counters stay one item, plus box overlap) into items; bisect the first and
     last legible frame with OCR on a crop.
  3. Per item and per transition (reveal, exit) measure the region frame by
     frame against a clean background frame B (the last quiet frame before the
     text arrives, or the first after it has gone):
        D_f = |I_f - I_B|, ink energy E_f = sum(max(D_f - noise, 0))
     E is linear in opacity under alpha compositing and does not care where the
     glyphs are, so E_f / E_settled is the opacity proxy. Weighted centroids and
     spreads of the same map give position and scale. Words are split at the
     widest ink gaps (as many as the OCR string has spaces), so each word gets
     its own start frame; columns within a word give the type-on test.
     Moves are found and fitted with ease.find_moves / ease.fit.
  4. Size and colour at the settled frame; cap and x-height from glyph
     components mapped to the OCR string when the counts agree.
  5. Font: render the string in every candidate face (fonts/ + system fonts),
     scale to the measured ink height, solve letter-spacing from the ink width,
     compare shapes (Pearson on blurred coverage). Glyphs are cached per face.

Frame convention: a reveal's "start" is the last frame with no ink (progress
0, Remotion's interpolate convention), "end" the first settled frame. An exit's
"start" is the last fully visible frame, "end" the first frame with no ink.
"""
from __future__ import annotations

import difflib
import glob
import json
import os
import re
import time
from collections import Counter, OrderedDict

import cv2
import numpy as np

from .core import CACHE, FONTS, log, r
from .ease import describe, find_moves, fit

MIN_CONF = 0.5
SIM_MATCH = 0.5
OVERLAP_MATCH = 0.2
HN = 40               # comparison height for font matching
REF = 64              # glyph render size for the font bank
CONFIDENT = 0.90      # font score needed to call a match


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _norm(s, fold_digits=True):
    s = s.lower().replace("’", "'").replace("‘", "'")
    if fold_digits:
        s = re.sub(r"\d", "0", s)
    s = re.sub(r"[^a-z0-9'&+ ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _sim(a, b):
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    sh, lo = (a, b) if len(a) <= len(b) else (b, a)
    if len(sh) >= 2 and sh in lo:          # growing text (word-by-word, type-on)
        return max(0.75, difflib.SequenceMatcher(None, a, b).ratio())
    return difflib.SequenceMatcher(None, a, b).ratio()


def _overlap(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix = min(x1 + w1, x2 + w2) - max(x1, x2)
    iy = min(y1 + h1, y2 + h2) - max(y1, y2)
    if ix <= 0 or iy <= 0:
        return 0.0
    return ix * iy / max(1e-6, min(w1 * h1, w2 * h2))


def _union(boxes):
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return [x0, y0, x1 - x0, y1 - y0]


def _pad(box, px, py, W, H):
    x, y, w, h = box
    x0, y0 = max(0, int(x - px)), max(0, int(y - py))
    x1, y1 = min(W, int(np.ceil(x + w + px))), min(H, int(np.ceil(y + h + py)))
    return [x0, y0, x1 - x0, y1 - y0]


def _hex(bgr):
    b, g, rr = [int(round(float(v))) for v in bgr]
    return f"#{rr:02X}{g:02X}{b:02X}"


class _Frames:
    """Small LRU of decoded full frames (BGR uint8)."""

    def __init__(self, e, size=64):
        self.e, self.size, self.d = e, size, OrderedDict()

    def get(self, f):
        if f in self.d:
            self.d.move_to_end(f)
            return self.d[f]
        im = self.e.frame(f)
        self.d[f] = im
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return im


# --------------------------------------------------------------------------- #
# OCR
# --------------------------------------------------------------------------- #
class _OCR:
    def __init__(self, e):
        self.e = e
        self.path = os.path.join(e.cache, "text_ocr.json")
        self.calls, self.seconds = 0, 0.0
        stamp = f"{e.n}:{os.path.getmtime(e.frame_path(0)):.0f}"
        self.cache = {}
        if os.path.exists(self.path):
            try:
                with open(self.path) as fh:
                    d = json.load(fh)
                if d.get("stamp") == stamp:
                    self.cache = d["ocr"]
            except Exception:
                pass
        self.stamp = stamp

    def save(self):
        with open(self.path, "w") as fh:
            json.dump({"stamp": self.stamp, "ocr": self.cache}, fh)

    def __call__(self, f, frames, crop=None):
        """Detections in frame f (optionally inside crop [x,y,w,h]); boxes in frame px."""
        key = str(f) if crop is None else f"{f}:{','.join(str(int(v)) for v in crop)}"
        if key in self.cache:
            return self.cache[key]
        from ocrmac import ocrmac
        from PIL import Image
        im = frames.get(f)
        ox = oy = 0
        if crop is not None:
            x, y, w, h = [int(v) for v in crop]
            im = im[y:y + h, x:x + w]
            ox, oy = x, y
        H, W = im.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        t0 = time.time()
        try:
            res = ocrmac.OCR(pil, recognition_level="accurate", language_preference=["en-US"]).recognize()
        except Exception:
            res = []
        self.seconds += time.time() - t0
        self.calls += 1
        out = []
        for text, conf, (bx, by, bw, bh) in res:
            t = text.strip()
            if conf < MIN_CONF or not re.search(r"[A-Za-z0-9]", t):
                continue
            out.append({"text": t, "conf": round(float(conf), 3),
                        "box": [round(bx * W + ox, 1), round((1 - by - bh) * H + oy, 1), round(bw * W, 1), round(bh * H, 1)]})
        self.cache[key] = out
        return out


# --------------------------------------------------------------------------- #
# grouping
# --------------------------------------------------------------------------- #
def _track(samples, k):
    """samples: [(f, dets)] in frame order -> list of tracks {'dets': [(f, det)]}."""
    tracks = []
    gap = 5 * k
    for f, dets in samples:
        active = [t for t in tracks if f - t["dets"][-1][0] <= gap]
        cands = []
        for di, d in enumerate(dets):
            for ti, t in enumerate(active):
                lf, ld = t["dets"][-1]
                ov = _overlap(d["box"], ld["box"])
                hr = d["box"][3] / max(1e-6, ld["box"][3])
                if ov < OVERLAP_MATCH or not 0.45 < hr < 2.2:
                    continue
                s = _sim(d["text"], ld["text"])
                if s >= SIM_MATCH:
                    cands.append((s + ov, di, ti))
        cands.sort(reverse=True)
        used_d, used_t = set(), set()
        for _, di, ti in cands:
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            active[ti]["dets"].append((f, dets[di]))
        for di, d in enumerate(dets):
            if di not in used_d:
                tracks.append({"dets": [(f, d)]})
    # keep tracks read in at least two samples (single reads are mostly
    # misreads of blurred or moving text)
    keep = [t for t in tracks if len(t["dets"]) >= 2 and np.mean([d["conf"] for _, d in t["dets"]]) >= 0.75]
    # absorb fragments: a short-lived track whose text is inside a co-existing
    # track's text and whose boxes sit inside that track's boxes
    keep.sort(key=lambda t: -len(t["dets"]))
    out = []
    for t in keep:
        f0, f1 = t["dets"][0][0], t["dets"][-1][0]
        txt = _norm(max((d["text"] for _, d in t["dets"]), key=len))
        absorbed = False
        for o in out:
            g0, g1 = o["dets"][0][0], o["dets"][-1][0]
            if f0 < g0 - 4 * k or f1 > g1 + 4 * k:
                continue
            otxt = _norm(max((d["text"] for _, d in o["dets"]), key=len))
            if txt and txt in otxt and _overlap(_union([d["box"] for _, d in t["dets"]]), _union([d["box"] for _, d in o["dets"]])) > 0.6:
                # a fragment (e.g. the first words of a line read before the
                # rest): fold its reads into the longer track
                have = {f for f, _ in o["dets"]}
                o["dets"] = sorted(o["dets"] + [(f, d) for f, d in t["dets"] if f not in have], key=lambda fd: fd[0])
                absorbed = True
                break
        if not absorbed:
            out.append(t)
    out.sort(key=lambda t: (t["dets"][0][0], t["dets"][0][1]["box"][1]))
    return out


def _item_text(dets):
    """The settled text: most common string among the longest reads."""
    texts = [d["text"] for _, d in dets]
    L = max(len(_norm(t, False)) for t in texts)
    longest = [t for t in texts if len(_norm(t, False)) >= 0.9 * L]
    return Counter(longest).most_common(1)[0][0]


def _bisect(ocr, frames, lo, hi, ref_text, box, want_present_at_hi=True):
    """lo absent / hi present (or the reverse for an exit); returns the boundary
    frame that is present."""
    W, H = frames.e.size
    crop = _pad(box, box[3] * 1.2 + 20, box[3] * 1.0 + 10, W, H)

    def present(f):
        return any(_sim(d["text"], ref_text) >= 0.6 and _overlap(d["box"], box) > 0.2 for d in ocr(f, frames, crop))

    a, b = lo, hi  # a: absent side, b: present side
    while abs(b - a) > 1:
        m = (a + b) // 2
        if present(m):
            b = m
        else:
            a = m
    return b


# --------------------------------------------------------------------------- #
# per-frame measurement of a transition
# --------------------------------------------------------------------------- #
def _stack(frames, idx, R):
    x, y, w, h = R
    return np.stack([frames.get(f)[y:y + h, x:x + w] for f in idx])


def _ink(im, pol, kernel):
    """Frame-local ink map: how far each pixel sits from a background estimate
    with strokes narrower than the kernel removed (closing for dark text,
    opening for light text, chosen per channel). Needs no clean background
    frame, so it survives washes, blurs and slow camera moves behind the text."""
    op = cv2.morphologyEx(im, cv2.MORPH_OPEN, kernel).astype(np.int16)
    cl = cv2.morphologyEx(im, cv2.MORPH_CLOSE, kernel).astype(np.int16)
    a = im.astype(np.int16)
    d = np.where(pol[None, None, :] > 0, a - op, cl - a)
    return np.clip(d, 0, None).max(axis=-1).astype(np.float32)


def _measure(e, frames, it, kind, k, others):
    """Measure one transition (kind 'in' or 'out'). Returns series + helpers or None."""
    fps = e.fps
    W, H = e.size
    h = it["h_med"]
    dets = it["dets"]
    if kind == "in":
        anchor = it["ocr_first"]
        lo = max(0, anchor - int(round(1.4 * fps)))
        hi = min(it["ocr_last"], anchor + int(round(1.6 * fps)))
        near = [(f, d) for f, d in dets if anchor <= f <= anchor + 1.6 * fps] or [dets[0]]
    else:
        anchor = it["ocr_last"]
        lo = max(it["ocr_first"], anchor - int(round(1.6 * fps)))
        hi = min(e.n - 1, anchor + int(round(0.5 * fps)))
        near = [(f, d) for f, d in dets if anchor - 1.6 * fps <= f <= anchor] or [dets[-1]]
    if hi - lo < 3:
        return None
    U = _union([d["box"] for _, d in near])
    R = _pad(U, 0.5 * h + 6, 0.55 * h + 6, W, H)
    idx = list(range(lo, hi + 1))
    st = _stack(frames, idx, R)
    T = len(idx)

    # reference read: the longest text near the anchor
    rf, rd = max(near, key=lambda fd: (len(fd[1]["text"]), -abs(fd[0] - anchor)))
    ob = rd["box"]
    bx0 = int(max(0, ob[0] - 0.15 * h - R[0])); bx1 = int(min(R[2], ob[0] + ob[2] + 0.15 * h - R[0]))
    by0 = int(max(0, ob[1] - 0.15 * h - R[1])); by1 = int(min(R[3], ob[1] + ob[3] + 0.15 * h - R[1]))
    if bx1 - bx0 < 4 or by1 - by0 < 4:
        return None
    ref = st[rf - lo][by0:by1, bx0:bx1]
    flat = ref.reshape(-1, 3).astype(np.float32)
    med = np.median(flat, axis=0)
    p5, p95 = np.percentile(flat, 4, axis=0), np.percentile(flat, 96, axis=0)
    pol = np.where((p95 - med) > (med - p5), 1, -1)
    # stroke width from a first pass, then the real kernel
    k0 = max(5, int(0.35 * h) | 1)
    ink0 = _ink(st[rf - lo], pol, cv2.getStructuringElement(cv2.MORPH_RECT, (k0, k0)))[by0:by1, bx0:bx1]
    _, m0 = cv2.threshold(np.clip(ink0, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dist = cv2.distanceTransform((m0 > 0).astype(np.uint8), cv2.DIST_L2, 3)
    sw = 2.0 * float(np.percentile(dist[m0 > 0], 90)) if (m0 > 0).any() else 0.1 * h
    ks = int(np.clip(2.2 * sw + 3, 5, 0.7 * h)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks))

    # other text near this one is masked out so it can't leak into the energy
    keep = np.ones((R[3], R[2]), bool)
    for of, obox in others:
        if lo <= of <= hi:
            x0 = int(max(0, obox[0] - 0.1 * obox[3] - R[0])); x1 = int(min(R[2], obox[0] + obox[2] + 0.1 * obox[3] - R[0]))
            y0 = int(max(0, obox[1] - 0.1 * obox[3] - R[1])); y1 = int(min(R[3], obox[1] + obox[3] + 0.1 * obox[3] - R[1]))
            if x1 > x0 and y1 > y0:
                keep[y0:y1, x0:x1] = False
    # own text always counts (unpadded box: a neighbour's descender can reach
    # into the padded one)
    keep[int(max(0, ob[1] - R[1])):int(ob[1] + ob[3] - R[1]), int(max(0, ob[0] - R[0])):int(ob[0] + ob[2] - R[0])] = True

    ink = np.stack([_ink(st[i], pol, kernel) for i in range(T)]) * keep[None]
    # noise floor: ink found away from the text at the reference frame
    inr = ink[rf - lo]
    far = np.ones_like(keep)
    far[max(0, by0 - ks):by1 + ks, max(0, bx0 - ks):bx1 + ks] = False
    far &= keep
    nf = float(np.percentile(inr[far], 99.5)) if far.sum() > 50 else 0.0
    core_vals = inr[by0:by1, bx0:bx1]
    hi99 = float(np.percentile(core_vals, 99.5))
    nf = max(nf, 6.0, 0.08 * hi99)
    Dc = np.clip(ink - nf, 0, None)
    E = Dc.reshape(T, -1).sum(axis=1)
    if E.max() <= 0:
        return None

    # settled frame: first (in) / last (out) frame at >= 90 % of the peak that
    # then holds within 2 % for 6 frames
    # the settled frame lies on the legible side of the OCR anchor
    ia = anchor - lo
    if kind == "in":
        Emax = float(E[ia:].max())
        i90 = next(i for i in range(ia, T) if E[i] >= 0.9 * Emax)
        cand = range(i90, T - 5)
    else:
        Emax = float(E[:ia + 1].max())
        i90 = next(i for i in range(ia, -1, -1) if E[i] >= 0.9 * Emax)
        cand = range(i90, 4, -1)
    if Emax <= 0:
        return None
    S = i90
    for i in cand:
        win = E[i:i + 6] if kind == "in" else E[i - 5:i + 1]
        if np.ptp(win) < 0.03 * Emax:
            S = i
            break
    sl = slice(S, min(T, S + 8)) if kind == "in" else slice(max(0, S - 7), S + 1)
    Es = float(np.median(E[sl]))
    if Es <= 0:
        return None
    o = E / Es
    clean = bool(o[0] < 0.04) if kind == "in" else bool(o[-1] < 0.04)

    # ink mask at S inside the OCR box of the settled read
    sb = it["box_at"](idx[S])
    mx0 = int(max(0, sb[0] - 0.15 * h - R[0])); mx1 = int(min(R[2], sb[0] + sb[2] + 0.15 * h - R[0]))
    my0 = int(max(0, sb[1] - 0.2 * h - R[1])); my1 = int(min(R[3], sb[1] + sb[3] + 0.2 * h - R[1]))
    core = Dc[S]
    inbox = np.zeros_like(core, bool)
    inbox[my0:my1, mx0:mx1] = True
    vals = core[inbox & (core > 0)]
    if len(vals) < 20:
        return None
    top = float(np.percentile(vals, 99))
    M = (core > 0.3 * top) & inbox
    if M.sum() < 20:
        return None
    # band: the settled glyphs grown by the room a rise / slide needs. Opacity
    # is measured inside it from the raw (unclipped) ink, which stays linear in
    # alpha down to faint frames; the clipped map drives the centroids.
    band = cv2.dilate(M.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (int(0.3 * h) | 1, int(0.8 * h) | 1))).astype(bool)
    Dc *= band[None]
    raw = ink * band[None]
    return {"kind": kind, "idx": idx, "lo": lo, "R": R, "st": st, "Dc": Dc, "raw": raw, "E": E, "S": S, "clean": clean,
            "nf": nf, "o": o, "M": M, "hi99": top, "pol": pol.tolist(), "kernel": ks}


def _word_spans(M, words):
    """Column ranges per word. Each word gap is looked for near where the
    character count puts it, at the column whose neighbourhood holds the least
    ink (italic descenders can tuck under the previous word, so an empty
    column is not required)."""
    n_words = max(1, len(words))
    prof = M.sum(axis=0).astype(np.float32)
    xs = np.where(prof > 0)[0]
    if len(xs) == 0:
        return [], []
    a, b = int(xs[0]), int(xs[-1]) + 1
    bounds = [0]
    if n_words > 1:
        text = " ".join(words)
        cw = (b - a) / max(1, len(text))
        win = max(3, int(0.6 * cw))
        sm = np.convolve(prof, np.ones(win, np.float32) / win, mode="same")
        last = a
        for k in range(n_words - 1):
            pos = a + (len(" ".join(words[:k + 1])) + 0.5) * cw
            lo_, hi_ = int(max(last + 1, pos - 2.5 * cw)), int(min(b - 1, pos + 2.5 * cw))
            if hi_ <= lo_:
                continue
            # 1) a real empty run as wide as a word gap; 2) else the least ink
            runs, x_ = [], lo_
            while x_ < hi_:
                if prof[x_] == 0:
                    s0 = x_
                    while x_ < hi_ and prof[x_] == 0:
                        x_ += 1
                    if x_ - s0 >= 0.35 * cw:
                        runs.append((x_ - s0, -abs((s0 + x_) / 2 - pos), (s0 + x_) // 2))
                else:
                    x_ += 1
            if runs:
                x = int(max(runs)[2])
            else:
                l2, h2 = int(max(last + 1, pos - 1.5 * cw)), int(min(b - 1, pos + 1.5 * cw))
                seg = sm[l2:h2] if h2 > l2 else sm[lo_:hi_]
                base_ = l2 if h2 > l2 else lo_
                cand = np.where(seg <= seg.min() + 1e-6)[0] + base_
                x = int(cand[np.argmin(np.abs(cand - pos))])
            bounds.append(x)
            last = x
    bounds.append(M.shape[1])
    spans = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    inks = []
    for s_, t_ in spans:
        cx = np.where(prof[s_:t_] > 0)[0]
        inks.append((s_ + int(cx[0]), s_ + int(cx[-1]) + 1) if len(cx) else (s_, t_))
    return spans, inks


def _series(m, cols):
    """Per-frame opacity proxy, weighted centroid and spread for a column range."""
    s, t = cols
    Dc = m["Dc"][:, :, s:t]
    T, hh, ww = Dc.shape
    S = m["S"]
    sl = slice(S, min(T, S + 8)) if m["kind"] == "in" else slice(max(0, S - 7), S + 1)
    Er = m["raw"][:, :, s:t].reshape(T, -1).sum(axis=1)
    Em = Er.copy()
    if T >= 3:
        Em[1:-1] = np.median(np.stack([Er[:-2], Er[1:-1], Er[2:]]), axis=0)
    base = float(Em[:S + 1].min()) if m["kind"] == "in" else float(Em[S:].min())
    Es = float(np.median(Er[sl])) - base
    o = (Er - base) / (Es if Es > 0 else 1.0)
    E = Dc.reshape(T, -1).sum(axis=1)
    tot = E + 1e-6
    rows = Dc.sum(axis=2)                      # T, hh
    colsum = Dc.sum(axis=1)                    # T, ww
    ys = np.arange(hh, dtype=np.float32)
    xs = np.arange(ww, dtype=np.float32) + s
    yc = (rows * ys).sum(axis=1) / tot
    xc = (colsum * xs).sum(axis=1) / tot
    sy = np.sqrt(np.clip((rows * (ys[None] - yc[:, None]) ** 2).sum(axis=1) / tot, 0, None))
    sx = np.sqrt(np.clip((colsum * (xs[None] - xc[:, None]) ** 2).sum(axis=1) / tot, 0, None))
    valid = o >= 0.25
    for a in (yc, xc, sy, sx):
        a[~valid] = np.nan
    return {"o": o, "yc": yc, "xc": xc, "sy": sy, "sx": sx}


def _edge(o, m, thr=0.04):
    """Reveal: the last frame (index) with no ink before the text settles.
    Exit: the first frame (index) with no ink after the settled frame."""
    S = m["S"]
    if o[S] < 0.3:
        return None
    if m["kind"] == "in":
        for i in range(S, -1, -1):
            if o[i] < thr:
                return i
        return 0
    for i in range(S, len(o)):
        if o[i] < thr:
            return i
    return len(o) - 1


def _fit_prop(frames_abs, vals, fps, prop, word=None, extra=None, spring=False):
    res = fit(frames_abs, vals, fps, want_spring=spring)
    if not res:
        return None
    d = {"property": prop}
    if word is not None:
        d["word"] = word
    d.update(res)
    d["describe"] = describe(res)
    if extra:
        d.update(extra)
    return d


def _unit_motion(m, ser, start_i, fps, h, prop_word=None, spring=True):
    """Classify one unit (a word or the whole line) and fit its moves."""
    idx = m["idx"]
    kind = m["kind"]
    S = m["S"]
    o = ser["o"]
    T = len(o)
    if start_i is None:
        return None
    a, b = (start_i, S) if kind == "in" else (S, start_i)
    if b - a < 1:
        b = a + 1
    fr = np.arange(T)
    # opacity move: find_moves on the ascending series, pick the one at the edge
    o_c = np.clip(o, -0.2, 1.5)
    moves = find_moves(o_c, min_change=0.3)
    mv = None
    for s, t in moves:
        if s <= max(a, b) and t >= min(a, b) - 1:
            if mv is None or abs((s if kind == "in" else t) - start_i) < abs((mv[0] if kind == "in" else mv[1]) - start_i):
                mv = (s, t)
    jump = False
    if kind == "in":
        nxt = min(T - 1, start_i + 1)
        jump = o[nxt] >= 0.8
    else:
        prv = max(0, start_i - 1)
        jump = o[prv] >= 0.8
    fits = []
    o_end = None
    if mv and not jump:
        s, t = mv
        if kind == "in":
            s = start_i
        else:
            t = start_i
        if t - s >= 2:
            f_ = _fit_prop([idx[i] for i in range(s, t + 1)], o_c[s:t + 1], fps, "opacity", prop_word, spring=spring)
            if f_:
                fits.append(f_)
                o_end = (idx[s], idx[t])
    if o_end is None:
        o_end = (idx[a], idx[b]) if not jump else ((idx[start_i], idx[min(T - 1, start_i + 1)]) if kind == "in" else (idx[max(0, start_i - 1)], idx[start_i]))

    # position / scale relative to the settled frame, from inked frames in the move
    span = range(min(a, b), max(a, b) + 1)
    lo_i = max(0, min(span) - 1)
    hi_i = min(T - 1, max(span) + 1)
    sl_S = slice(S, min(T, S + 6)) if kind == "in" else slice(max(0, S - 5), S + 1)
    yS, xS, sS = (float(np.nanmedian(ser[q][sl_S])) for q in ("yc", "xc", "sy"))
    res = {}
    rows = [i for i in range(lo_i, hi_i + 1) if 0.25 <= o[i] <= 0.97 and not np.isnan(ser["yc"][i])]
    for q, ref in (("yc", yS), ("xc", xS)):
        if len(rows) >= 2:
            x_ = 1 - o[rows]
            dv = ser[q][rows] - ref
            Dq = float((x_ * dv).sum() / max(1e-6, (x_ ** 2).sum()))
            pred = Dq * x_
            ss = float(((dv - pred) ** 2).sum())
            st_ = float(((dv - dv.mean()) ** 2).sum()) + 1e-6
            r2 = 1 - ss / st_ if st_ > 1e-3 else 0.0
            first_meas = float(dv[0] if kind == "in" else dv[-1])
        else:
            Dq, r2, first_meas = 0.0, 0.0, 0.0
        res[q] = (Dq, r2, first_meas)
    sc = 1.0
    if len(rows) >= 2 and sS > 0:
        sv = ser["sy"][rows] / sS
        sc = float(sv[0] if kind == "in" else sv[-1])
    thr_px = max(4.0, 0.08 * h)

    def agreed(q):
        # a move counts when the extrapolated and the measured travel agree
        Dq, r2, fm = res[q]
        if abs(Dq) >= thr_px and r2 >= 0.5 and np.sign(fm) == np.sign(Dq) and abs(fm) >= 0.5 * thr_px:
            return Dq
        return 0.0
    dy, dx = agreed("yc"), agreed("xc")
    # decoupled moves: the text travels while (nearly) opaque
    opaque = np.where(o >= 0.9, 1.0, np.nan)
    dec = {}
    for q in ("yc", "xc"):
        vals_ = ser[q] * opaque
        best_ = 0.0
        for s_, t_ in find_moves(vals_, min_change=thr_px):
            if t_ < lo_i - 3 or s_ > hi_i + 3:
                continue
            tv = float(vals_[t_] - vals_[s_])
            if abs(tv) > abs(best_):
                best_ = tv
        dec[q] = best_
    if dy == 0.0 and dx == 0.0 and max(abs(dec["yc"]), abs(dec["xc"])) >= thr_px:
        # express as (start position) - (settled position) like the coupled case
        if abs(dec["yc"]) >= abs(dec["xc"]):
            dy = -dec["yc"] if kind == "in" else dec["yc"]
        else:
            dx = -dec["xc"] if kind == "in" else dec["xc"]
    # direction: dy is (position at zero opacity) - (settled position)
    if abs(dy) >= thr_px and abs(dy) >= abs(dx):
        style = ("rise" if dy > 0 else "drop") if kind == "in" else ("drop" if dy > 0 else "rise")
    elif abs(dx) >= thr_px:
        style = ("slide-left" if dx > 0 else "slide-right") if kind == "in" else ("slide-right" if dx > 0 else "slide-left")
    elif abs(np.log(max(1e-3, sc))) >= 0.1 and len(rows) >= 3:
        style = "scale"
    elif jump:
        style = "cut"
    else:
        style = "fade"

    # position fits: coupled with opacity -> share its timing and extrapolate
    # the zero-opacity position; otherwise find_moves on the measured series
    for q, prop in (("yc", "y"), ("xc", "x")):
        Dq, r2, first_meas = res[q]
        if (dy if q == "yc" else dx) == 0.0:
            continue
        ref = yS if q == "yc" else xS
        vals = ser[q].copy()
        if r2 > 0.6 and o_end and fits:
            s_abs, t_abs = o_end
            s, t = s_abs - m["lo"], t_abs - m["lo"]
            seg = vals[s:t + 1].copy()
            if kind == "in":
                seg[0] = ref + Dq
            else:
                seg[-1] = ref + Dq
            seg[np.isnan(seg)] = np.nan
            f_ = _fit_prop(list(range(s_abs, t_abs + 1)), seg + m["R"][1 if q == "yc" else 0], fps, prop, prop_word,
                           {"travel_px": r(Dq if kind == "in" else Dq, 1), "travel_measured_px": r(first_meas, 1),
                            "edge_extrapolated": True, "coupled_r2": r(r2, 3)})
            if f_:
                fits.append(f_)
        else:
            for s, t in find_moves(vals * opaque, min_change=thr_px):
                if t < lo_i - 3 or s > hi_i + 3:
                    continue
                vv = vals * opaque
                f_ = _fit_prop([idx[i] for i in range(s, t + 1)], vv[s:t + 1] + m["R"][1 if q == "yc" else 0], fps, prop, prop_word,
                               {"travel_px": r(vv[t] - vv[s], 1), "edge_extrapolated": False})
                if f_:
                    fits.append(f_)
    if style == "scale":
        sv = ser["sy"] / sS
        for s, t in find_moves(sv, min_change=0.08):
            if t < lo_i - 3 or s > hi_i + 3:
                continue
            f_ = _fit_prop([idx[i] for i in range(s, t + 1)], sv[s:t + 1], fps, "scale", prop_word)
            if f_:
                fits.append(f_)
    return {"style": style, "start": o_end[0], "end": o_end[1], "moves": fits,
            "dy_px": r(dy, 1), "dx_px": r(dx, 1), "scale_at_edge": r(sc, 3)}


def _transition(e, m, words, h):
    """Classify a measured transition into the json shape."""
    fps = e.fps
    idx = m["idx"]
    kind = m["kind"]
    spans, inks = _word_spans(m["M"], words)
    wnames = words if len(spans) == len(words) else [f"w{i + 1}" for i in range(len(spans))]
    whole = (0, m["M"].shape[1])
    line_ser = _series(m, whole)
    line_edge = _edge(line_ser["o"], m)
    out = {"style": None, "start": None, "end": None, "word_starts": [], "moves": []}
    if line_edge is None:
        out["style"] = "unknown"
        return out, spans, inks, wnames
    per = []
    for name, sp in zip(wnames, spans):
        ser = _series(m, sp)
        ed = _edge(ser["o"], m)
        per.append((name, sp, ser, ed))
    edges = [idx[ed] for _, _, _, ed in per if ed is not None]
    spread = (max(edges) - min(edges)) if len(edges) >= 2 else 0

    # type-on: within-word column appearance spread, monotone in x
    typeon = False
    cols_x, cols_t = [], []
    within = []
    bin_w = max(2, int(0.12 * h))
    colE = m["Dc"].sum(axis=1)                       # T, w (clipped: half-height crossing only)
    S = m["S"]
    Ssl = slice(S, min(len(idx), S + 8)) if kind == "in" else slice(max(0, S - 7), S + 1)
    for name, sp, ser, ed in per:
        s, t = inks[wnames.index(name)] if name in wnames else sp
        ts = []
        for x0 in range(s, t, bin_w):
            c = colE[:, x0:min(t, x0 + bin_w)].sum(axis=1)
            ref_ = float(np.median(c[Ssl]))
            if ref_ <= 0:
                continue
            c = c / ref_
            hit = None
            if kind == "in":
                for i in range(S, -1, -1):
                    if c[i] < 0.5:
                        hit = i + 1
                        break
            else:
                for i in range(S, len(c)):
                    if c[i] < 0.5:
                        hit = i
                        break
            if hit is not None and hit < len(idx):
                ts.append(idx[hit])
                cols_x.append(x0)
                cols_t.append(idx[hit])
        if len(ts) >= 3:
            within.append(np.percentile(ts, 90) - np.percentile(ts, 10))
    if len(cols_x) >= 6 and within:
        from scipy.stats import spearmanr
        rho = spearmanr(cols_x, cols_t).correlation if len(set(cols_t)) > 1 else 0.0
        rho = 0 if rho is None or np.isnan(rho) else rho
        if np.median(within) >= 3 and rho > 0.8:
            typeon = True

    if typeon:
        u = _unit_motion(m, line_ser, line_edge, fps, h)
        out.update({"style": "type-on", "start": idx[line_edge], "end": u["end"] if u else None,
                    "moves": (u or {}).get("moves", []), "chars_per_frame": None})
        span_f = max(cols_t) - min(cols_t)
        if span_f > 0:
            out["chars_per_frame"] = r(len(re.sub(r"\s", "", " ".join(words))) / span_f, 3)
        out["word_starts"] = [[n, idx[ed]] for n, _, _, ed in per if ed is not None]
        return out, spans, inks, wnames

    # word-by-word: words start at different frames, in reading order (either way)
    order = [idx[ed] for _, _, _, ed in per if ed is not None]
    mono = len(order) >= 2 and (all(b >= a for a, b in zip(order, order[1:])) or all(b <= a for a, b in zip(order, order[1:])))
    if len(per) >= 2 and spread >= (3 if kind == "in" else 4) and mono:
        units = []
        for name, sp, ser, ed in per:
            if ed is None:
                continue
            u = _unit_motion(m, ser, ed, fps, h, name, spring=not units)
            if u:
                units.append((name, idx[ed], u))
        styles = Counter(u["style"] for _, _, u in units)
        out["style"] = "word-by-word"
        out["unit_style"] = styles.most_common(1)[0][0] if styles else None
        out["word_starts"] = [[n, f] for n, f, _ in units] if kind == "in" else []
        if kind == "out":
            out["word_starts"] = [[n, u["start"]] for n, _, u in units]
            out["word_ends"] = [[n, f] for n, f, _ in units]
        out["start"] = min(u["start"] for _, _, u in units) if units else idx[line_edge]
        out["end"] = max(u["end"] for _, _, u in units) if units else None
        for _, _, u in units:
            out["moves"] += u["moves"]
        tr = [u["dy_px"] for _, _, u in units if u["dy_px"] is not None]
        out["unit_travel_y_px"] = r(float(np.median(tr)), 1) if tr else None
        if kind == "in":
            steps = np.diff(sorted(f for _, f, _ in units))
            out["word_step_frames"] = r(float(np.median(steps)), 1) if len(steps) else None
        return out, spans, inks, wnames

    u = _unit_motion(m, line_ser, line_edge, fps, h)
    if not u:
        out["style"] = "unknown"
        return out, spans, inks, wnames
    out.update({"style": u["style"], "start": u["start"], "end": u["end"], "moves": u["moves"],
                "travel_y_px": u["dy_px"], "travel_x_px": u["dx_px"], "scale_at_edge": u["scale_at_edge"]})
    if kind == "in":
        out["word_starts"] = [[n, idx[ed]] for n, _, _, ed in per if ed is not None] if len(per) >= 2 else []
    return out, spans, inks, wnames


# --------------------------------------------------------------------------- #
# size, colour, glyph metrics
# --------------------------------------------------------------------------- #
FLAT_CAPS = set("ABDEFHIKLMNPRTUVWXYZ")
FLAT_X = "xzvwuyrnm"
ROUND_X = "aceos"
DESC = set("gjpqy")


def _glyph_metrics(M, text):
    """Cap height / x-height from connected components mapped to characters."""
    num, lab, stats, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8), 8)
    comps = [stats[i] for i in range(1, num) if stats[i][4] >= 3]
    if not comps:
        return None, None, "none"
    hmax = max(c[3] for c in comps)
    comps = [c for c in comps if c[4] >= max(3, 0.002 * hmax * hmax)]
    comps.sort(key=lambda c: c[0])
    # merge components that overlap horizontally (i/j dots, accents, ':' ';' '%')
    groups = []
    for c in comps:
        x, y, w, hh = c[0], c[1], c[2], c[3]
        if groups:
            gx, gy, gw, gh = groups[-1]
            ov = min(gx + gw, x + w) - max(gx, x)
            if ov > 0.5 * min(gw, w):
                nx, ny = min(gx, x), min(gy, y)
                groups[-1] = [nx, ny, max(gx + gw, x + w) - nx, max(gy + gh, y + hh) - ny]
                continue
        groups.append([x, y, w, hh])
    chars = [c for c in text if not c.isspace()]
    if len(groups) != len(chars):
        return None, None, f"components {len(groups)} != chars {len(chars)}"
    base = [g[1] + g[3] for g, c in zip(groups, chars) if c.isalnum() and c not in DESC]
    if not base:
        return None, None, "no baseline"
    bl = float(np.median(base))
    caps = [bl - g[1] for g, c in zip(groups, chars) if c in FLAT_CAPS]
    xs = [bl - g[1] for g, c in zip(groups, chars) if c in FLAT_X]
    if not xs:
        xs = [bl - g[1] for g, c in zip(groups, chars) if c in ROUND_X]
    cap = float(np.median(caps)) if caps else None
    xh = float(np.median(xs)) if xs else None
    return cap, xh, "glyphs"


# --------------------------------------------------------------------------- #
# font bank
# --------------------------------------------------------------------------- #
SYSTEM_DIRS = ["/System/Library/Fonts", "/Library/Fonts", os.path.expanduser("~/Library/Fonts")]
SKIP = re.compile(r"emoji|lastresort|keyboard|symbol|wingding|webding|zapf ?ding|bodoni ornaments|apple braille|noto sans (?!mono)", re.I)


class FontBank:
    def __init__(self):
        self.dir = os.path.join(CACHE, "_fonts")
        os.makedirs(os.path.join(self.dir, "converted"), exist_ok=True)
        self.faces = self._index()
        self._pil = {}
        self._glyph = {}
        self._bad = set()

    def _files(self):
        out = []
        for p in sorted(glob.glob(os.path.join(FONTS, "**", "*"), recursive=True)):
            ext = os.path.splitext(p)[1].lower()
            if ext in (".woff", ".woff2"):
                dst = os.path.join(self.dir, "converted", os.path.splitext(os.path.basename(p))[0] + ".ttf")
                if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(p):
                    from fontTools.ttLib import TTFont
                    f = TTFont(p)
                    f.flavor = None
                    f.save(dst)
                out.append((dst, p, True))
            elif ext in (".ttf", ".otf", ".ttc"):
                out.append((p, p, True))
        for d in SYSTEM_DIRS:
            for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
                if os.path.splitext(p)[1].lower() in (".ttf", ".otf", ".ttc"):
                    out.append((p, p, False))
        return out

    def _index(self):
        import logging
        from fontTools.ttLib import TTCollection, TTFont
        logging.getLogger("fontTools").setLevel(logging.ERROR)
        ipath = os.path.join(self.dir, "index.json")
        old = {}
        if os.path.exists(ipath):
            try:
                with open(ipath) as fh:
                    old = json.load(fh)
            except Exception:
                old = {}
        new, faces, seen = {}, [], set()
        for path, shown, project in self._files():
            try:
                st = os.stat(path)
            except OSError:
                continue
            stamp = f"{st.st_mtime:.0f}:{st.st_size}"
            rec = old.get(path)
            if not rec or rec.get("stamp") != stamp:
                recs = []
                try:
                    if path.lower().endswith(".ttc"):
                        n = len(TTCollection(path, lazy=True).fonts)
                    else:
                        n = 1
                    for i in range(n):
                        f = TTFont(path, fontNumber=i, lazy=True)
                        nm = f["name"]
                        fam = nm.getDebugName(16) or nm.getDebugName(1) or os.path.basename(path)
                        if nm.getDebugName(16):
                            full = f"{fam} {nm.getDebugName(17) or nm.getDebugName(2) or ''}".strip()
                        else:
                            full = nm.getDebugName(4) or f"{fam} {nm.getDebugName(2) or ''}".strip()
                        sty = full[len(fam):].strip() if full.startswith(fam) else (nm.getDebugName(2) or "")
                        cm = f.getBestCmap() or {}
                        chars = "".join(chr(c) for c in sorted(cm) if c < 0x2100)
                        recs.append({"index": i, "family": fam, "style": sty, "chars": chars})
                        f.close()
                except Exception:
                    recs = []
                rec = {"stamp": stamp, "faces": recs}
            new[path] = rec
            for fr in rec["faces"]:
                name = f"{fr['family']} {fr['style']}".strip()
                if name in seen or name.startswith(".") or SKIP.search(name) or "a" not in fr["chars"] or "A" not in fr["chars"]:
                    continue
                seen.add(name)
                faces.append({"name": name, "family": fr["family"], "file": shown, "path": path, "index": fr["index"],
                              "chars": set(fr["chars"]), "project": project})
        with open(ipath, "w") as fh:
            json.dump(new, fh)
        return faces

    def pil(self, fc):
        key = (fc["path"], fc["index"])
        if key not in self._pil:
            from PIL import ImageFont
            try:
                self._pil[key] = ImageFont.truetype(fc["path"], REF, index=fc["index"])
            except Exception:
                self._pil[key] = None
        return self._pil[key]

    def glyph(self, fc, ch):
        key = (fc["path"], fc["index"], ch)
        g = self._glyph.get(key)
        if g is None:
            from PIL import Image, ImageDraw
            f = self.pil(fc)
            adv = float(f.getlength(ch))
            x0, y0, x1, y1 = f.getbbox(ch, anchor="ls")
            if x1 <= x0 or y1 <= y0:
                g = (None, 0, 0, adv)
            else:
                im = Image.new("L", (x1 - x0, y1 - y0), 0)
                ImageDraw.Draw(im).text((-x0, -y0), ch, font=f, fill=255, anchor="ls")
                g = (np.asarray(im, np.float32) / 255.0, x0, y0, adv)
            self._glyph[key] = g
        return g

    def layout(self, fc, text):
        """Pen positions (no tracking) and glyph tiles at REF size."""
        pens, tiles, x = [], [], 0.0
        for ch in text:
            g = self.glyph(fc, ch)
            pens.append(x)
            tiles.append(g)
            x += g[3]
        return pens, tiles

    @staticmethod
    def compose(pens, tiles, track):
        boxes = []
        for i, (p, g) in enumerate(zip(pens, tiles)):
            if g[0] is None:
                continue
            gx = p + i * track + g[1]
            boxes.append((gx, g[2], g))
        if not boxes:
            return None
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2][0].shape[1] for b in boxes)
        y1 = max(b[1] + b[2][0].shape[0] for b in boxes)
        W, H = int(np.ceil(x1 - x0)) + 1, int(y1 - y0) + 1
        can = np.zeros((H, W), np.float32)
        for gx, gy, g in boxes:
            a = g[0]
            xi, yi = int(round(gx - x0)), int(gy - y0)
            hh, ww = a.shape
            ww = min(ww, W - xi)
            if ww <= 0:
                continue
            np.maximum(can[yi:yi + hh, xi:xi + ww], a[:, :ww], out=can[yi:yi + hh, xi:xi + ww])
        return can


def _crop_ink(a, thr=0.25):
    ys, xs = np.where(a > thr)
    if len(ys) == 0:
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _prep(a, Wn):
    b = cv2.resize(a, (max(2, Wn), HN), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(b, (0, 0), 1.0)
    return b - b.mean()


def match_font(bank, alpha, text, top=3):
    """alpha: measured coverage (0..1) cropped to the ink box. Returns the top
    candidates [{name, file, score, size_px, tracking_em}]."""
    m = _crop_ink(alpha)
    if m is None or m.shape[0] < 6:
        return []
    Hm, Wm = m.shape
    Wn = int(round(Wm * HN / Hm))
    if Wn < 4:
        return []
    mm = _prep(m, Wn)
    mn = float(np.sqrt((mm ** 2).sum())) or 1.0
    need = set(c for c in text if not c.isspace())
    res = []
    for fc in bank.faces:
        miss = need - fc["chars"]
        t = text
        if miss:
            # tolerate OCR quote/punctuation quirks; not letters
            if any(c.isalnum() for c in miss):
                continue
            t = "".join(c for c in text if c not in miss)
        if bank.pil(fc) is None:
            continue
        try:
            pens, tiles = bank.layout(fc, t)
        except Exception:
            continue
        ink = [i for i, g in enumerate(tiles) if g[0] is not None]
        if not ink:
            continue
        top_y = min(tiles[i][2] for i in ink)
        bot_y = max(tiles[i][2] + tiles[i][0].shape[0] for i in ink)
        Hr = bot_y - top_y
        if Hr <= 2:
            continue
        x0 = min(pens[i] + tiles[i][1] for i in ink)
        x1 = max(pens[i] + tiles[i][1] + tiles[i][0].shape[1] for i in ink)
        W0 = x1 - x0
        Wt = Wm * Hr / Hm                         # measured width at REF scale
        nsteps = ink[-1] - ink[0]
        track = (Wt - W0) / nsteps if nsteps > 0 else 0.0
        tem = track / REF
        if not (-0.15 <= tem <= 0.25) and nsteps > 0:
            continue
        if nsteps == 0 and not (0.75 < Wt / max(1e-6, W0) < 1.33):
            continue
        can = FontBank.compose(pens, tiles, track)
        if can is None:
            continue
        c = _crop_ink(can)
        if c is None:
            continue
        cc = _prep(c, Wn)
        corr = float((mm * cc).sum() / (mn * (float(np.sqrt((cc ** 2).sum())) or 1.0)))
        pen = 1.0 if abs(tem) <= 0.08 else float(np.exp(-(abs(tem) - 0.08) / 0.06))
        score = corr * pen
        res.append({"name": fc["name"], "file": fc["file"], "score": score, "size_px": REF * Hm / Hr,
                    "tracking_em": tem, "corr": corr, "family": fc["family"]})
    res.sort(key=lambda d: -d["score"])
    return res if top is None else _dedup(res, top)


def _dedup(res, top):
    """One entry per family (styles of one family crowd the shortlist otherwise)."""
    out, fams = [], set()
    for d in res:
        if d["family"] in fams:
            continue
        fams.add(d["family"])
        out.append(d)
        if len(out) >= top:
            break
    return out


def _aggregate(per_word, top=3):
    """Line ranking from per-word scores, weighted by word length; a face that
    could not render a word scores 0 for it."""
    if not per_word:
        return []
    weights = [max(1, len(re.sub(r"[^A-Za-z0-9]", "", w))) for w, _ in per_word]
    tot = float(sum(weights))
    acc = {}
    for wt, (_, res) in zip(weights, per_word):
        for d in res:
            a = acc.setdefault(d["name"], {"name": d["name"], "file": d["file"], "family": d["family"], "s": 0.0, "sz": [], "tr": []})
            a["s"] += wt * d["score"]
            a["sz"].append((wt, d["size_px"]))
            a["tr"].append((wt, d["tracking_em"]))
    out = []
    for a in acc.values():
        wsum = sum(w for w, _ in a["sz"])
        out.append({"name": a["name"], "file": a["file"], "family": a["family"], "score": a["s"] / tot,
                    "size_px": sum(w * v for w, v in a["sz"]) / wsum, "tracking_em": sum(w * v for w, v in a["tr"]) / wsum})
    out.sort(key=lambda d: -d["score"])
    return _dedup(out, top)


# --------------------------------------------------------------------------- #
# the stage
# --------------------------------------------------------------------------- #
def run(e, frame_range=None, save=True):
    """Entry point. frame_range=(a, b) limits the per-item analysis to items
    first legible inside it (for quick checks); save=False skips the outputs."""
    t_start = time.time()
    fps, n = e.fps, e.n
    W, H = e.size
    k = max(1, int(round(fps / 12)))
    frames = _Frames(e, 96)
    ocr = _OCR(e)

    # 1. sampled OCR ---------------------------------------------------------
    samples = []
    sample_frames = list(range(0, n, k))
    if sample_frames[-1] != n - 1:
        sample_frames.append(n - 1)
    log(f"  OCR on {len(sample_frames)} frames (every {k})")
    for i, f in enumerate(sample_frames):
        samples.append((f, ocr(f, frames)))
        if i and i % 100 == 0:
            per = ocr.seconds / max(1, ocr.calls)
            log(f"    {i}/{len(sample_frames)} frames, {per * 1000:.0f} ms per OCR call")
    ocr.save()

    # 2. group + bisect ------------------------------------------------------
    tracks = _track(samples, k)
    log(f"  {len(tracks)} text items; refining first/last frames")
    items = []
    for t in tracks:
        dets = t["dets"]
        f0, f1 = dets[0][0], dets[-1][0]
        first = f0
        if f0 > 0:
            first = _bisect(ocr, frames, max(0, f0 - k), f0, dets[0][1]["text"], dets[0][1]["box"])
        last = f1
        if f1 < n - 1:
            last = _bisect(ocr, frames, min(n - 1, f1 + k), f1, dets[-1][1]["text"], dets[-1][1]["box"])
        hs = [d["box"][3] for _, d in dets]
        text = _item_text(dets)
        texts = list(dict.fromkeys(d["text"] for _, d in dets))
        it = {"dets": dets, "ocr_first": first, "ocr_last": last, "h_med": float(np.median(hs)), "text": text, "texts": texts}

        def box_at(f, dets=dets):
            return min(dets, key=lambda fd: abs(fd[0] - f))[1]["box"]
        it["box_at"] = box_at
        items.append(it)
    ocr.save()

    # 3-5. per item ----------------------------------------------------------
    for uid, it in enumerate(items):
        it["uid"] = uid
    alldets = [(f, d["box"], it["uid"]) for it in items for f, d in it["dets"]]
    log("  indexing fonts")
    bank = FontBank()
    log(f"  {len(bank.faces)} candidate faces")
    out_items = []
    crops = []
    for n_i, it in enumerate(sorted(items, key=lambda q: q["ocr_first"])):
        iid = f"t{n_i + 1:02d}"
        if frame_range and not (frame_range[0] <= it["ocr_first"] <= frame_range[1]):
            continue
        h = it["h_med"]
        words = it["text"].split()
        rec = {"id": iid, "text": it["text"], "first": it["ocr_first"], "last": it["ocr_last"],
               "first_legible": it["ocr_first"], "last_legible": it["ocr_last"]}
        if len(it["texts"]) > 1:
            rec["text_changes"] = len(it["texts"])
            rec["text_variants"] = it["texts"][:6]
        others = [(f, b) for f, b, j in alldets if j != it["uid"]]
        m_in = _measure(e, frames, it, "in", k, others) if it["ocr_first"] > 0 else None
        m_out = _measure(e, frames, it, "out", k, others) if it["ocr_last"] < n - 1 else None
        reveal = exit_ = None
        spans = inks = wnames = None
        if m_in:
            reveal, spans, inks, wnames = _transition(e, m_in, words, h)
            reveal["clean_background"] = bool(m_in["clean"])
            if reveal.get("start") is not None:
                rec["first"] = int(reveal["start"]) + 1
        if m_out:
            exit_, sp2, ink2, wn2 = _transition(e, m_out, words, h)
            exit_["clean_background"] = bool(m_out["clean"])
            if exit_.get("end") is not None:
                rec["last"] = int(exit_["end"]) - 1
            if spans is None:
                spans, inks, wnames = sp2, ink2, wn2
        if reveal is None:
            reveal = {"style": "cut" if it["ocr_first"] == 0 else "unknown", "start": it["ocr_first"], "end": it["ocr_first"],
                      "word_starts": [], "moves": [], "note": "on screen from the first frame" if it["ocr_first"] == 0 else "not measurable"}
        if exit_ is None:
            exit_ = {"style": "cut" if it["ocr_last"] == n - 1 else "unknown", "start": it["ocr_last"], "end": it["ocr_last"],
                     "word_starts": [], "moves": [], "note": "on screen to the last frame" if it["ocr_last"] == n - 1 else "not measurable"}

        # settled frame + appearance
        ref = m_in or m_out
        if ref is not None:
            S_abs = ref["idx"][ref["S"]]
            M = ref["M"]
            R = ref["R"]
            stS = ref["st"][ref["S"]]
            alpha = np.clip(ref["Dc"][ref["S"]] / max(1e-6, ref["hi99"]), 0, 1) * cv2.dilate(M.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        else:
            S_abs = (it["ocr_first"] + it["ocr_last"]) // 2
            ob = it["box_at"](S_abs)
            R = _pad(ob, 0.3 * h, 0.3 * h, W, H)
            img = frames.get(S_abs)[R[1]:R[1] + R[3], R[0]:R[0] + R[2]]
            border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
            bg = np.median(border, axis=0)
            dist = np.abs(img.astype(np.int16) - bg.astype(np.int16)).max(axis=-1).astype(np.uint8)
            _, Mo = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            M = Mo > 0
            stS = img
            alpha = np.clip(dist.astype(np.float32) / max(1.0, float(np.percentile(dist[M], 95)) if M.any() else 1.0), 0, 1)
        rec["settled"] = int(S_abs)
        ys, xs = np.where(M)
        ob = it["box_at"](S_abs)
        if len(ys):
            ink_box = [int(R[0] + xs.min()), int(R[1] + ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        else:
            ink_box = [int(v) for v in ob]
        rec["bbox"] = ink_box
        rec["ocr_bbox"] = [r(v, 1) for v in ob]
        rec["line_height_px"] = r(ob[3], 1)
        rec["ink_height_px"] = ink_box[3]
        Mc = M[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else M
        cap, xh, how = _glyph_metrics(Mc, it["text"])
        rec["cap_height_px"] = r(cap, 1)
        rec["x_height_px"] = r(xh, 1)
        rec["glyph_metrics"] = how
        if M.any():
            core = (alpha >= 0.8) & M
            if core.sum() < 10:
                core = M
            rec["color_hex"] = _hex(np.median(stS[core], axis=0))
            m8 = M.astype(np.uint8)
            near_ = cv2.dilate(m8, np.ones((max(3, int(0.06 * h)) | 1,) * 2, np.uint8)).astype(bool)
            ring = cv2.dilate(m8, np.ones((max(5, int(0.25 * h)) | 1,) * 2, np.uint8)).astype(bool) & ~near_
            rec["bg_hex"] = _hex(np.median(stS[ring], axis=0)) if ring.any() else None
        else:
            rec["color_hex"] = rec["bg_hex"] = None

        # font: each word is matched on its own (layouts often space words with
        # a gap rather than a space glyph, and lines can mix faces); the line's
        # ranking is the length-weighted mean of its words' scores
        A = alpha
        units = []
        if spans and inks and len(spans) == len(words) and len(words) >= 2 and len(ys):
            # each word gets the glyph components whose centre falls in its
            # span, so italic tails that cross the cut stay with their word
            num, lab, st_, cen = cv2.connectedComponentsWithStats(M.astype(np.uint8), 8)
            for name, (s_, t_) in zip(words, spans):
                if len(re.sub(r"[^A-Za-z0-9]", "", name)) < 2:
                    continue
                ids = [c for c in range(1, num) if s_ <= cen[c][0] < t_]
                if not ids:
                    continue
                wm = np.isin(lab, ids).astype(np.uint8)
                wm = cv2.dilate(wm, np.ones((3, 3), np.uint8)).astype(bool)
                cx = np.where(wm.any(axis=0))[0]
                units.append((name, (A * wm)[:, cx[0]:cx[-1] + 1]))
        if not units and len(ys):
            units = [(it["text"], A)]
        per_word = [(name, match_font(bank, a, name, top=None)) for name, a in units]
        fonts = _aggregate(per_word)
        rec["fonts"] = [{"name": f_["name"], "file": f_["file"], "score": r(f_["score"], 3), "size_px": r(f_["size_px"], 1),
                         "tracking_em": r(f_["tracking_em"], 3)} for f_ in fonts]
        rec["font_confident"] = bool(fonts and fonts[0]["score"] >= CONFIDENT)
        if len(fonts) > 1:
            rec["font_margin"] = r(fonts[0]["score"] - fonts[1]["score"], 3)
        word_fonts = []
        line_face = fonts[0]["name"] if fonts else None
        if len(per_word) >= 2:
            for name, res in per_word:
                dd = _dedup(res, 2)
                if dd:
                    lf = next((x["score"] for x in res if x["name"] == line_face), 0.0)
                    word_fonts.append({"word": name, "name": dd[0]["name"], "score": r(dd[0]["score"], 3),
                                       "size_px": r(dd[0]["size_px"], 1), "tracking_em": r(dd[0]["tracking_em"], 3),
                                       "runner_up": dd[1]["name"] if len(dd) > 1 else None,
                                       "runner_up_score": r(dd[1]["score"], 3) if len(dd) > 1 else None,
                                       "line_face_score": r(lf, 3),
                                       "confident": bool(dd[0]["score"] >= CONFIDENT),
                                       # a word only counts as set in another face when it is long
                                       # enough to tell and clearly beats the line's face
                                       "differs": bool(dd[0]["name"] != line_face and dd[0]["score"] >= CONFIDENT
                                                       and len(re.sub(r"[^A-Za-z0-9]", "", name)) >= 3
                                                       and dd[0]["score"] - lf >= 0.05)})
        if word_fonts:
            rec["word_fonts"] = word_fonts
            rec["mixed_fonts"] = any(w["differs"] for w in word_fonts)
            if rec["mixed_fonts"]:
                # the line is set in several faces: list each face the words
                # matched confidently, heaviest first, then the line ranking
                acc = {}
                for w, (name, res) in zip(word_fonts, [pw for pw in per_word if _dedup(pw[1], 1)]):
                    face = w["name"] if w["differs"] else line_face
                    if not w["differs"] and not w["confident"] and w["line_face_score"] < CONFIDENT - 0.1:
                        continue   # can't tell what this word is set in
                    e_ = next((x for x in res if x["name"] == face), None)
                    if e_ is None:
                        continue
                    a = acc.setdefault(face, {"n": 0, "s": [], "sz": [], "tr": [], "words": []})
                    a["n"] += len(name); a["s"].append(e_["score"]); a["sz"].append(e_["size_px"])
                    a["tr"].append(e_["tracking_em"]); a["words"].append(name)
                files = {f_["name"]: f_["file"] for _, res in per_word for f_ in res}
                lead = [{"name": nm, "file": files.get(nm), "score": r(float(np.average(a["s"], weights=[max(1, len(w)) for w in a["words"]])), 3), "size_px": r(float(np.median(a["sz"])), 1),
                         "tracking_em": r(float(np.mean(a["tr"])), 3), "words": a["words"]}
                        for nm, a in sorted(acc.items(), key=lambda kv: -kv[1]["n"])]
                rec["fonts"] = (lead + [f_ for f_ in rec["fonts"] if f_["name"] not in acc])[:max(3, len(lead))]
                rec["font_confident"] = all(f_["score"] >= CONFIDENT - 0.05 for f_ in lead)
                rec["font_margin"] = None
        # size estimate: the matched face's implied size (for a mixed line, the
        # face most of the line is set in), else glyph metrics
        size = None
        if rec["font_confident"]:
            size = rec["fonts"][0]["size_px"]
            rec["font_size_from"] = "font match"
        elif cap:
            size = cap / 0.70
            rec["font_size_from"] = "cap height / 0.70"
        elif xh:
            size = xh / 0.50
            rec["font_size_from"] = "x-height / 0.50"
        else:
            size = ink_box[3] / 0.72
            rec["font_size_from"] = "ink height / 0.72"
        rec["font_size_est_px"] = r(size, 1)
        if rec["font_confident"]:
            rec["letter_spacing_em"] = rec["fonts"][0]["tracking_em"]
        rec["reveal"] = _clean(reveal)
        rec["exit"] = _clean(exit_)
        out_items.append(rec)
        # crop for the sheet
        img = frames.get(S_abs)
        cb = _pad(ink_box, 0.35 * h + 4, 0.35 * h + 4, W, H)
        crops.append((rec, img[cb[1]:cb[1] + cb[3], cb[0]:cb[0] + cb[2]].copy()))
        top = rec["fonts"][0]["name"] if rec["fonts"] else "-"
        log(f"  {iid} [{rec['first']}-{rec['last']}] {rec['reveal']['style']}/{rec['exit']['style']} "
            f"{top}{'' if rec['font_confident'] else '?'} {rec['font_size_est_px']}px  {it['text'][:40]!r}")

    # blocks: stacked lines on screen together -> line-by-line or together
    _blocks(out_items, fps)

    styles = Counter(i["reveal"]["style"] for i in out_items)
    fonts_c = Counter()
    for i in out_items:
        if i.get("mixed_fonts") and i["font_confident"]:
            for f_ in i["fonts"]:
                if f_.get("words"):
                    fonts_c[f_["name"]] += 1
        elif i["font_confident"]:
            fonts_c[i["fonts"][0]["name"]] += 1
        else:
            fonts_c["no confident match"] += 1
    seconds = time.time() - t_start
    data = {"sample_every": k, "items": out_items,
            "summary": {"items": len(out_items), "styles": dict(styles), "exit_styles": dict(Counter(i["exit"]["style"] for i in out_items)),
                        "fonts": dict(fonts_c), "seconds": r(seconds, 1), "ocr_calls": ocr.calls,
                        "ocr_seconds": r(ocr.seconds, 1), "ocr_ms_per_call": r(1000 * ocr.seconds / max(1, ocr.calls), 1),
                        "font_candidates": len(bank.faces), "confident_score": CONFIDENT,
                        "notes": ["font names and reveal/exit styles are judgements; timings, sizes and colours are measured",
                                  "reveal start = last frame with no ink (progress 0); exit end = first frame with no ink",
                                  "travel_px with edge_extrapolated=true is the position at zero opacity, from the opacity-coupled fit"]}}
    if not save:
        return data
    e.save("text", data)
    _sheet(e, crops)
    log(f"  {len(out_items)} items, {ocr.calls} OCR calls ({ocr.seconds:.0f}s), {seconds:.0f}s total")


def _clean(t):
    out = {}
    for kk, v in t.items():
        if isinstance(v, (float, np.floating)):
            out[kk] = r(v, 3)
        elif isinstance(v, (np.integer,)):
            out[kk] = int(v)
        else:
            out[kk] = v
    return out


def _blocks(items, fps):
    n = len(items)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i], items[j]
            if min(a["last"], b["last"]) - max(a["first"], b["first"]) < fps * 0.3:
                continue
            ax, ay, aw, ah = a["ocr_bbox"]
            bx, by, bw, bh = b["ocr_bbox"]
            hmax = max(ah, bh)
            gap = max(by - (ay + ah), ay - (by + bh))
            hov = min(ax + aw, bx + bw) - max(ax, bx)
            if gap < 0.9 * hmax and hov > 0.3 * min(aw, bw) and 0.6 < ah / max(1e-6, bh) < 1.67:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    b = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        b += 1
        g.sort(key=lambda i: items[i]["ocr_bbox"][1])
        starts = [items[i]["reveal"].get("start") for i in g]
        ok = [s for s in starts if s is not None]
        style = "line-by-line" if len(ok) >= 2 and max(ok) - min(ok) >= 3 else "together"
        for i in g:
            items[i]["block"] = f"b{b:02d}"
            items[i]["block_style"] = style
            items[i]["block_line_starts"] = ok


def _sheet(e, crops):
    from PIL import Image, ImageDraw, ImageFont
    if not crops:
        return
    cw, ch, cols = 420, 190, 4
    rows = (len(crops) + cols - 1) // cols
    sheet = Image.new("RGB", (cw * cols, ch * rows), (24, 24, 24))
    dr = ImageDraw.Draw(sheet)
    try:
        fnt = ImageFont.load_default(size=13)
    except Exception:
        fnt = ImageFont.load_default()
    for i, (rec, crop) in enumerate(crops):
        x, y = (i % cols) * cw, (i // cols) * ch
        if crop.size:
            im = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            im.thumbnail((cw - 12, ch - 62))
            sheet.paste(im, (x + 6, y + 6))
        top = rec["fonts"][0] if rec["fonts"] else None
        fl = f"{top['name']} {top['score']:.2f}" + ("" if rec["font_confident"] else " (no confident match)") if top else "no font"
        lines = [f"{rec['id']}  {rec['text'][:44]}",
                 f"{rec['reveal']['style']} @ {rec['reveal'].get('start')}  /  {rec['exit']['style']} @ {rec['exit'].get('start')}  ~{rec['font_size_est_px']}px",
                 fl[:56]]
        for j, ln in enumerate(lines):
            dr.text((x + 6, y + ch - 56 + j * 17), ln, fill=(235, 235, 235) if j == 0 else (170, 170, 170), font=fnt)
    p = os.path.join(e.sheets, "text.png")
    sheet.save(p)
    log("  wrote sheets/text.png")
