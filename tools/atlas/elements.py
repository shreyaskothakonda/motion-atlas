"""elements: per-shot element tracks with SAM 2, their motion curves and eases.

Per shot:
  1. SAM 2's automatic mask generator on the shot's key (settled) frame picks
     the elements: top-level masks between ~0.15% and ~50% of the frame,
     at most MAX_ELEMENTS of them.
  2. The SAM 2 video predictor carries those masks forward and backward
     through the shot (frames read lazily from a temp folder of symlinks, so
     a long shot never sits in memory as 1024x1024 float tensors).
  3. Each frame gives visibility, bbox, centroid, scale (sqrt area ratio and
     bbox w/h ratios), rotation for clearly elongated shapes, and an
     approximate opacity (the key-frame look of the element, warped to where
     it is now, regressed against the current frame over the shot's
     background colour).
  4. Every property is split into moves (ease.find_moves), the move ends are
     tightened to where the value leaves / reaches its holds, and each move is
     fitted (ease.fit).
  5. Moves that repeat across elements with a constant start offset are
     reported as staggers.

Writes audit/elements.json and sheets/elements.png.

Env:
  ATLAS_ELEMENTS_STRIDE  analyse every Nth frame (default 1)
  ATLAS_SAM2_MODEL       HF id (default facebook/sam2.1-hiera-small)
"""
from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import time
from collections import Counter, OrderedDict

import numpy as np

from .core import log, r, torch_device
from . import ease

MODEL_ID = os.environ.get("ATLAS_SAM2_MODEL", "facebook/sam2.1-hiera-small")
STRIDE = max(1, int(os.environ.get("ATLAS_ELEMENTS_STRIDE", "1")))
SAM_SIZE = int(os.environ.get("ATLAS_SAM2_SIZE", "384"))  # tracker input (1024 native)
AMG_SIZE = int(os.environ.get("ATLAS_SAM2_AMG_SIZE", "768"))  # mask generator input
FP16 = os.environ.get("ATLAS_SAM2_FP16", "1") == "1"

MAX_ELEMENTS = 12
MAX_AREA = 0.50        # bigger than this = background
MIN_AREA = 0.0015      # smaller than this = specks
CONTAINED = 0.80       # share of a mask inside a bigger kept mask -> it's a child
MIN_CHANGE = {"x": 6.0, "y": 6.0, "scale": 0.03, "opacity": 0.12, "rotation": 3.0}
ROT_MIN_ELONGATION = 2.0   # principal-axis ratio needed before rotation is trusted
PRUNE_KEEP = int(os.environ.get("ATLAS_SAM2_MEMORY", "3"))  # recent memory frames kept (SAM 2 uses up to 6 + the key)
OPACITY_NOTE = ("approximate: the element's key-frame pixels are warped to its current "
                "centroid/scale and regressed against the current frame relative to the "
                "shot's background colour (1 = as on the key frame). Blur, colour changes "
                "and overlapping elements bias it; held at the last tracked position "
                "while SAM reports the element missing.")


# ---------------------------------------------------------------- shots ----
def load_shots(e):
    """Shots from audit/shots.json, else split where the frame diff spikes."""
    if e.has("shots"):
        data = e.load("shots")
        if isinstance(data, dict) and data.get("shots") and "error" not in data:
            out = []
            for i, s in enumerate(data["shots"]):
                a, b = int(s["start"]), int(s["end"])
                k = s.get("key")
                k = int(k) if k is not None else _key_frame(e.diff(), a, b)
                out.append({"index": int(s.get("index", i)), "start": a, "end": b, "key": min(max(k, a), b)})
            return out, "shots.json"
    d = e.diff()
    cuts = [i for i in range(1, len(d) - 1) if d[i] > 12 and d[i - 1] < d[i] and d[i + 1] < d[i]]
    bounds = [0] + cuts + [e.n]
    out = []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1] - 1
        if b < a:
            continue
        out.append({"index": len(out), "start": a, "end": b, "key": _key_frame(d, a, b)})
    return out, "fallback (diff spikes > 12)"


def _key_frame(d, a, b):
    lo = a + int(0.4 * (b - a + 1))
    lo = min(lo, b)
    seg = d[lo:b + 1].copy()
    if lo == a and len(seg) > 1:
        seg[0] = np.inf  # d[a] is the cut itself
    return int(lo + int(np.argmin(seg)))


# ---------------------------------------------------------------- model ----
_MODEL = {}


def _predictor():
    if "video" not in _MODEL:
        import torch
        from sam2.build_sam import build_sam2_video_predictor_hf
        dev = torch_device()
        log(f"  loading {MODEL_ID} on {dev} at {SAM_SIZE}px")
        # the legacy predictor runs all objects as one batch (the 1.1 one loops
        # per object); a smaller input keeps memory attention affordable on MPS,
        # which has no fused attention kernels
        _MODEL["video"] = build_sam2_video_predictor_hf(MODEL_ID, device=dev, hydra_overrides_extra=[
            "++model._target_=sam2.sam2_video_predictor_legacy.SAM2VideoPredictor",
            f"++model.image_size={SAM_SIZE}"])
        _MODEL["device"] = dev
    return _MODEL["video"]


def _amg_model():
    """Separate image model for the mask generator: picking elements wants
    more resolution than tracking them does."""
    if "image" not in _MODEL:
        from sam2.build_sam import build_sam2_hf
        _MODEL["image"] = build_sam2_hf(MODEL_ID, device=torch_device(),
                                        hydra_overrides_extra=[f"++model.image_size={AMG_SIZE}"])
    return _MODEL["image"]


class _LazyFrames:
    """Stands in for SAM 2's preloaded frame tensor: decodes on demand."""

    def __init__(self, paths, image_size):
        import torch
        self.paths = paths
        self.size = image_size
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import cv2
        import torch
        if i in self.cache:
            return self.cache[i]
        im = cv2.imread(self.paths[i], cv2.IMREAD_COLOR)
        im = cv2.cvtColor(cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(im).permute(2, 0, 1).float().div_(255.0)
        t = (t - self.mean) / self.std
        self.cache[i] = t
        while len(self.cache) > 2:
            self.cache.popitem(last=False)
        return t


@contextlib.contextmanager
def _lazy_loading(frame_paths, wh):
    import sam2.sam2_video_predictor as svp
    import sam2.sam2_video_predictor_legacy as svl
    origs = (svp.load_video_frames, svl.load_video_frames)
    tq = (svp.tqdm, svl.tqdm)
    svp.tqdm = svl.tqdm = lambda it, *a, **k: it  # we log our own progress

    def loader(video_path, image_size, offload_video_to_cpu, async_loading_frames=False, compute_device=None, **kw):
        return _LazyFrames(frame_paths, image_size), wh[1], wh[0]

    svp.load_video_frames = svl.load_video_frames = loader
    try:
        yield
    finally:
        svp.load_video_frames, svl.load_video_frames = origs
        svp.tqdm, svl.tqdm = tq


# ------------------------------------------------------- element picking ----
AMG_WIDTH = 640       # the mask generator runs on a downscaled key frame (SAM
AMG_POINTS = 20       # resizes to 1024 anyway; its post-processing is what costs)


def pick_elements(model, rgb):
    import cv2
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    H, W = rgb.shape[:2]
    sw = AMG_WIDTH
    sh = int(round(H * sw / W))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    amg = SAM2AutomaticMaskGenerator(model, points_per_side=AMG_POINTS, points_per_batch=100,
                                     pred_iou_thresh=0.75, stability_score_thresh=0.88,
                                     box_nms_thresh=0.7, multimask_output=True)
    s_ = model.image_size  # SAM2ImagePredictor hard-codes the 1024 feature sizes
    amg.predictor._bb_feat_sizes = [(s_ // 4, s_ // 4), (s_ // 8, s_ // 8), (s_ // 16, s_ // 16)]
    with torch.inference_mode():
        masks = amg.generate(small)
    tot = float(sh * sw)
    cands = []
    for m in masks:
        a = m["area"] / tot
        if a < MIN_AREA or a > MAX_AREA:
            continue
        x, y, w, h = m["bbox"]
        if w > 0.92 * sw and h > 0.92 * sh:  # background with holes
            continue
        cands.append(m)
    cands.sort(key=lambda m: -m["area"])
    segs = [m["segmentation"] for m in cands]
    # a mask that is just two or more siblings glued together is a group, not an element
    groups = set()
    for i, m in enumerate(cands):
        kids = [j for j in range(i + 1, len(cands)) if cands[j]["area"] < 0.9 * m["area"]
                and np.logical_and(segs[j], segs[i]).sum() > CONTAINED * cands[j]["area"]]
        if len(kids) >= 2:
            u = np.zeros_like(segs[i])
            for j in kids:
                u |= segs[j]
            if np.logical_and(u, segs[i]).sum() > 0.85 * m["area"]:
                groups.add(i)
    kept, union = [], np.zeros((sh, sw), bool)
    for i, m in enumerate(cands):
        if i in groups:
            continue
        seg = segs[i]
        if np.logical_and(seg, union).sum() > CONTAINED * m["area"]:
            continue  # child of (or covered by) something already kept
        kept.append(m)
        union |= seg
    for m in kept:
        seg = cv2.resize(m["segmentation"].astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_LINEAR) > 127
        ys, xs = np.nonzero(seg)
        m["segmentation"] = seg
        m["area"] = int(len(xs))
        m["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)] if len(xs) else [0, 0, 0, 0]
    kept = [m for m in kept if m["area"] >= 20]
    # cap by area weighted by quality
    kept.sort(key=lambda m: -(np.sqrt(m["area"]) * m["stability_score"] * m["predicted_iou"]))
    kept = kept[:MAX_ELEMENTS]
    kept.sort(key=lambda m: (m["bbox"][1] // 40, m["bbox"][0]))  # reading order for ids
    return kept, len(masks)


# ------------------------------------------------------------ tracking -----
def track_shot(pred, e, shot, elems, stride):
    """Propagate the key masks through the shot. Returns per-element arrays
    indexed by the sampled frames, plus the sampled frame numbers."""
    import torch
    a, b, key = shot["start"], shot["end"], shot["key"]
    frames = sorted(set(range(a, b + 1, stride)) | {key, b})
    ki = frames.index(key)
    W, H = e.size
    tmp = tempfile.mkdtemp(prefix="atlas_sam2_")
    try:
        paths = []
        for i, f in enumerate(frames):
            p = os.path.join(tmp, f"{i:05d}.jpg")
            os.symlink(e.frame_path(f), p)
            paths.append(p)
        n, k = len(frames), len(elems)
        area = np.zeros((n, k), np.float64)
        cx = np.full((n, k), np.nan)
        cy = np.full((n, k), np.nan)
        bb = np.full((n, k, 4), np.nan)
        rot = np.full((n, k), np.nan)
        elong = np.full((n, k), np.nan)
        dev = pred.device
        # stats on every 2nd pixel: plenty for centroids, a quarter of the memory
        ys = torch.arange(0, H, 2, device=dev, dtype=torch.float32)
        xs = torch.arange(0, W, 2, device=dev, dtype=torch.float32)
        Hs = len(ys)

        def consume(idx, masks):
            m = (masks[:, 0, ::2, ::2] > 0.0).float()  # (k, H/2, W/2)
            ar = m.sum(dim=(1, 2))
            col = m.sum(dim=1)  # (k, W)
            row = m.sum(dim=2)  # (k, H)
            sx = (col * xs).sum(1)
            sy = (row * ys).sum(1)
            sxx = (col * xs * xs).sum(1)
            syy = (row * ys * ys).sum(1)
            sxy = ((m * ys.view(1, Hs, 1)).sum(1) * xs).sum(1)
            colany = col > 0
            rowany = row > 0
            x0 = torch.where(colany, xs, torch.full_like(xs, 1e9)).min(1).values
            x1 = torch.where(colany, xs, torch.full_like(xs, -1)).max(1).values
            y0 = torch.where(rowany, ys, torch.full_like(ys, 1e9)).min(1).values
            y1 = torch.where(rowany, ys, torch.full_like(ys, -1)).max(1).values
            vals = torch.stack([ar, sx, sy, sxx, syy, sxy, x0, x1, y0, y1], 1).cpu().numpy().astype(np.float64)
            for j in range(k):
                A, SX, SY, SXX, SYY, SXY, X0, X1, Y0, Y1 = vals[j]
                area[idx, j] = 4.0 * A
                if A < 5:
                    continue
                mx, my = SX / A, SY / A
                cx[idx, j], cy[idx, j] = mx + 0.5, my + 0.5
                bb[idx, j] = [X0, Y0, X1 - X0 + 2, Y1 - Y0 + 2]
                mu20, mu02, mu11 = SXX / A - mx * mx, SYY / A - my * my, SXY / A - mx * my
                ang = 0.5 * np.degrees(np.arctan2(2 * mu11, mu20 - mu02))
                tr, det = mu20 + mu02, mu20 * mu02 - mu11 * mu11
                disc = np.sqrt(max(tr * tr / 4 - det, 0))
                l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-6)
                rot[idx, j] = ang
                elong[idx, j] = np.sqrt(l1 / l2)

        def prune(state, cur, reverse):
            # memory attention cost grows with every remembered frame; keep the
            # key (conditioning) frame plus the few most recent ones
            dicts = list(state["output_dict_per_obj"].values())
            if "output_dict" in state:
                dicts.append(state["output_dict"])
            for od in dicts:
                nc = od["non_cond_frame_outputs"]
                for t in [t for t in nc if (t < cur - PRUNE_KEEP if not reverse else t > cur + PRUNE_KEEP)]:
                    del nc[t]

        amp = (torch.autocast(device_type=dev.type, dtype=torch.float16)
               if FP16 and dev.type in ("mps", "cuda") else contextlib.nullcontext())
        with _lazy_loading(paths, (W, H)), torch.inference_mode(), amp:
            state = pred.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=False)
            for j, m in enumerate(elems):
                pred.add_new_mask(state, frame_idx=ki, obj_id=j, mask=m["segmentation"])
            for reverse in (False, True):
                if reverse and ki == 0:
                    continue
                done = 0
                tp = time.time()
                for idx, _ids, masks in pred.propagate_in_video(state, start_frame_idx=ki, reverse=reverse):
                    consume(idx, masks)
                    prune(state, idx, reverse)
                    done += 1
                    if done % 100 == 0:
                        log(f"    {'back' if reverse else 'fwd '} {done} frames, {(time.time() - tp) / done:.2f}s/frame")
            pred.reset_state(state)
            del state
        if dev.type == "mps":
            torch.mps.empty_cache()
        return frames, {"area": area, "cx": cx, "cy": cy, "bbox": bb, "rot": rot, "elong": elong}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------- opacity -----
def _background(img, masks):
    """Shot background colour: median of key-frame pixels outside every element."""
    occ = np.zeros(img.shape[:2], bool)
    for m in masks:
        occ |= m
    px = img[~occ]
    if len(px) < 100:
        px = img.reshape(-1, 3)
    return np.median(px.reshape(-1, 3), axis=0).astype(np.float32)


def measure_opacity(e, frames, key_img, elems, tr, scale, bg):
    """Approximate per-frame opacity for every element (half resolution)."""
    import cv2
    H2, W2 = key_img.shape[0] // 2, key_img.shape[1] // 2
    key_s = cv2.resize(key_img, (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)
    k = len(elems)
    out = np.full((len(frames), k), np.nan)
    prep = []
    for j, m in enumerate(elems):
        ms = cv2.resize(m["segmentation"].astype(np.uint8), (W2, H2), interpolation=cv2.INTER_NEAREST)
        ms = cv2.erode(ms, np.ones((3, 3), np.uint8)) > 0
        x, y, w, h = [int(v) // 2 for v in m["bbox"]]
        x0, y0 = max(x - 2, 0), max(y - 2, 0)
        x1, y1 = min(x + w + 3, W2), min(y + h + 3, H2)
        sub = ms[y0:y1, x0:x1]
        kd = key_s[y0:y1, x0:x1] - bg
        strong = sub & (np.linalg.norm(kd, axis=2) > 25)
        if strong.sum() < 30:
            strong = sub & (np.linalg.norm(kd, axis=2) > 8)
        den = float((kd[strong] ** 2).sum())
        prep.append((x0, y0, x1 - x0, y1 - y0, strong, kd, den))
    # hold position/scale through gaps so fades keep being measured
    hx = _hold(tr["cx"]) / 2.0
    hy = _hold(tr["cy"]) / 2.0
    hs = _hold(scale)
    for i, f in enumerate(frames):
        img = cv2.imread(e.frame_path(f), cv2.IMREAD_REDUCED_COLOR_2).astype(np.float32)
        for j, m in enumerate(elems):
            x0, y0, w, h, strong, kd, den = prep[j]
            if den <= 0 or np.isnan(hx[i, j]):
                continue
            c0x, c0y = m["_c"][0] / 2.0, m["_c"][1] / 2.0
            s = hs[i, j] if np.isfinite(hs[i, j]) and hs[i, j] > 0.05 else 1.0
            # key coords (x, y) -> current coords: s * (p - c0) + c ; crop offset folded in
            A = np.array([[s, 0, hx[i, j] - s * c0x + s * x0],
                          [0, s, hy[i, j] - s * c0y + s * y0]], np.float32)
            patch = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=[float(v) for v in bg])
            cd = patch - bg
            out[i, j] = float((cd[strong] * kd[strong]).sum()) / den
    return np.clip(out, -0.2, 3.0)  # > 1 when the key frame itself is faded or dimmed


def _hold(a):
    """Fill NaNs with the nearest earlier value, then the nearest later one."""
    a = np.array(a, float)
    out = a.copy()
    for j in range(a.shape[1]):
        col = out[:, j]
        good = np.where(~np.isnan(col))[0]
        if not len(good):
            continue
        idx = np.arange(len(col))
        prev = np.maximum.accumulate(np.where(~np.isnan(col), idx, -1))
        col2 = np.where(prev >= 0, col[np.maximum(prev, 0)], col[good[0]])
        out[:, j] = col2
    return out


# --------------------------------------------------------------- moves -----
def _noise(v, min_change):
    """Per-sample jitter: robust spread of the steps in the still parts."""
    d = np.abs(np.diff(v))
    d = d[np.isfinite(d)]
    if not len(d):
        return min_change * 0.05
    q = float(np.percentile(d, 40))
    return max(3.0 * q, min_change * 0.04)


def _tighten(v, s, e, lo, hi, band):
    """Move the bounds of a detected move to the last held sample before it
    starts changing and the first sample where it has settled. `lo`/`hi`
    limit how far (indices) we may look."""
    def hold_val(a, b):
        seg = v[a:b + 1]
        seg = seg[np.isfinite(seg)]
        return float(np.median(seg)) if len(seg) else np.nan

    # hold levels: the samples furthest from the move inside the quiet gap
    # (an ease-out tail is still creeping right after the detected end)
    a0 = max(lo, s - 15)
    pre = hold_val(a0, min(a0 + 4, s))
    b1 = min(hi, e + 15)
    post = hold_val(max(b1 - 4, e), b1)
    if np.isnan(pre) or np.isnan(post):
        return s, e
    ns = s
    # walk start backward while still within band of the pre-hold
    while ns - 1 >= lo and np.isfinite(v[ns - 1]) and abs(v[ns] - pre) > band:
        ns -= 1
    # walk start forward if the first samples are still at the hold
    while ns + 1 < e and np.isfinite(v[ns + 1]) and abs(v[ns + 1] - pre) <= band:
        ns += 1
    ne = e
    while ne + 1 <= hi and np.isfinite(v[ne + 1]) and abs(v[ne] - post) > band:
        ne += 1
    while ne - 1 > ns and np.isfinite(v[ne - 1]) and abs(v[ne - 1] - post) <= band:
        ne -= 1
    return ns, ne


def element_moves(frames, series, fps):
    """series: {prop: array over sampled frames}. Returns list of move dicts."""
    out = []
    fr = np.asarray(frames)
    for prop, v in series.items():
        v = np.asarray(v, float)
        if np.isfinite(v).sum() < 4:
            continue
        mc = MIN_CHANGE[prop]
        nz = _noise(v, mc)
        raw = ease.find_moves(v, mc, noise=nz)
        bounds = [(s, e) for s, e in raw]
        for i, (s, e) in enumerate(bounds):
            lo = bounds[i - 1][1] if i else 0
            hi = bounds[i + 1][0] if i + 1 < len(bounds) else len(v) - 1
            seg = v[s:e + 1]
            amp = np.nanmax(seg) - np.nanmin(seg)
            # settle band: measurement jitter, not a share of the move (1% of a
            # 800 px move is 8 px, which cuts an ease-in-out's tails short)
            band = max(nz, 0.002 * amp, mc * 0.05)
            s2, e2 = _tighten(v, s, e, lo, hi, band)
            if e2 - s2 < 2:
                continue
            vv = v[s2:e2 + 1]
            ok = np.isfinite(vv)
            if ok.sum() < 3:
                continue
            v0, v1 = vv[ok][0], vv[ok][-1]
            if abs(v1 - v0) < mc:
                continue  # a wiggle that ends where it began is jitter, not a move
            y = (vv[ok] - v0) / (v1 - v0)
            # the spring fit is the slow part; only a curve that overshoots needs it
            spring = bool(y.max() > 1.02 or y.min() < -0.02)
            res = ease.fit(fr[s2:e2 + 1], vv, fps, want_spring=spring)
            if not res:
                continue
            res.pop("samples", None)
            mv = {"property": prop}
            mv.update(res)
            mv["describe"] = ease.describe(res)
            mv["confidence"] = "high" if res["bezier_rms"] < 0.05 else "medium" if res["bezier_rms"] < 0.12 else "low"
            out.append(mv)
    out.sort(key=lambda m: (m["start"], m["property"]))
    return out


# ------------------------------------------------------------ staggers -----
def find_staggers(elements):
    moves = []
    for el in elements:
        for m in el["moves"]:
            sign = 1 if m["to"] >= m["from"] else -1
            moves.append((m["property"], sign, m["start"], m["frames"], el["id"]))
    out = []
    groups = {}
    for p, sg, st, du, eid in moves:
        groups.setdefault((p, sg), []).append((st, du, eid))
    for (p, sg), items in groups.items():
        items.sort()
        used = set()
        for i in range(len(items)):
            if i in used:
                continue
            chain = [i]
            for j in range(i + 1, len(items)):
                if items[j][2] in {items[c][2] for c in chain}:
                    continue
                st, du, _ = items[j]
                st0, du0, _ = items[chain[0]]
                if abs(du - du0) > max(3, 0.3 * du0):
                    continue
                gap = st - items[chain[-1]][0]
                if gap < 2:
                    continue
                if len(chain) >= 2:
                    ref = (items[chain[-1]][0] - items[chain[0]][0]) / (len(chain) - 1)
                    if abs(gap - ref) > max(2.0, 0.15 * ref):
                        if gap > ref * 1.5:
                            break
                        continue
                elif gap > 60:
                    break
                chain.append(j)
            if len(chain) >= 3:
                starts = [items[c][0] for c in chain]
                diffs = np.diff(starts)
                interval = (starts[-1] - starts[0]) / (len(starts) - 1)
                dur = float(np.median([items[c][1] for c in chain]))
                # rigid moves (camera-like) start within a few frames of each
                # other by measurement jitter alone; that is not a stagger
                if interval < max(3.0, 0.2 * dur) or diffs.max() - diffs.min() > max(2.0, 0.2 * interval):
                    continue
                used.update(chain)
                out.append({"elements": [items[c][2] for c in chain], "property": p,
                            "direction": "+" if sg > 0 else "-",
                            "interval_frames": r(float((starts[-1] - starts[0]) / (len(starts) - 1)), 2),
                            "interval_spread": r(float(diffs.max() - diffs.min()), 1),
                            "duration_frames": r(float(np.median([items[c][1] for c in chain])), 1),
                            "first_start": int(starts[0]), "count": len(chain)})
    out.sort(key=lambda s: (-s["count"], s["first_start"]))
    return out


# ---------------------------------------------------------- contact sheet --
def contact_sheet(e, shots_out, key_imgs, elem_masks):
    import cv2
    tw = 640
    tiles = []
    pal = [(66, 135, 245), (245, 66, 66), (66, 245, 135), (245, 200, 66), (200, 66, 245), (66, 230, 245),
           (245, 120, 200), (150, 245, 66), (245, 150, 66), (120, 120, 255), (255, 255, 120), (180, 180, 180)]
    for so in shots_out:
        img = key_imgs[so["shot"]]
        h, w = img.shape[:2]
        sc = tw / w
        th = int(round(h * sc))
        t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        for j, (el, m) in enumerate(zip(so["elements"], elem_masks[so["shot"]])):
            col = pal[j % len(pal)]
            mm = cv2.resize(m.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(t, cs, -1, col, 2)
            x, y = int(el["bbox_key"][0] * sc), int(el["bbox_key"][1] * sc)
            lab = el["id"] + ("*" if el["moves"] else "")
            (lw, lh), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ty = max(y, lh + 4)
            cv2.rectangle(t, (x, ty - lh - 4), (x + lw + 4, ty), col, -1)
            cv2.putText(t, lab, (x + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        bar = np.full((26, tw, 3), 24, np.uint8)
        cv2.putText(bar, f"shot {so['shot']}  {so['start']}-{so['end']}  key {so['key']}  ({len(so['elements'])} elements)",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, t]))
    if not tiles:
        return
    cols = 3
    th = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((th - t.shape[0], tw, 3), np.uint8)]) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    foot = np.full((24, sheet.shape[1], 3), 24, np.uint8)
    cv2.putText(foot, "* = element has at least one move", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    p = os.path.join(e.sheets, "elements.png")
    cv2.imwrite(p, np.vstack([sheet, foot]))
    log("  wrote sheets/elements.png")


# ------------------------------------------------------------------ run ----
def _hex(bgr):
    b, g, rr = [int(round(float(v))) for v in bgr]
    return "#{:02x}{:02x}{:02x}".format(rr, g, b)


def _rl(a, n):
    return [r(v, n) for v in a]


def run(e):
    import cv2
    t0 = time.time()
    shots, src = load_shots(e)
    stride = STRIDE
    log(f"  {len(shots)} shots from {src}; stride {stride}")
    pred = _predictor()
    fps = e.fps
    shots_out, key_imgs, elem_masks = [], {}, {}
    n_el = n_mv = 0
    named = Counter()
    durs = []
    for sh in shots:
        si = sh["index"]
        ts = time.time()
        key_bgr = e.frame(sh["key"])
        rgb = cv2.cvtColor(key_bgr, cv2.COLOR_BGR2RGB)
        elems, n_raw = pick_elements(_amg_model(), rgb)
        key_imgs[si] = key_bgr
        elem_masks[si] = [m["segmentation"] for m in elems]
        so = {"shot": si, "start": sh["start"], "end": sh["end"], "key": sh["key"], "elements": [], "staggers": []}
        if not elems:
            log(f"  shot {si} {sh['start']}-{sh['end']}: no elements ({n_raw} raw masks)")
            shots_out.append(so)
            continue
        H, W = rgb.shape[:2]
        for m in elems:
            ys, xs = np.nonzero(m["segmentation"])
            m["_c"] = (float(xs.mean()), float(ys.mean()))
            m["_a"] = float(len(xs))
        bg = _background(key_bgr, elem_masks[si])
        frames, tr = track_shot(pred, e, sh, elems, stride)
        ki = frames.index(sh["key"])
        key_area = np.array([m["_a"] for m in elems])
        vis = tr["area"] >= np.maximum(50.0, 0.02 * key_area)[None, :]
        for name in ("cx", "cy", "rot", "elong"):
            tr[name][~vis] = np.nan
        tr["bbox"][~vis] = np.nan
        scale = np.sqrt(tr["area"] / key_area[None, :])
        scale[~vis] = np.nan
        kb = tr["bbox"][ki]
        sw = tr["bbox"][:, :, 2] / np.where(kb[:, 2] > 0, kb[:, 2], np.nan)[None, :]
        sh_ = tr["bbox"][:, :, 3] / np.where(kb[:, 3] > 0, kb[:, 3], np.nan)[None, :]
        opac = measure_opacity(e, frames, key_bgr, elems, tr, scale, bg)
        tmid = time.time()
        els = []
        for j, m in enumerate(elems):
            eid = f"s{si}e{j}"
            x, y, w, h = [int(v) for v in m["bbox"]]
            seg = m["segmentation"]
            col = np.median(key_bgr[seg], axis=0)
            vj = vis[:, j]
            seen = np.where(vj)[0]
            series = {"x": tr["cx"][:, j], "y": tr["cy"][:, j], "scale": scale[:, j], "opacity": opac[:, j]}
            rot_ok = np.nanmedian(tr["elong"][:, j]) >= ROT_MIN_ELONGATION if np.isfinite(tr["elong"][:, j]).any() else False
            rel_rot = None
            if rot_ok:
                rr = tr["rot"][:, j] - tr["rot"][ki, j]
                rr = (rr + 90) % 180 - 90  # axis angle is defined mod 180
                rel_rot = rr
                series["rotation"] = rr
            moves = element_moves(frames, series, fps)
            el = {"id": eid, "bbox_key": [x, y, w, h], "area_pct": r(100 * m["_a"] / (H * W), 2),
                  "color_hex": _hex(col), "stability": r(m["stability_score"], 3),
                  "first_seen": int(frames[seen[0]]) if len(seen) else None,
                  "last_seen": int(frames[seen[-1]]) if len(seen) else None,
                  "rotation_measured": bool(rot_ok), "moves": moves}
            if moves:
                trk = {"frames": [int(f) for f in frames], "visible": [int(v) for v in vj],
                       "x": _rl(tr["cx"][:, j], 1), "y": _rl(tr["cy"][:, j], 1),
                       "scale": _rl(scale[:, j], 3), "sw": _rl(sw[:, j], 3), "sh": _rl(sh_[:, j], 3),
                       "opacity": _rl(opac[:, j], 3)}
                if rel_rot is not None:
                    trk["rotation"] = _rl(rel_rot, 2)
                el["track"] = trk
            els.append(el)
            n_mv += len(moves)
            for mv in moves:
                named[mv["named"][0]["name"]] += 1
                durs.append(mv["frames"])
        n_el += len(els)
        so["elements"] = els
        so["staggers"] = find_staggers(els)
        so["seconds"] = r(time.time() - ts, 1)
        shots_out.append(so)
        log(f"  shot {si} {sh['start']}-{sh['end']} key {sh['key']}: {len(els)} elements ({n_raw} raw), "
            f"{sum(len(x['moves']) for x in els)} moves, {len(so['staggers'])} staggers, "
            f"{time.time() - ts:.0f}s (moves {time.time() - tmid:.0f}s)")
    contact_sheet(e, shots_out, key_imgs, elem_masks)
    data = {"model": MODEL_ID, "stride": stride, "shots_source": src, "opacity_note": OPACITY_NOTE,
            "units": {"x": "px (centroid)", "y": "px (centroid)", "scale": "sqrt(area / key area)",
                      "sw": "bbox width / key bbox width", "sh": "bbox height / key bbox height (bbox per frame ~ centre x,y with bbox_key size times sw,sh)",
                      "opacity": "approximate, 1 = as on key frame", "rotation": "deg vs key frame (elongated shapes only)"},
            "shots": shots_out,
            "summary": {"elements": n_el, "moves": n_mv, "named_eases": dict(named.most_common()),
                        "median_move_frames": r(float(np.median(durs)), 1) if durs else None,
                        "seconds": r(time.time() - t0, 1)}}
    tag_camera_driven(e, data)
    e.save("elements", data)
    return data


CAM_PROP = {"x": "x", "y": "y", "scale": "scale", "sw": "scale", "sh": "scale", "rotation": "rotation"}


def tag_camera_driven(e, data):
    """In a shot where the camera moves, everything moves with it. Mark element
    moves that match a camera move (same property, start and end within 3
    frames) as camera_driven, and rebuild staggers without them. Consumers
    (report, sync, entry, index) skip camera-driven moves."""
    cam = e.load("camera", {})
    if cam.get("error") or not cam.get("shots"):
        return data
    by_shot = {c["shot"]: [m for m in c.get("moves", []) if not m.get("likely_element")] for c in cam["shots"]}
    tagged = 0
    for so in data["shots"]:
        cms = by_shot.get(so["shot"], [])
        for el in so["elements"]:
            for m in el["moves"]:
                m["camera_driven"] = False
                m.pop("camera_driven_by", None)
                m.pop("group_leader", None)
        # A camera move claims element moves only when two or more elements
        # share it; if just one matches, that element is what the tracker followed.
        for c in cms:
            hits = [m for el in so["elements"] for m in el["moves"]
                    if CAM_PROP.get(m["property"]) == c["property"] and abs(c["start"] - m["start"]) <= 3 and abs(c["end"] - m["end"]) <= 3]
            owner_of = {id(m): el for el in so["elements"] for m in el["moves"]}
            owners = {id(owner_of[id(m)]) for m in hits}
            if len(owners) >= 2:
                # Unless the tracked points cover most of the frame, this may be
                # a group (one layer) rather than the camera: keep the biggest
                # element's move as the group's representative.
                leader = None
                if (c.get("spread") or 0) < 0.5:
                    leader = max(hits, key=lambda m: owner_of[id(m)].get("area_pct", 0))
                    leader["group_leader"] = True
                for m in hits:
                    if m is leader or m.get("group_leader"):
                        continue
                    m["camera_driven"] = True
                    m["camera_driven_by"] = "camera"
                    tagged += 1
        # Consensus: when most elements move the same way at the same time, it's
        # the camera (or the whole layer), even where the camera tracker lost hold.
        tracked = [el for el in so["elements"] if el["moves"]]
        need = max(2, int(0.5 * len(tracked)))
        for el in tracked:
            for m in el["moves"]:
                if m.get("camera_driven") or m.get("group_leader"):
                    continue
                prop = CAM_PROP.get(m["property"], m["property"])
                sg = 1 if m["to"] >= m["from"] else -1
                same, partners = 0, []
                for other in tracked:
                    if other is el:
                        continue
                    for o in other["moves"]:
                        if CAM_PROP.get(o["property"], o["property"]) != prop or (1 if o["to"] >= o["from"] else -1) != sg:
                            continue
                        ov = min(m["end"], o["end"]) - max(m["start"], o["start"])
                        if ov >= 0.5 * min(m["frames"], o["frames"]):
                            same += 1
                            partners.append(other)
                            break
                if same >= need:
                    # Shared motion: the camera, or a group moving as one layer.
                    # The biggest element keeps the move as the group's
                    # representative; the rest are tagged so patterns count it once.
                    if all(el.get("area_pct", 0) >= p_.get("area_pct", 0) for p_ in partners):
                        m["group_leader"] = True
                        continue
                    m["camera_driven"] = True
                    m["camera_driven_by"] = "shared motion"
                    tagged += 1
        own = [{**el, "moves": [m for m in el["moves"] if not m.get("camera_driven")]} for el in so["elements"]]
        so["staggers"] = find_staggers(own)
    data["summary"]["camera_driven_moves"] = tagged
    return data


def retag(e):
    """Re-apply camera tagging to an existing elements.json (no SAM 2 rerun)."""
    data = e.load("elements")
    tag_camera_driven(e, data)
    e.save("elements", data)
    return data
