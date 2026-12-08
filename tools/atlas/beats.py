"""Stage `beats`: beat and downbeat grid with beat_this (CPJKU, 2024), in frames.

A tracker's beat list wobbles by a few ms; editing wants a straight grid. So the
tracked beats are fitted with a line (beat index -> time), giving frames per
beat and the frame of beat 0, with the residual so you know whether the track
is on a click (residual < 1 frame) or drifts (live playing, tempo changes).
Tempo changes are reported where the local beat period moves by > 3%."""
from __future__ import annotations

import numpy as np

from .core import Entry, log, r, torch_device


def run(e: Entry):
    if not e.facts.get("audio"):
        e.save("beats", {"skipped": "no audio stream"})
        return
    from beat_this.inference import Audio2Beats, load_audio
    sig, sr = load_audio(e.audio)
    beats = downs = None
    for dev in (torch_device(), "cpu"):
        try:
            log(f"  beat_this on {dev}")
            beats, downs = Audio2Beats(checkpoint_path="final0", device=dev, dbn=False)(sig, sr)
            break
        except Exception as ex:
            if dev == "cpu":
                raise
            log(f"  {dev} failed ({type(ex).__name__}); retrying on CPU")
    fps = e.fps
    beats = np.asarray(beats, float)
    downs = np.asarray(downs, float)
    if len(beats) < 4:
        e.save("beats", {"beats_s": beats.tolist(), "note": "fewer than 4 beats: no steady pulse (ambient, speech, or silence)"})
        return
    ibi = np.diff(beats)
    k = np.arange(len(beats))
    slope, icpt = np.polyfit(k, beats, 1)
    resid = (beats - (icpt + slope * k)) * fps
    # local tempo changes
    local = np.convolve(ibi, np.ones(4) / 4, mode="same")
    med = np.median(ibi)
    changes = []
    prev = None
    for i, v in enumerate(local):
        state = "faster" if v < med * 0.97 else "slower" if v > med * 1.03 else "steady"
        if state != prev:
            changes.append({"from_beat": i, "frame": r(beats[i] * fps, 1), "state": state, "bpm": r(60 / v, 2)})
            prev = state
    # metre: beats per bar from downbeat spacing
    bpb = None
    if len(downs) >= 2:
        idx = [int(np.argmin(np.abs(beats - d))) for d in downs]
        gaps = np.diff(idx)
        if len(gaps):
            bpb = int(np.bincount(gaps).argmax())
    # Piecewise grid: edited soundtracks splice sections with different tempo or
    # phase. Grow a straight grid beat by beat; when the next beat lands more
    # than 1.5 frames off it, start a new grid there.
    # First split where the median beat period changes by more than 1.5%
    # (a least-squares line would otherwise bend across a splice).
    cuts_at = []
    # Means over 8 beats either side: trackers quantise to ~20 ms, so single
    # intervals jitter by a frame; an 8-beat mean is good to ~0.5%.
    score = np.zeros(len(ibi))
    for i in range(8, len(ibi) - 7):
        score[i] = abs(ibi[i:i + 8].mean() / ibi[i - 8:i].mean() - 1)
    for i in range(8, len(ibi) - 7):
        if score[i] > 0.015 and score[i] == score[max(0, i - 4):i + 5].max():
            # the score peak wanders a few beats with quantisation; place the
            # split where two straight lines fit the neighbourhood best
            lo, hi = max(1, i - 12), min(len(beats) - 1, i + 14)
            best_j, best_e = i + 1, None
            for j in range(max(lo + 3, i - 6), min(hi - 3, i + 7)):
                err = 0.0
                for a_, b_ in ((lo, j), (j, hi)):
                    kk = np.arange(a_, b_)
                    c_ = np.polyfit(kk, beats[a_:b_], 1)
                    err += float(((beats[a_:b_] - np.polyval(c_, kk)) ** 2).sum())
                if best_e is None or err < best_e:
                    best_j, best_e = j, err
            if not cuts_at or best_j - cuts_at[-1] > 3:
                cuts_at.append(best_j)
    limits = cuts_at + [len(beats)]
    grids, start = [], 0
    while start < len(beats):
        stop = next(L for L in limits if L > start)
        end = min(start + 4, stop)
        while end < stop:
            kk = np.arange(start, end)
            sl, ic = np.polyfit(kk, beats[start:end], 1)
            if abs(beats[end] - (ic + sl * end)) * fps > 1.5:
                break
            # a slow tempo change bends a refitted line without any single beat
            # jumping, so also require the whole stretch to stay straight
            k2 = np.arange(start, end + 1)
            s2, i2 = np.polyfit(k2, beats[start:end + 1], 1)
            if np.abs(beats[start:end + 1] - (i2 + s2 * k2)).max() * fps > 1.2:
                break
            end += 1
        kk = np.arange(start, end)
        if end - start >= 2:
            sl, ic = np.polyfit(kk, beats[start:end], 1)
            res_ = (beats[start:end] - (ic + sl * kk)) * fps
            grids.append({"from_frame": r(beats[start] * fps, 2), "to_frame": r(beats[end - 1] * fps, 2), "beats": end - start,
                          "frames_per_beat": r(sl * fps, 4), "bpm": r(60 / sl, 3),
                          "residual_max_frames": r(float(np.abs(res_).max()), 3)})
        start = end
    # merge neighbours that are really one grid (same period, still straight)
    merged = []
    for g in grids:
        if merged:
            m = merged[-1]
            idx = (beats * fps >= m["from_frame"] - 0.01) & (beats * fps <= g["to_frame"] + 0.01)
            kk = np.nonzero(idx)[0]
            if len(kk) >= 3 and abs(g["frames_per_beat"] / m["frames_per_beat"] - 1) < 0.004:
                c_ = np.polyfit(kk, beats[kk], 1)
                rm = float(np.abs(beats[kk] - np.polyval(c_, kk)).max() * fps)
                if rm <= 1.2:
                    merged[-1] = {"from_frame": m["from_frame"], "to_frame": g["to_frame"], "beats": int(len(kk)),
                                  "frames_per_beat": r(c_[0] * fps, 4), "bpm": r(60 / c_[0], 3), "residual_max_frames": r(rm, 3)}
                    continue
        merged.append(g)
    grids = merged
    period_f = slope * fps
    offset_f = (icpt * fps) % period_f
    steady = float(np.abs(resid).max()) < 1.5
    res = {
        "model": "beat_this final0",
        "bpm": r(60 / slope, 3), "frames_per_beat": r(period_f, 4), "first_beat_frame": r(beats[0] * fps, 3),
        "grid_offset_frame": r(offset_f, 3),
        "grid_residual_frames": {"mean": r(float(np.abs(resid).mean()), 3), "max": r(float(np.abs(resid).max()), 3)},
        "on_a_click": steady,
        "beats_per_bar": bpb,
        "beat_frames": [r(b * fps, 2) for b in beats],
        "downbeat_frames": [r(d * fps, 2) for d in downs],
        "tempo_changes": changes if len(changes) > 1 else [],
        "grids": grids,
        "grid_note": "One entry per stretch with a straight grid. More than one means a tempo change or an edit (splice) in the music. Split points are good to about +/-3 beats; the period inside each grid is accurate.",
        "typescript": f"export const BEAT = {period_f:.4f}; export const BEAT_OFFSET = {offset_f:.3f}; // frames at {fps:g} fps",
        "half_double_note": "Trackers can lock to half or double time. If the bpm reads wrong against what you hear, halve or double frames_per_beat.",
    }
    e.save("beats", res)
    if len(grids) > 1:
        log("  grids: " + "; ".join(f"{g['from_frame']:.0f}-{g['to_frame']:.0f} {g['frames_per_beat']} f/beat" for g in grids))
    log(f"  {res['bpm']} BPM = {period_f:.3f} f/beat, {bpb or '?'} beats/bar, residual max {res['grid_residual_frames']['max']} f")
