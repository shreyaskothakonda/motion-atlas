"""Stage `music`: loudness and song structure.

  * loudness: integrated LUFS, sample peak, loudness range, short-term LUFS curve
  * silence spans
  * sections: change points in beat-synchronous timbre + harmony, snapped to
    downbeats, each labelled by level against its neighbours
    (intro / build / drop / breakdown / outro)
"""
from __future__ import annotations

import numpy as np
import soundfile as sf

from .core import Entry, log, r, segments


def run(e: Entry):
    if not e.facts.get("audio"):
        e.save("music", {"skipped": "no audio stream"})
        return
    import librosa
    import pyloudnorm as pyln
    fps = e.fps
    x, sr = sf.read(e.audio, always_2d=True, dtype="float64")
    meter = pyln.Meter(sr)
    integrated = float(meter.integrated_loudness(x))
    peak = float(20 * np.log10(np.abs(x).max() + 1e-12))
    # short-term LUFS: 3 s window every 0.5 s
    st, times = [], []
    win, hop = int(3 * sr), int(0.5 * sr)
    for i in range(0, max(1, len(x) - win + 1), hop):
        seg = x[i:i + win]
        try:
            v = float(meter.integrated_loudness(seg))
        except Exception:
            v = float("nan")
        st.append(v)
        times.append((i + win / 2) / sr)
    stv = np.array([v for v in st if np.isfinite(v) and v > -70])
    lra = float(np.percentile(stv, 95) - np.percentile(stv, 10)) if len(stv) > 3 else None

    mono, msr = librosa.load(e.audio, sr=22050, mono=True)
    hop_l = 512
    rms = librosa.feature.rms(y=mono, hop_length=hop_l)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-9))
    t_r = librosa.frames_to_time(np.arange(len(rms)), sr=msr, hop_length=hop_l)
    silent = db < -50
    sil = [{"start_frame": int(round(t_r[a] * fps)), "end_frame": int(round(t_r[b] * fps))}
           for a, b in segments(silent, min_len=int(0.3 * msr / hop_l))]
    audible = np.nonzero(~silent)[0]
    last_audible = int(round(t_r[audible[-1]] * fps)) if len(audible) else 0

    # sections
    beats = e.load("beats", {})
    sections = []
    if beats.get("beat_frames") and len(beats["beat_frames"]) >= 16:
        bt = np.array(beats["beat_frames"]) / fps
        bfr = librosa.time_to_frames(bt, sr=msr, hop_length=hop_l)
        chroma = librosa.feature.chroma_cqt(y=mono, sr=msr, hop_length=hop_l)
        mfcc = librosa.feature.mfcc(y=mono, sr=msr, n_mfcc=13, hop_length=hop_l)
        feat = np.vstack([librosa.util.normalize(chroma, axis=0), librosa.util.normalize(mfcc, axis=1), librosa.util.normalize(rms[None], axis=1)])
        sync = librosa.util.sync(feat, bfr, aggregate=np.median)
        nbars = len(bt) / max(1, beats.get("beats_per_bar") or 4)
        k = int(np.clip(round(nbars / 6), 2, 10))
        bounds = librosa.segment.agglomerative(sync, k)
        bnd_beats = sorted(set(int(b) for b in bounds) | {0})
        downs = np.array(beats.get("downbeat_frames") or [])
        starts = []
        for bi in bnd_beats:
            f = float(beats["beat_frames"][min(bi, len(bt) - 1)])
            if len(downs):
                near = downs[np.argmin(np.abs(downs - f))]
                if abs(near - f) <= 2 * beats["frames_per_beat"]:
                    f = float(near)
            starts.append(f)
        bar_f = beats["frames_per_beat"] * (beats.get("beats_per_bar") or 4)
        merged = []
        for s_ in sorted(set(round(v, 2) for v in starts)):
            if not merged or s_ - merged[-1] >= bar_f * 0.9:
                merged.append(s_)
        starts = merged
        if starts and starts[0] > 1:
            starts = [0.0] + starts
        ends = starts[1:] + [last_audible]
        levels = []
        for a, b in zip(starts, ends):
            ia, ib = int(a / fps * msr / hop_l), max(int(a / fps * msr / hop_l) + 1, int(b / fps * msr / hop_l))
            seg = db[ia:ib]
            lvl = float(np.mean(seg)) if len(seg) else -90
            slope = float(np.polyfit(np.arange(len(seg)), seg, 1)[0] * len(seg)) if len(seg) > 4 else 0
            levels.append((lvl, slope))
        top = max(l for l, _ in levels) if levels else 0
        for i, ((a, b), (lvl, slope)) in enumerate(zip(zip(starts, ends), levels)):
            prev = levels[i - 1][0] if i else None
            if i == 0 and lvl < top - 6:
                label = "intro"
            elif prev is not None and lvl >= prev + 5:
                label = "drop"
            elif prev is not None and lvl <= prev - 5:
                label = "breakdown"
            elif slope > 5:
                label = "build"
            elif i == len(levels) - 1 and lvl < top - 6:
                label = "outro"
            else:
                label = "section"
            sections.append({"start_frame": r(a, 1), "end_frame": r(b, 1), "seconds": r((b - a) / fps, 2),
                             "bars": r((b - a) / (beats["frames_per_beat"] * (beats.get("beats_per_bar") or 4)), 2),
                             "level_db": r(lvl, 1), "level_vs_loudest_db": r(lvl - top, 1), "rise_db": r(slope, 1), "label": label})
    res = {
        "integrated_lufs": r(integrated, 2), "sample_peak_dbfs": r(peak, 2), "loudness_range_lu": r(lra, 2),
        "short_term_lufs": {"window_s": 3, "every_s": 0.5, "times_s": [r(t, 2) for t in times], "lufs": [r(v, 1) for v in st]},
        "silence": sil, "audible_until_frame": last_audible,
        "sections": sections,
        "note": "Sections come from timbre/harmony change points; labels are judged from level, so check them by ear.",
    }
    e.save("music", res)
    log(f"  {res['integrated_lufs']} LUFS, peak {res['sample_peak_dbfs']} dBFS, {len(sections)} sections: "
        + " ".join(f"{s['label']}@{s['start_frame']:.0f}" for s in sections))
