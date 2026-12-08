"""Stage `sync`: how every picture and sound event sits on the music.

Collects events from the other stages (cuts, swaps, transitions, effects,
text reveals and words, element and camera moves, voice words) and measures
each one's offset to the nearest beat, half-beat and downbeat, in frames.
The summary per event type says how often it lands on the beat (+/-1 frame),
whether it leads or lags, and lists accents: moments where a cut, an effect
and a downbeat coincide."""
from __future__ import annotations

import numpy as np

from .core import Entry, log, r


def _events(e: Entry):
    ev = []
    sh = e.load("shots", {})
    for t in sh.get("transitions", []):
        if t["frames"] == 1:
            ev.append(("cut", t["start"], t["type"]))
        else:
            ev.append(("transition start", t["start"], t["type"]))
            ev.append(("transition end", t["end"] + 1, t["type"]))
    for x in sh.get("events", []):
        if x["kind"] == "swap":
            ev.append(("swap", x["frame"], ""))
    for h in e.load("sfx", {}).get("hits", []):
        if h["kind"] == "effect":
            ev.append(("sound effect", h["frame"], h["label"]))
    for it in e.load("text", {}).get("items", []) or []:
        rv = it.get("reveal") or {}
        if rv.get("start") is not None:
            ev.append(("text in", rv["start"], it.get("text", "")[:30]))
        for w in rv.get("word_starts") or []:
            ev.append(("word in", w[1], w[0]))
        ex = it.get("exit") or {}
        if ex.get("start") is not None:
            ev.append(("text out", ex["start"], it.get("text", "")[:30]))
    for s in e.load("elements", {}).get("shots", []) or []:
        for el in s.get("elements", []):
            for m in el.get("moves", []):
                if m.get("camera_driven"):
                    continue
                ev.append(("element move start", m["start"], f"{el['id']} {m['property']}"))
                ev.append(("element move end", m["end"], f"{el['id']} {m['property']}"))
    for s in e.load("camera", {}).get("shots", []) or []:
        for m in s.get("moves", []):
            ev.append(("camera move start", m["start"], m["property"]))
            ev.append(("camera move end", m["end"], m["property"]))
    for w in e.load("voice", {}).get("words", []) or []:
        ev.append(("voice word", w["start_frame"], w["word"]))
    return ev


def run(e: Entry):
    beats = e.load("beats", {})
    bf = np.array(beats.get("beat_frames") or [], float)
    if len(bf) < 4:
        e.save("sync", {"skipped": "no beat grid"})
        return
    df = np.array(beats.get("downbeat_frames") or [], float)
    half = np.sort(np.concatenate([bf, (bf[1:] + bf[:-1]) / 2]))
    rows = []
    for kind, f, what in _events(e):
        f = float(f)
        if f < bf[0] - beats["frames_per_beat"] or f > bf[-1] + beats["frames_per_beat"]:
            continue
        ob = f - bf[np.argmin(np.abs(bf - f))]
        oh = f - half[np.argmin(np.abs(half - f))]
        od = f - df[np.argmin(np.abs(df - f))] if len(df) else None
        rows.append({"type": kind, "frame": r(f, 1), "what": what, "beat_offset": r(ob, 2), "half_beat_offset": r(oh, 2),
                     "downbeat_offset": r(od, 2)})
    summary = {}
    for kind in sorted({x["type"] for x in rows}):
        xs = [x for x in rows if x["type"] == kind]
        ob = np.array([x["beat_offset"] for x in xs])
        oh = np.array([x["half_beat_offset"] for x in xs])
        od = np.array([x["downbeat_offset"] for x in xs if x["downbeat_offset"] is not None])
        summary[kind] = {
            "count": len(xs),
            "on_beat_pct": r(100 * float((np.abs(ob) <= 1).mean()), 1),
            "on_half_beat_pct": r(100 * float((np.abs(oh) <= 1).mean()), 1),
            "on_downbeat_pct": r(100 * float((np.abs(od) <= 1).mean()), 1) if len(od) else None,
            "median_offset_frames": r(float(np.median(ob)), 2),
            "lead_or_lag": "leads the beat" if np.median(ob) <= -0.75 else "lags the beat" if np.median(ob) >= 0.75 else "on it",
            "offset_histogram": {str(k): int((np.round(ob) == k).sum()) for k in range(-6, 7)},
        }
    # accents: a cut and an effect within a frame of each other, on a beat
    cuts = [x for x in rows if x["type"] in ("cut", "transition end")]
    fx = [x for x in rows if x["type"] == "sound effect"]
    accents = []
    for c in cuts:
        near = [h for h in fx if abs(h["frame"] - c["frame"]) <= 1.5]
        if near and abs(c["beat_offset"]) <= 1.5:
            accents.append({"frame": c["frame"], "cut": c["what"], "effect": near[0]["what"],
                            "downbeat": c["downbeat_offset"] is not None and abs(c["downbeat_offset"]) <= 1.5})
    e.save("sync", {"frames_per_beat": beats["frames_per_beat"], "events": rows, "summary": summary, "accents": accents,
                    "note": "Offsets are frames from the nearest tracked beat; negative = before the beat."})
    log("  " + "; ".join(f"{k}: {v['on_beat_pct']}% on beat ({v['count']})" for k, v in summary.items()))
