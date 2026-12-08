"""Stage `report`: AUDIT.md, meta.json (for the index) and the charts.

sheets/shots.png     key frame of every shot with its frame range and transition
sheets/timeline.png  loudness, sections, beats, shots, cuts, effects, text, moves
sheets/eases.png     the biggest measured moves against their fitted curves
"""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np

from . import ease
from .core import Entry, log, r

MAX_ROWS = 40


def _get(e, st):
    d = e.load(st, {})
    return {} if d.get("error") or d.get("skipped") else d


def _status(e):
    out = {}
    for st in ["facts", "shots", "stems", "beats", "music", "sfx", "voice", "camera", "elements", "text", "look", "sync"]:
        if not e.has(st):
            out[st] = "not run"
        else:
            d = e.load(st)
            out[st] = f"failed: {d['error']}" if d.get("error") else f"skipped: {d['skipped']}" if d.get("skipped") else "ok"
    return out


def _fmt_f(f, fps):
    return f"{f:.0f} ({f / fps:.2f}s)" if f is not None else "-"


# ---------------------------------------------------------------- sheets
def shots_sheet(e, shots):
    tiles = []
    for s in shots:
        im = cv2.resize(e.frame(s["key"]), (384, 216), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (384, 26), (255, 255, 255), -1)
        cv2.putText(im, f"#{s['index']}  {s['start']}-{s['end']}  {s['seconds']}s  in:{s.get('transition_in') or '-'}",
                    (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA)
        tiles.append(im)
    if not tiles:
        return
    cols = 5
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    cv2.imwrite(os.path.join(e.sheets, "shots.png"), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))


def timeline(e, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fps, n = e.fps, e.n
    rows = ["loudness", "sections", "beats", "shots", "effects", "text", "moves"]
    fig, axes = plt.subplots(len(rows), 1, figsize=(22, 9), sharex=True, gridspec_kw={"hspace": 0.08})
    for ax, name in zip(axes, rows):
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    mu, be, sh, sf, tx, el, ca = (d.get(k, {}) for k in ("music", "beats", "shots", "sfx", "text", "elements", "camera"))
    stl = (mu.get("short_term_lufs") or {})
    if stl:
        t = np.array(stl["times_s"]) * fps
        v = np.array([x if x is not None else np.nan for x in stl["lufs"]], float)
        axes[0].plot(t, v, color="#333")
        axes[0].set_yticks([np.nanmin(v), np.nanmax(v)] if np.isfinite(v).any() else [])
        axes[0].tick_params(labelsize=7)
    for i, s in enumerate(mu.get("sections", [])):
        axes[1].axvspan(s["start_frame"], s["end_frame"], color=["#e8d8b0", "#c9dbe8"][i % 2])
        axes[1].text(s["start_frame"] + 3, 0.5, s["label"], fontsize=8, va="center")
    for b in be.get("beat_frames", []):
        axes[2].axvline(b, color="#bbb", lw=0.6)
    for b in be.get("downbeat_frames", []):
        axes[2].axvline(b, color="#333", lw=1.2)
    for i, s in enumerate(sh.get("shots", [])):
        axes[3].axvspan(s["start"], s["end"] + 1, color=["#d9d9d9", "#efefef"][i % 2])
        axes[3].text(s["start"] + 2, 0.5, str(s["index"]), fontsize=7, va="center")
    for t in sh.get("transitions", []):
        if t["frames"] == 1:
            axes[3].axvline(t["start"], color="#c00", lw=1.5)
        else:
            axes[3].axvspan(t["start"], t["end"] + 1, color="#f4a", alpha=0.5)
    for x in sh.get("events", []):
        if x["kind"] == "swap":
            axes[3].axvline(x["frame"], color="#f90", lw=0.8, ls=":")
    for h in sf.get("hits", []):
        if h["kind"] == "effect":
            axes[4].axvline(h["frame"], color="#06c", lw=1.2)
            axes[4].text(h["frame"] + 2, 0.6, h["label"], fontsize=7, rotation=0)
        else:
            axes[4].plot(h["frame"], 0.2, ".", color="#999", ms=2)
    for i, it in enumerate((tx.get("items") or [])[:60]):
        y = (i % 5) / 5 + 0.1
        axes[5].plot([it["first"], it["last"]], [y, y], lw=3, color="#7a4")
        axes[5].text(it["first"], y + 0.04, (it.get("text") or "")[:18], fontsize=6)
    k = 0
    for s in el.get("shots", []) or []:
        for elx in s.get("elements", []):
            for m in elx.get("moves", []):
                y = (k % 8) / 8 + 0.05
                axes[6].plot([m["start"], m["end"]], [y, y], lw=2, color="#a5c")
                k += 1
    for s in ca.get("shots", []) or []:
        for m in s.get("moves", []):
            axes[6].plot([m["start"], m["end"]], [0.98, 0.98], lw=4, color="#333")
    axes[-1].set_xlim(0, n)
    axes[-1].set_xlabel(f"frame ({fps:g} fps)")
    fig.savefig(os.path.join(e.sheets, "timeline.png"), dpi=90, bbox_inches="tight")
    plt.close(fig)


def eases_sheet(e, moves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    moves = moves[:16]
    if not moves:
        return
    cols = 4
    rows = (len(moves) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    t = np.linspace(0, 1, 200)
    for ax, (label, m) in zip(axes, moves):
        sm = np.array(m["samples"])
        tt = (sm[:, 0] - sm[0, 0]) / max(1, sm[-1, 0] - sm[0, 0])
        ax.plot(tt, sm[:, 1], "o", ms=3, color="#c33", label="measured")
        ax.plot(t, ease.bezier(t, *m["bezier"]), color="#333", label="bezier fit")
        nm = m["named"][0]["name"]
        ax.plot(t, ease.bezier(t, *ease.NAMED[nm]), "--", color="#69c", lw=1, label=nm)
        ax.set_title(f"{label}\n{m['start']}-{m['end']} ({m['frames']}f) {nm}", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.axhline(1, color="#ddd", lw=0.5)
    for ax in axes[len(moves):]:
        ax.axis("off")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(e.sheets, "eases.png"), dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------- markdown
def run(e: Entry):
    fps = e.fps
    st = _status(e)
    d = {k: _get(e, k) for k in ["facts", "shots", "stems", "beats", "music", "sfx", "voice", "camera", "elements", "text", "look", "sync"]}
    fa, sh, be, mu, sf, vo, ca, el, tx, lk, sy, stm = (d[k] for k in ("facts", "shots", "beats", "music", "sfx", "voice", "camera", "elements", "text", "look", "sync", "stems"))
    shots = sh.get("shots", [])
    if shots:
        shots_sheet(e, shots)
    timeline(e, d)
    all_moves = []
    for s in ca.get("shots", []) or []:
        for m in s.get("moves", []):
            all_moves.append((f"camera {m['property']}" + (" (likely an element)" if m.get("likely_element") else ""), m))
    for s in el.get("shots", []) or []:
        for elx in s.get("elements", []):
            for m in elx.get("moves", []):
                if not m.get("camera_driven"):
                    all_moves.append((f"{elx['id']} {m['property']}", m))
    for it in tx.get("items", []) or []:
        for part in ("reveal", "exit"):
            for m in ((it.get(part) or {}).get("moves") or []):
                all_moves.append((f"{it['id']} {part} {m.get('property', '')}", m))
    seen, uniq = set(), []
    for lab, m in all_moves:
        key = (lab, m.get("start"), m.get("end"))
        if key not in seen:
            seen.add(key)
            uniq.append((lab, m))
    all_moves = uniq
    good = [x for x in all_moves if x[1].get("samples") and x[1].get("bezier_rms", 1) < 0.08]
    good.sort(key=lambda x: -x[1]["frames"])
    eases_sheet(e, good)
    named = {}
    for _, m in good:
        nm = m["named"][0]["name"]
        named[nm] = named.get(nm, 0) + 1
    top_eases = sorted(named.items(), key=lambda kv: -kv[1])[:5]

    L = []
    A = L.append
    title = e.slug
    A(f"# {title}: audit\n")
    A(f"Source: `{fa.get('source', '?')}`  \nAudited: {time.strftime('%Y-%m-%d')}  \n"
      f"Every number below is measured unless marked *judged*. Frames are 0-based at {fps:g} fps (`{fa.get('fps_rational')}`), "
      f"so they equal Remotion's `useCurrentFrame()`.\n")
    A("![shots](sheets/shots.png)\n\n![timeline](sheets/timeline.png)\n")

    # at a glance
    A("## At a glance\n")
    g = []
    g.append(f"- **Format:** {fa.get('width')}×{fa.get('height')} ({fa.get('aspect')}), {fa.get('fps_rational')} fps, "
             f"{fa.get('frames')} frames = {fa.get('duration_s')} s" + (" — **variable frame rate**" if fa.get("variable_frame_rate") else ""))
    if sh:
        s_ = sh["summary"]
        g.append(f"- **Edit:** {s_['shots']} shots, avg {s_['avg_shot_s']} s (median {s_['median_shot_s']} s), "
                 f"{s_['cuts_per_minute']} cuts/min; transitions {s_['types']}; picture moving {s_['moving_pct']}% of the time")
        cad = [f"{x['start']}–{x['end']}" for x in shots if x.get("cadence") and x["cadence"]["label"] in ("twos", "threes")]
        if cad:
            g.append(f"- **Animated on twos/threes** in shots at frames {', '.join(cad)}")
    if be:
        grids = be.get("grids") or []
        gtxt = "" if len(grids) <= 1 else " — **edited music**, grids: " + "; ".join(f"{x['from_frame']:.0f}–{x['to_frame']:.0f} @ {x['frames_per_beat']} f/beat" for x in grids)
        g.append(f"- **Music:** {be['bpm']} BPM = **{be['frames_per_beat']} frames/beat**, {be.get('beats_per_bar') or '?'}/bar, "
                 f"first beat at frame {be['first_beat_frame']}, grid residual max {be['grid_residual_frames']['max']} f{gtxt}")
    if mu:
        g.append(f"- **Loudness:** {mu['integrated_lufs']} LUFS integrated, peak {mu['sample_peak_dbfs']} dBFS, "
                 f"range {mu['loudness_range_lu']} LU; audible until frame {mu['audible_until_frame']}")
    if sf:
        s_ = sf["summary"]
        g.append(f"- **Sound effects:** {s_['effects']} of {s_['hits']} hits *(labels judged by CLAP)*: {s_['labels']}; "
                 f"{s_['effects_on_beat_pct']}% on the beat; {s_['risers']} risers")
    if vo and vo.get("words"):
        g.append(f"- **Voice:** {len(vo['words'])} words, {'likely sung' if vo.get('likely_sung') else 'spoken'}, "
                 f"{vo.get('words_per_minute')} wpm")
    if sy:
        parts = [f"{k} {v['on_beat_pct']}%" for k, v in sy["summary"].items() if k in ("cut", "sound effect", "text in", "element move start", "transition end")]
        if parts:
            g.append(f"- **On the beat (±1 f):** {', '.join(parts)}")
    if top_eases:
        g.append(f"- **Most common eases** (nearest named, from {len(good)} well-fitted moves): " + ", ".join(f"{k} ×{v}" for k, v in top_eases))
    if tx:
        s_ = tx.get("summary", {})
        g.append(f"- **Type:** {s_.get('items')} text items; reveals {s_.get('styles')}; fonts *(closest match, judged)* {s_.get('fonts')}")
    if lk:
        g.append("- **Palette:** " + " ".join(f"`{p['hex']}` {p['pct']}%" for p in lk["overall_palette"][:6])
                 + f"; {lk['summary'].get('dark_share_pct')}% of runtime is dark")
    A("\n".join(g) + "\n")

    # stage status
    bad = {k: v for k, v in st.items() if v != "ok"}
    if bad:
        A("**Stages not complete:** " + "; ".join(f"`{k}` {v}" for k, v in bad.items()) + "\n")
    if fa.get("notes"):
        A("**Container notes:** " + " ".join(fa["notes"]) + "\n")

    # structure
    if shots:
        A("## Structure\n")
        A("| # | Frames | Len | Beats | In | Camera | Moving | Cadence | Swaps |")
        A("|---|---|---|---|---|---|---|---|---|")
        cam = {c["shot"]: c for c in ca.get("shots", [])} if ca else {}
        fpb = be.get("frames_per_beat") if be else None
        for s in shots:
            c = cam.get(s["index"])
            A(f"| {s['index']} | {s['start']}–{s['end']} | {s['frames']}f / {s['seconds']}s | "
              f"{(s['frames'] / fpb):.2f} | {s.get('transition_in') or '-'} | {', '.join(c['kind']) if c else '-'} | "
              f"{s['moving_pct']}% | {(s.get('cadence') or {}).get('label', '-')} | {', '.join(map(str, s.get('swaps', [])[:8])) or '-'} |"
              if fpb else
              f"| {s['index']} | {s['start']}–{s['end']} | {s['frames']}f / {s['seconds']}s | - | {s.get('transition_in') or '-'} | "
              f"{', '.join(c['kind']) if c else '-'} | {s['moving_pct']}% | {(s.get('cadence') or {}).get('label', '-')} | {', '.join(map(str, s.get('swaps', [])[:8])) or '-'} |")
        A("")
        tr = sh.get("transitions", [])
        if tr:
            A("### Transitions\n")
            A("| Frames | Type | Detail | Evidence |")
            A("|---|---|---|---|")
            for t in tr:
                A(f"| {t['start']}" + (f"–{t['end']}" if t['frames'] > 1 else "") + f" | {t['type']} | {t.get('detail') or ''} | "
                  f"TransNetV2 {t.get('transnet')}{', PySceneDetect' if t.get('pyscenedetect') else ''} |")
            A("\n*Swaps* are hard changes inside a shot (text or fill swapped, cut-on-twos). Cut detection on motion graphics is a "
              "first pass: confirm boundaries against `sheets/shots.png`.\n")

    # sound
    if be or mu or sf or vo:
        A("## Sound\n")
        if be:
            grids = be.get("grids") or []
            if len(grids) > 1:
                A("The music is edited: one straight grid per stretch (use these, not a single BEAT):\n")
                A("```ts\n" + "\n".join(f"// frames {g['from_frame']:.0f}–{g['to_frame']:.0f}: {g['bpm']} BPM, residual max {g['residual_max_frames']} f\n"
                                          f"export const BEAT_{i} = {g['frames_per_beat']}; export const BEAT_{i}_FROM = {g['from_frame']};" for i, g in enumerate(grids)) + "\n```\n")
            else:
                A(f"```ts\n{be['typescript']}\n```\n")
            if be.get("tempo_changes"):
                A("Tempo changes: " + "; ".join(f"frame {c['frame']} {c['state']} ({c['bpm']} BPM)" for c in be["tempo_changes"]) + "\n")
        if stm:
            A("Stems (energy share): " + ", ".join(f"{k} {v['energy_share_pct']}%" for k, v in stm["stems"].items()) + "\n")
        if mu.get("sections"):
            A("| Section | Frames | Bars | Level vs loudest | Rise |")
            A("|---|---|---|---|---|")
            for s in mu["sections"]:
                A(f"| {s['label']} *(judged)* | {s['start_frame']:.0f}–{s['end_frame']:.0f} | {s['bars']} | {s['level_vs_loudest_db']} dB | {s['rise_db']} dB |")
            A("")
        if mu.get("silence"):
            A("Silence: " + ", ".join(f"{x['start_frame']}–{x['end_frame']}" for x in mu["silence"]) + "\n")
        eff = [h for h in sf.get("hits", []) if h["kind"] != "music"] if sf else []
        if eff:
            A("### Sound effects *(labels judged)*\n")
            A("| Frame | Label | p | Kind | Off beat | Decay |")
            A("|---|---|---|---|---|---|")
            for h in eff[:MAX_ROWS]:
                A(f"| {h['frame']} | {h['label']} | {h['top3'][0]['p']} | {h['kind']} | {h['beat_offset_frames']} f | {h['decay_frames']} f |")
            A("")
        if sf.get("risers"):
            A("Risers: " + "; ".join(f"{x['start_frame']}→{x['end_frame']} (+{x['level_rise_db']} dB)" for x in sf["risers"]) + "\n")
        if vo.get("segments"):
            A("### Voice" + (" *(likely sung)*" if vo.get("likely_sung") else "") + "\n")
            for s in vo["segments"]:
                A(f"- {s['start_frame']:.0f}–{s['end_frame']:.0f}: “{s['text']}”")
            A("")

    # sync
    if sy:
        A("## Sync with the music\n")
        A("| Event | Count | On beat ±1f | On half-beat | On downbeat | Median offset | |")
        A("|---|---|---|---|---|---|---|")
        for k, v in sy["summary"].items():
            A(f"| {k} | {v['count']} | {v['on_beat_pct']}% | {v['on_half_beat_pct']}% | {v['on_downbeat_pct']}% | {v['median_offset_frames']} f | {v['lead_or_lag']} |")
        A("")
        if sy.get("accents"):
            A("Accents (cut + effect on a beat): " + ", ".join(f"{a['frame']:.0f}" + (" (downbeat)" if a["downbeat"] else "") for a in sy["accents"]) + "\n")

    # motion
    if all_moves:
        A("## Motion\n")
        A("Eases are fitted to measured samples, normalised start→end (overshoot = values past 1). "
          "AE = After Effects keyframe influence (out / in). Full curves in the json.\n")
        A("| What | Frames | From → to | Ease | Nearest named | AE out/in | Fit rms |")
        A("|---|---|---|---|---|---|---|")
        for label, m in sorted(all_moves, key=lambda x: x[1]["start"])[:MAX_ROWS * 2]:
            b = m["bezier"]
            sp = m.get("spring")
            ez = f"spring({sp['stiffness']}, {sp['damping']})" if m.get("best") == "spring" and sp else f"bezier({b[0]}, {b[1]}, {b[2]}, {b[3]})"
            A(f"| {label} | {m['start']}–{m['end']} ({m['frames']}f) | {m['from']} → {m['to']} | {ez}"
              + (f" overshoot {m['overshoot'] * 100:.0f}%" if m.get("overshoot") else "")
              + f" | {m['named'][0]['name']} | {m['ae']['out_influence_pct']}% / {m['ae']['in_influence_pct']}% | {m['bezier_rms']} |")
        if len(all_moves) > MAX_ROWS * 2:
            A(f"\n…{len(all_moves) - MAX_ROWS * 2} more in the json.")
        A("\n![eases](sheets/eases.png)\n")
        stag = [(s["shot"], x) for s in el.get("shots", []) or [] for x in s.get("staggers", [])]
        if stag:
            A("Staggers: " + "; ".join(f"shot {sh_} {x['count']}× {x['property']} every {x['interval_frames']} f" for sh_, x in stag) + "\n")

    # type
    if tx.get("items"):
        A("## Type\n")
        A("| Id | Frames | Text | Reveal | Exit | Size | Font *(judged)* | Colour |")
        A("|---|---|---|---|---|---|---|---|")
        for it in tx["items"][:MAX_ROWS]:
            f0 = (it.get("fonts") or [{}])[0]
            font = f"{f0.get('name', '-')}" + ("" if it.get("font_confident") else " (weak)")
            rv, ex = it.get("reveal") or {}, it.get("exit") or {}
            A(f"| {it['id']} | {it['first']}–{it['last']} | {(it.get('text') or '')[:40]} | {rv.get('style', '-')} | {ex.get('style', '-')} | "
              f"{it.get('font_size_est_px') or '-'} px | {font} | `{it.get('color_hex')}` on `{it.get('bg_hex')}` |")
        A("\n![text](sheets/text.png)\n")

    # look
    if lk:
        A("## Look\n")
        s_ = lk["summary"]
        A(f"Median luma {s_.get('median_luma')}, contrast (p95–p5) {s_.get('contrast_p95_p5')}, saturation {s_.get('saturation')}, "
          f"warmth {s_.get('warmth_b')} (Lab b*), grain {s_.get('grain')}, sharpness {s_.get('sharpness')}.\n")
        A("| Shot | Palette | Black/white | Contrast | Sat | Warmth | Vignette |")
        A("|---|---|---|---|---|---|---|")
        for x in lk["shots"]:
            A(f"| {x['shot']} | " + " ".join(f"`{p['hex']}`" for p in x["palette"][:4])
              + f" | {x['black_point']}/{x['white_point']} | {x['contrast_p95_p5']} | {x['saturation']} | {x['warmth_b']} | {x['vignette']} |")
        A("")

    A("## Files\n")
    A("Machine-readable results are in `audit/`: " + ", ".join(f"`{k}.json`" for k, v in st.items() if v == "ok") + ". "
      "Charts and sheets are in `sheets/`.\n")
    with open(os.path.join(e.dir, "AUDIT.md"), "w") as fh:
        fh.write("\n".join(L))

    # meta for the index
    tags = []
    if sh:
        s_ = sh["summary"]
        if s_["avg_shot_s"] and s_["avg_shot_s"] < 1.2:
            tags.append("fast-cut")
        elif s_["avg_shot_s"] and s_["avg_shot_s"] > 4:
            tags.append("long-takes")
        if any((x.get("cadence") or {}).get("label") in ("twos", "threes") for x in shots):
            tags.append("on-twos")
    if sy and sy["summary"].get("cut", {}).get("on_beat_pct", 0) >= 60:
        tags.append("cuts-on-beat")
    if lk and lk["summary"].get("dark_share_pct", 0) > 50:
        tags.append("dark")
    if tx and (tx.get("summary", {}).get("items") or 0) >= 8:
        tags.append("kinetic-type")
    if vo and vo.get("words") and not vo.get("likely_sung"):
        tags.append("voiceover")
    if be and len(be.get("grids") or []) > 1:
        tags.append("edited-music")
    meta = {
        "slug": e.slug, "source": fa.get("source"), "audited": time.strftime("%Y-%m-%d"),
        "duration_s": fa.get("duration_s"), "fps": fa.get("fps_rational"), "size": [fa.get("width"), fa.get("height")],
        "shots": sh.get("summary", {}).get("shots"), "avg_shot_s": sh.get("summary", {}).get("avg_shot_s"),
        "cuts_per_minute": sh.get("summary", {}).get("cuts_per_minute"), "transitions": sh.get("summary", {}).get("types"),
        "bpm": be.get("bpm"), "frames_per_beat": be.get("frames_per_beat"), "lufs": mu.get("integrated_lufs"),
        "palette": [p["hex"] for p in (lk.get("overall_palette") or [])[:6]],
        "eases": [k for k, _ in top_eases], "text_styles": (tx.get("summary") or {}).get("styles"),
        "fonts": (tx.get("summary") or {}).get("fonts"), "effects": (sf.get("summary") or {}).get("labels"),
        "tags": tags, "stages": st,
    }
    with open(os.path.join(e.dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    log(f"  wrote AUDIT.md ({len(L)} lines), meta.json, sheets; tags {tags}")
