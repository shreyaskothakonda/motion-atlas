"""index.py
Rebuilds INDEX.md and index.json from every videos/<slug>/meta.json, then the
cross-video pattern files in patterns/ (eases, transitions, sound, type, pace)."""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas.core import ROOT, VIDEOS, Entry  # noqa: E402
from atlas.ease import medoid  # noqa: E402


def j(e, st):
    d = e.load(st, {})
    return {} if d.get("error") or d.get("skipped") else d


def main():
    metas = []
    for p in sorted(glob.glob(os.path.join(VIDEOS, "*", "meta.json"))):
        m = json.load(open(p))
        d = os.path.dirname(p)
        m["has_skill"] = os.path.exists(os.path.join(d, "SKILL.md")) and "<!-- WRITE" not in open(os.path.join(d, "SKILL.md")).read()
        metas.append(m)
    with open(os.path.join(ROOT, "index.json"), "w") as fh:
        json.dump(metas, fh, indent=1)
    L = ["# Motion Atlas: index", "",
         f"{len(metas)} audited videos. Each links to its audit; tags are measured (see `patterns/` for the rules behind them).", "",
         "| Video | Length | fps | Shots | Avg shot | BPM | f/beat | LUFS | Palette | Eases | Tags | Skill |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in metas:
        L.append(f"| [{m['slug']}](videos/{m['slug']}/AUDIT.md) | {m.get('duration_s')} s | {m.get('fps')} | {m.get('shots')} | "
                 f"{m.get('avg_shot_s')} s | {m.get('bpm')} | {m.get('frames_per_beat')} | {m.get('lufs')} | "
                 + " ".join(f"`{c}`" for c in (m.get("palette") or [])[:4]) + f" | {', '.join(m.get('eases') or [])} | "
                 f"{', '.join(m.get('tags') or [])} | {'[yes](videos/' + m['slug'] + '/SKILL.md)' if m['has_skill'] else 'not written'} |")
    L += ["", "Tags: `fast-cut` avg shot < 1.2 s · `long-takes` > 4 s · `cuts-on-beat` ≥ 60% of cuts within ±1 frame of a beat · "
          "`on-twos` some shots animated on twos/threes · `dark` > 50% of runtime dark · `kinetic-type` ≥ 8 text items · "
          "`voiceover` spoken words · `edited-music` more than one beat grid."]
    with open(os.path.join(ROOT, "INDEX.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"INDEX.md: {len(metas)} videos")
    patterns([m["slug"] for m in metas])


def patterns(slugs):
    pd = os.path.join(ROOT, "patterns")
    os.makedirs(pd, exist_ok=True)
    ease_by_use, trans, fx, fx_vs_cut, styles, reveal_frames, shot_beats = {}, Counter(), Counter(), [], Counter(), {}, []
    for slug in slugs:
        e = Entry(slug)
        fps = e.load("facts", {}).get("fps") or 25
        be = j(e, "beats")
        fpb = be.get("frames_per_beat")
        sh = j(e, "shots")
        for t in sh.get("transitions", []):
            trans[(t["type"], t.get("detail") or "")] += 1
        if fpb:
            shot_beats += [(slug, s["frames"] / fpb) for s in sh.get("shots", [])]
        uses = []
        for s in j(e, "camera").get("shots", []):
            uses += [("camera " + m["property"], m) for m in s.get("moves", [])]
        for s in j(e, "elements").get("shots", []):
            for el in s.get("elements", []):
                uses += [("element " + m["property"], m) for m in el.get("moves", []) if not m.get("camera_driven")]
        for it in j(e, "text").get("items", []):
            rv = it.get("reveal") or {}
            if rv.get("style"):
                styles[rv["style"]] += 1
                if rv.get("start") is not None and rv.get("end") is not None:
                    reveal_frames.setdefault(rv["style"], []).append((rv["end"] - rv["start"]) / fps)
            for part in ("reveal", "exit"):
                uses += [(f"text {part} {m.get('property', '')}", m) for m in ((it.get(part) or {}).get("moves") or [])]
        for lab, m in uses:
            if m.get("bezier_rms", 1) <= 0.05 and m.get("frames", 0) >= 6:
                ease_by_use.setdefault(lab.strip(), []).append((slug, m["named"][0]["name"], m["bezier"], m["frames"] / fps))
        cuts = [t["start"] for t in sh.get("transitions", []) if t["frames"] == 1]
        for h in j(e, "sfx").get("hits", []):
            if h["kind"] == "effect":
                fx[h["label"]] += 1
                if cuts:
                    off = min((h["frame"] - c for c in cuts), key=abs)
                    if abs(off) <= fps:
                        fx_vs_cut.append((h["label"], off))
    out = {"videos": slugs}
    E = ["# Easing patterns", "", f"From {len(slugs)} videos. Only fits with rms ≤ 0.05. Seconds, so they carry across frame rates.", "",
         "| Used for | Moves | Most common named | Typical bezier (medoid) | Median duration |", "|---|---|---|---|---|"]
    out["eases"] = {}
    for use, xs in sorted(ease_by_use.items(), key=lambda kv: -len(kv[1])):
        names = Counter(n for _, n, _, _ in xs).most_common(3)
        b = [round(float(v), 3) for v in medoid([x[2] for x in xs])]
        dur = float(np.median([x[3] for x in xs]))
        out["eases"][use] = {"moves": len(xs), "named": names, "median_bezier": b, "median_s": round(dur, 3)}
        E.append(f"| {use} | {len(xs)} | {', '.join(f'{n} ×{c}' for n, c in names)} | ({', '.join(map(str, b))}) | {dur:.2f} s |")
    open(os.path.join(pd, "easing.md"), "w").write("\n".join(E) + "\n")
    T = ["# Transitions", "", "| Type | Detail | Count |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for (a, b), c in trans.most_common()]
    if shot_beats:
        bl = np.array([b for _, b in shot_beats])
        T += ["", f"Shot length in beats: median {np.median(bl):.2f}, quartiles {np.percentile(bl, 25):.2f}–{np.percentile(bl, 75):.2f} "
              f"(n = {len(bl)}). Shots of whole beats: {100 * np.mean(np.abs(bl - np.round(bl)) < 0.1):.0f}%."]
    open(os.path.join(pd, "transitions.md"), "w").write("\n".join(T) + "\n")
    out["transitions"] = [[a, b, c] for (a, b), c in trans.most_common()]
    S = ["# Sound effects", "", "Labels are CLAP's judgement. Offset = effect frame minus nearest cut (negative = before the cut).", "",
         "| Effect | Count | Median offset to nearest cut |", "|---|---|---|"]
    for lab, c in fx.most_common():
        offs = [o for l_, o in fx_vs_cut if l_ == lab]
        S.append(f"| {lab} | {c} | {('%.1f f' % float(np.median(offs))) if offs else '-'} |")
    open(os.path.join(pd, "sound.md"), "w").write("\n".join(S) + "\n")
    out["effects"] = dict(fx)
    Y = ["# Type reveals", "", "| Style | Count | Median duration |", "|---|---|---|"]
    for st, c in styles.most_common():
        ds = reveal_frames.get(st) or []
        Y.append(f"| {st} | {c} | {('%.2f s' % float(np.median(ds))) if ds else '-'} |")
    open(os.path.join(pd, "type.md"), "w").write("\n".join(Y) + "\n")
    out["text_styles"] = dict(styles)
    json.dump(out, open(os.path.join(pd, "patterns.json"), "w"), indent=1)
    print(f"patterns/: easing.md ({len(ease_by_use)} uses), transitions.md, sound.md, type.md, patterns.json")


if __name__ == "__main__":
    main()
