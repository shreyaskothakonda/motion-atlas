"""entry.py <slug>
Writes videos/<slug>/PROMPT.md and SKILL.md from the audit.

Everything measurable is filled in from audit/*.json. The parts that need
judgement (what the style *is*, which moves matter) are left as
<!-- WRITE: ... --> markers for the agent to fill after looking at the sheets.
Re-running keeps anything already written between the markers' sections:
it refuses to overwrite a file whose markers are gone unless --force."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas.core import Entry, die  # noqa: E402


def j(e, st):
    d = e.load(st, {})
    return {} if d.get("error") or d.get("skipped") else d


def ease_consts(e):
    """Most-used fitted eases as Remotion constants, grouped by nearest name."""
    groups = {}
    sources = []
    for s in j(e, "camera").get("shots", []):
        sources += [("camera " + m["property"], m) for m in s.get("moves", [])]
    for s in j(e, "elements").get("shots", []):
        for el in s.get("elements", []):
            sources += [("element " + m["property"], m) for m in el.get("moves", []) if not m.get("camera_driven")]
    for it in j(e, "text").get("items", []):
        for part in ("reveal", "exit"):
            sources += [(f"text {part}", m) for m in ((it.get(part) or {}).get("moves") or [])]
    for lab, m in sources:
        if m.get("bezier_rms", 1) > 0.05 or m.get("frames", 0) < 6:
            continue
        nm = m["named"][0]["name"]
        groups.setdefault(nm, []).append((lab, m))
    out = []
    for nm, ms in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:6]:
        # The group is named after the curve its moves sit closest to; use that
        # canonical curve (bezier control points aren't unique, so a medoid of
        # free fits can look odd). Exact per-move fits stay in AUDIT.md.
        from atlas.ease import NAMED
        b = NAMED[nm]
        durs = sorted(m["frames"] for _, m in ms)
        uses = sorted({lab for lab, _ in ms})
        out.append({"name": nm, "bezier": [round(float(v), 3) for v in b], "count": len(ms),
                    "median_frames": durs[len(durs) // 2], "uses": uses[:5]})
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        die(__doc__)
    e = Entry(args[0])
    force = "--force" in sys.argv
    fa, sh, be, mu, sf, lk, tx, sy = (j(e, k) for k in ("facts", "shots", "beats", "music", "sfx", "look", "text", "sync"))
    if not fa:
        die("no audit for this slug yet: run  atlas audit <video>  first")
    fps = fa["fps"]
    eases = ease_consts(e)
    grids = be.get("grids") or []
    beat_lines = []
    if len(grids) > 1:
        for i, g in enumerate(grids):
            beat_lines.append(f"export const BEAT_{i} = {g['frames_per_beat']}; // from frame {g['from_frame']:.0f} ({g['bpm']} BPM)")
    elif be:
        beat_lines.append(be["typescript"])
    ease_lines = [f"export const {x['name'].replace('-', '_').upper()} = Easing.bezier({', '.join(map(str, x['bezier']))}); "
                  f"// {x['count']} moves, median {x['median_frames']} f: {', '.join(x['uses'])}" for x in eases]
    pal = [p["hex"] for p in (lk.get("overall_palette") or [])[:6]]
    shots_s = sh.get("summary", {})
    trans = shots_s.get("types", {})
    fonts = {k: v for k, v in ((tx.get("summary") or {}).get("fonts") or {}).items() if k != "no confident match"}
    styles = (tx.get("summary") or {}).get("styles") or {}
    fx = (sf.get("summary") or {}).get("labels") or {}
    sync_s = sy.get("summary", {})

    facts_block = "\n".join([
        f"- Format: {fa['width']}×{fa['height']}, {fa['fps_rational']} fps, {fa['duration_s']} s ({fa['frames']} frames)",
        f"- Edit: {shots_s.get('shots')} shots, average {shots_s.get('avg_shot_s')} s, {shots_s.get('cuts_per_minute')} cuts/min; transitions {trans}",
        f"- Music: {be.get('bpm')} BPM = {be.get('frames_per_beat')} frames/beat, {be.get('beats_per_bar')}/bar" + (" (edited: several grids)" if len(grids) > 1 else ""),
        f"- Loudness: {mu.get('integrated_lufs')} LUFS; sections " + ", ".join(f"{s['label']}@{s['start_frame']:.0f}" for s in mu.get("sections", [])),
        f"- On the beat (±1 frame): " + ", ".join(f"{k} {v['on_beat_pct']}%" for k, v in sync_s.items() if k in ("cut", "sound effect", "text in", "element move start")),
        f"- Sound effects (judged labels): {fx}",
        f"- Text reveals: {styles}",
        f"- Closest fonts (judged): {fonts or 'no confident match'}",
        f"- Palette: {' '.join(pal)}",
    ])
    code = "```ts\nimport { Easing } from \"remotion\";\n// measured from " + e.slug + f" at {fps:g} fps\n" + "\n".join(beat_lines + ease_lines) + "\n```"

    skill = f"""---
name: style-{e.slug}
description: Motion style measured from the reference "{e.slug}". Use when making a video "in the style of {e.slug}", or when borrowing its cut rhythm, easing, transitions, type reveals or sound placement. Gives timings in frames, easing curves and rules; borrows timing and structure only, never the reference's footage, logos, product shots or copy.
---

# Style: {e.slug}

<!-- WRITE: two or three sentences on what makes this style recognisable (pace, energy, how picture and sound lock together). Base it on AUDIT.md and the sheets, not on the source's content. -->

## Measured facts

{facts_block}

Full numbers: `videos/{e.slug}/AUDIT.md` and `audit/*.json`.

## Constants

{code}

Scale frame counts by (your fps / {fps:g}) if you work at another frame rate. Easing curves don't change with fps.

## Rules

<!-- WRITE: 6–10 rules a builder must follow to get this feel, each tied to a measurement. Example shape: "Cut on the beat: 80% of cuts land within ±1 frame of a beat; leave the rest 2–3 frames early." Cover cut rhythm, transitions, camera, element motion (with the constants above), type reveals, sound effects against cuts, holds/breathing room, palette and contrast. -->

## Signature moves

<!-- WRITE: 3–5 moves worth copying, each with frame range in the reference, what happens, duration in frames/beats and its easing constant. Point to sheets/eases.png or shots.png for the look. -->

## Don't

- Don't use the reference's footage, logos, product shots, music or copy.
<!-- WRITE: 2–4 style traps (things that would break this feel). -->
"""
    prompt = f"""# Make a video in the style of {e.slug}

Paste into a new coding-agent session (in a Remotion project, or say "start a new Remotion project"). Fill the [brackets].

---

Make a [length, e.g. 30 s] [16:9 / 9:16 / 1:1] video at [fps, default {fps:g}] for [brand / product], in the motion style measured in Motion Atlas entry `{e.slug}`.

Read first:
- `~/Documents/Projects/motion-atlas/videos/{e.slug}/SKILL.md` (rules, constants)
- `~/Documents/Projects/motion-atlas/videos/{e.slug}/AUDIT.md` (all measurements; frames at {fps:g} fps)
- the sheets in `~/Documents/Projects/motion-atlas/videos/{e.slug}/sheets/`

Content:
- Story beats: [beat 1], [beat 2], [beat 3] …
- Copy: [lines, in order]
- Assets: [paths to logos, product shots, footage]
- Palette: [use the reference's palette proportions with these colours: …]
- Music: [path to track, or "pick a track at {be.get('bpm')} BPM"]; sound effects: [yes/no]

How to work:
1. Write a beat sheet first: one row per shot with frame ranges on the music grid, transition type and the easing constant each move uses, matching the reference's cut rhythm ({shots_s.get('avg_shot_s')} s average shot, {shots_s.get('cuts_per_minute')} cuts/min). Show it to me and wait.
2. Put every frame number in `timing.ts`, every curve in `easing.ts` (start from the constants in SKILL.md), every size in `layout.ts`.
3. Build, render stills at each shot's key frame, compare against the reference's `sheets/shots.png` for pacing and feel (not content), then render.
4. Borrow timing, motion and structure only. Never copy the reference's footage, logos, product shots, music or copy.

<!-- WRITE (optional): one sentence on what this style is best for. -->
"""
    for name, text in (("SKILL.md", skill), ("PROMPT.md", prompt)):
        p = os.path.join(e.dir, name)
        if os.path.exists(p) and not force:
            cur = open(p).read()
            if "<!-- WRITE" not in cur:
                print(f"kept {name} (already written; --force to regenerate)")
                continue
        with open(p, "w") as fh:
            fh.write(text)
        print(f"wrote {p}")
    print("Next: fill the <!-- WRITE --> markers (the video-audit skill does this), then  atlas index")


if __name__ == "__main__":
    main()
