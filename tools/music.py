"""music.py <audio or video file> --job <name> [--fps N] [--force]

Measures a job's soundtrack on the job's own frame grid: beats, downbeats,
frames per beat (one grid per stretch if the track is edited), loudness and
sections. Writes jobs/<name>/MUSIC.md (with the makeGrid() line for
timing.ts) and jobs/<name>/music/*.json. Doesn't touch the library.

fps defaults to FPS in studio/src/jobs/<name>/timing.ts, else 30.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas import beats as beats_stage, music as music_stage  # noqa: E402
from atlas.core import CACHE, ROOT, Entry, log, run  # noqa: E402


class TrackEntry(Entry):
    """An Entry whose json goes to jobs/<job>/music/ and cache to cache/job-<job>-music/."""

    def __init__(self, job: str):
        self.slug = f"job-{job}-music"
        self.dir = os.path.join(ROOT, "jobs", job)
        self.audit_dir = os.path.join(self.dir, "music")
        self.sheets = self.audit_dir
        self.cache = os.path.join(CACHE, self.slug)
        self.frames_dir = os.path.join(self.cache, "frames")
        self.stems_dir = os.path.join(self.cache, "stems")
        for d in (self.audit_dir, self.cache):
            os.makedirs(d, exist_ok=True)
        self._facts = None
        self._small = None


def job_fps(job):
    p = os.path.join(ROOT, "studio", "src", "jobs", job, "timing.ts")
    if os.path.exists(p):
        m = re.search(r"export const FPS\s*=\s*([\d.]+)", open(p).read())
        if m:
            return float(m.group(1))
    return 30.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("track")
    ap.add_argument("--job", required=True)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not os.path.isdir(os.path.join(ROOT, "jobs", a.job)):
        sys.exit(f"no jobs/{a.job} (atlas new {a.job} first)")
    fps = a.fps or job_fps(a.job)
    e = TrackEntry(a.job)
    if a.force or not os.path.exists(e.audio) or (e.has("facts") and e.load("facts").get("source") != os.path.abspath(a.track)):
        for st in ("facts", "beats", "music"):
            if e.has(st):
                os.remove(e.path(st))
        run(["ffmpeg", "-v", "error", "-y", "-i", a.track, "-vn", "-ac", "2", "-ar", "48000", e.audio])
    dur = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", e.audio]).strip())
    facts = {"source": os.path.abspath(a.track), "fps": fps, "frames": int(round(dur * fps)), "duration_s": round(dur, 4),
             "width": 0, "height": 0, "cache_source": e.audio, "audio": {"sample_rate": 48000, "channels": 2, "duration_s": dur}}
    if e.has("facts") and e.load("facts").get("fps") != fps:
        for st in ("beats", "music"):
            if e.has(st):
                os.remove(e.path(st))
    e.save("facts", facts)
    e._facts = facts
    for st, mod in (("beats", beats_stage), ("music", music_stage)):
        if not e.has(st):
            log(f"[{st}]")
            mod.run(e)
    write_md(e, a.job, facts)


def write_md(e, job, facts):
    b, m = e.load("beats"), e.load("music")
    fps = facts["fps"]
    L = [f"# {job}: soundtrack", "",
         f"`{os.path.basename(facts['source'])}`, {facts['duration_s']} s = {facts['frames']} frames at {fps:g} fps "
         f"(measured by `atlas music`; sections are judged).", ""]
    if "frames_per_beat" not in b:
        L += ["No steady beat found (ambient, speech or silence). Time the film to sections and loudness instead.", ""]
    else:
        L += ["## Grid", "",
              f"- {b['bpm']} BPM = **{b['frames_per_beat']} frames per beat**, {b.get('beats_per_bar') or '?'} beats per bar.",
              f"- First beat at frame {b['first_beat_frame']}; grid offset {b['grid_offset_frame']}; "
              f"residual max {b['grid_residual_frames']['max']} f ({'straight, on a click' if b['on_a_click'] else 'drifts: use the grids below or snap to beat_frames'}).",
              "", "For timing.ts:", "", "```ts",
              f"export const GRID = makeGrid({{ framesPerBeat: {b['frames_per_beat']}, offset: {b['first_beat_frame']}, beatsPerBar: {b.get('beats_per_bar') or 4} }});",
              "```", ""]
        if len(b.get("grids", [])) > 1:
            L += ["**The track changes tempo or is edited**, so the single grid above drifts. One grid per stretch "
                  "(split points good to about ±3 beats; periods are accurate):", "",
                  "| from frame | to frame | beats | frames/beat | BPM |", "|---|---|---|---|---|"]
            L += [f"| {g['from_frame']} | {g['to_frame']} | {g['beats']} | {g['frames_per_beat']} | {g['bpm']} |" for g in b["grids"]]
            L += ["", "```ts"]
            L += [f"export const GRID_{i + 1} = makeGrid({{ framesPerBeat: {g['frames_per_beat']}, offset: {g['from_frame']}, "
                  f"beatsPerBar: {b.get('beats_per_bar') or 4} }}); // frames {g['from_frame']:.0f}-{g['to_frame']:.0f}"
                  for i, g in enumerate(b["grids"])]
            L += ["```", ""]
        d = b.get("downbeat_frames") or []
        if d:
            L += ["Downbeats (bar starts), frames: " + ", ".join(f"{x:.0f}" for x in d[:64]) + (" …" if len(d) > 64 else ""), ""]
    L += ["## Sections (judged from level)", "", "| from | to | seconds | bars | level vs loudest | label |", "|---|---|---|---|---|---|"]
    L += [f"| {s['start_frame']:.0f} | {s['end_frame']:.0f} | {s['seconds']} | {s['bars']} | {s['level_vs_loudest_db']} dB | {s['label']} |"
          for s in m.get("sections", [])]
    L += ["", f"Loudness: {m.get('integrated_lufs')} LUFS integrated, peak {m.get('sample_peak_dbfs')} dBFS, "
          f"audible until frame {m.get('audible_until_frame')}.", ""]
    out = os.path.join(e.dir, "MUSIC.md")
    with open(out, "w") as fh:
        fh.write("\n".join(L))
    log(f"wrote {os.path.relpath(out, ROOT)}")
    print(json.dumps({"bpm": b.get("bpm"), "frames_per_beat": b.get("frames_per_beat"), "first_beat_frame": b.get("first_beat_frame")}))


if __name__ == "__main__":
    main()
