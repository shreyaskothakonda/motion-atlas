"""check.py <job> [--full] [--force]

Audits a job's render (jobs/<job>/out/<job>.mp4) with the same pipeline as a
reference, then checks it two ways and writes jobs/<job>/CHECK.md:

1. Against the plan (jobs/<job>/plan.json): every planned shot boundary vs
   the cut the auditor actually finds, in frames. Cuts more than 1 frame off,
   missing or extra are flagged.
2. Against the references named in plan.json: pace (average shot, cuts per
   minute), how cuts sit on the beat, tempo and look, side by side.

The render's audit lives in jobs/<job>/check/ (never in the library).
Default skips the slow stages (voice, elements, text); --full runs them too.
Re-rendered? It notices the mp4 is newer and re-audits.
"""
import argparse
import importlib
import json
import os
import shutil
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas.core import CACHE, ROOT, Entry, log  # noqa: E402
from atlas.ingest import run_stage as ingest  # noqa: E402

FAST = ["facts", "shots", "stems", "beats", "music", "sfx", "camera", "look", "sync", "report"]
FULL = ["facts", "shots", "stems", "beats", "music", "sfx", "voice", "camera", "elements", "text", "look", "sync", "report"]


class RenderEntry(Entry):
    def __init__(self, job: str):
        self.slug = f"job-{job}-render"
        self.dir = os.path.join(ROOT, "jobs", job, "check")
        self.audit_dir = os.path.join(self.dir, "audit")
        self.sheets = os.path.join(self.dir, "sheets")
        self.cache = os.path.join(CACHE, self.slug)
        self.frames_dir = os.path.join(self.cache, "frames")
        self.stems_dir = os.path.join(self.cache, "stems")
        for d in (self.audit_dir, self.sheets, self.frames_dir, self.stems_dir):
            os.makedirs(d, exist_ok=True)
        self._facts = None
        self._small = None


def j(e, st):
    d = e.load(st, {}) if e.has(st) else {}
    return {} if d.get("error") or d.get("skipped") else d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    jd = os.path.join(ROOT, "jobs", a.job)
    mp4 = os.path.join(jd, "out", f"{a.job}.mp4")
    if not os.path.exists(mp4):
        sys.exit(f"no render at {mp4} (atlas render {a.job})")
    plan = json.load(open(os.path.join(jd, "plan.json")))

    e = RenderEntry(a.job)
    stale = e.has("facts") and os.path.getmtime(mp4) > os.path.getmtime(e.path("facts"))
    if a.force or stale:
        log("render changed: re-auditing from scratch")
        shutil.rmtree(e.dir, ignore_errors=True)
        shutil.rmtree(e.cache, ignore_errors=True)
        e = RenderEntry(a.job)
    for st in FULL if a.full else FAST:
        if e.has(st) and "error" not in e.load(st) and st != "report":
            continue
        log(f"[{st}]")
        try:
            if st == "facts":
                ingest(e, mp4)
            else:
                importlib.import_module(f"atlas.{st}").run(e)
        except Exception as ex:
            traceback.print_exc()
            e.save(st, {"error": f"{type(ex).__name__}: {ex}"})
    write(e, a.job, jd, plan)


def write(e, job, jd, plan):
    sh, sy, bt, lk = j(e, "shots"), j(e, "sync"), j(e, "beats"), j(e, "look")
    fps = e.fps
    L = [f"# {job}: render check", "", f"Render `out/{job}.mp4` audited at {fps:g} fps; full audit in `check/AUDIT.md`.", ""]

    # 1. plan vs render
    trans = sh.get("transitions", [])
    shots = plan.get("shots", [])
    L += ["## Cuts: plan vs render", "", "| shot | planned start | planned in | found | offset | |", "|---|---|---|---|---|---|"]
    used, bad = set(), 0
    for s in shots[1:]:
        p = s["from"]
        best = None
        for i, t in enumerate(trans):
            off = (t["start"] - p) if not (t["start"] <= p <= t["end"] + 1) else 0
            if best is None or abs(off) < abs(best[1]):
                best = (i, off)
        tin = s.get("transition_in", "cut")
        if best is None or abs(best[1]) > 6:
            L.append(f"| {s['id']} | {p} | {tin} | — | — | **missing** |")
            bad += 1
            continue
        t = trans[best[0]]
        used.add(best[0])
        ok = abs(best[1]) <= 1
        bad += not ok
        found = f"{t['type']} {t['start']}" + (f"–{t['end']}" if t["frames"] > 1 else "")
        L.append(f"| {s['id']} | {p} | {tin} | {found} | {best[1]:+d} | {'ok' if ok else '**off**'} |")
    extra = [t for i, t in enumerate(trans) if i not in used]
    L += [""]
    if extra:
        L += ["Unplanned picture changes the auditor found (check with `atlas peek` on the render's frames; "
              "flashes inside a shot can read as cuts): " + ", ".join(f"{t['type']} {t['start']}" for t in extra), ""]
    L += [f"**{bad} of {max(len(shots) - 1, 0)} planned boundaries need a look.**" if bad else "All planned boundaries land within ±1 frame.", ""]

    # 2. render vs references
    refs = [r_["slug"] for r_ in plan.get("references", []) if os.path.isdir(os.path.join(ROOT, "videos", r_["slug"]))]

    def row(label, f):
        vals = [f(e)] + [f(Entry(s)) for s in refs]
        return f"| {label} | " + " | ".join("—" if v is None else str(v) for v in vals) + " |"

    def cut_beat(x):
        s = j(x, "sync").get("summary", {}).get("cut")
        return f"{s['on_beat_pct']}% ({s['lead_or_lag']})" if s else None

    if refs:
        L += ["## Render vs references", "", "| | render | " + " | ".join(refs) + " |", "|---|" + "---|" * (len(refs) + 1)]
        L += [row("fps", lambda x: j(x, "facts").get("fps_rational")),
              row("duration s", lambda x: j(x, "facts").get("duration_s")),
              row("shots", lambda x: j(x, "shots").get("summary", {}).get("shots")),
              row("avg shot s", lambda x: j(x, "shots").get("summary", {}).get("avg_shot_s")),
              row("cuts / min", lambda x: j(x, "shots").get("summary", {}).get("cuts_per_minute")),
              row("transition types", lambda x: j(x, "shots").get("summary", {}).get("types")),
              row("moving %", lambda x: j(x, "shots").get("summary", {}).get("moving_pct")),
              row("BPM", lambda x: j(x, "beats").get("bpm")),
              row("cuts on the beat", cut_beat),
              row("median luma", lambda x: j(x, "look").get("summary", {}).get("median_luma")),
              row("saturation", lambda x: j(x, "look").get("summary", {}).get("saturation")),
              row("dark share %", lambda x: j(x, "look").get("summary", {}).get("dark_share_pct"))]
        L += ["", "Pace and beat-lock should sit near what the plan borrowed; content, colour and type are the brief's, not the reference's.", ""]
    if bt:
        L += [f"Render tempo read back: {bt.get('bpm')} BPM = {bt.get('frames_per_beat')} f/beat (plan grid: "
              f"{plan.get('grid', {}).get('framesPerBeat')}).", ""]
    if sy.get("summary"):
        L += ["## Sync in the render", "", "| event | count | on beat | median offset (f) |", "|---|---|---|---|"]
        L += [f"| {k} | {v['count']} | {v['on_beat_pct']}% | {v['median_offset_frames']} |" for k, v in sy["summary"].items()]
        L += [""]
    failed = [st for st in FULL if e.has(st) and "error" in e.load(st)]
    if failed:
        L += [f"Stages that failed on the render: {', '.join(failed)}.", ""]
    out = os.path.join(jd, "CHECK.md")
    open(out, "w").write("\n".join(L))
    log(f"wrote {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
