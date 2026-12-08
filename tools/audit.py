"""audit.py <video file or URL> [--slug name] [--only a,b] [--skip a,b] [--force a,b|all]

Runs every stage of the auditor on one video and writes videos/<slug>/.
Stages run in order and skip themselves if their json already exists, so a
re-run only does what is missing. --force re-runs named stages (or all).

Stages:
  facts       container facts, frames, audio
  shots       cuts, soft transitions and their type, holds
  stems       Demucs stems (drums, bass, other, vocals) + presence per stem
  beats       beat and downbeat grid (beat_this), tempo, metre
  music       loudness (LUFS), song sections, silence, drops
  sfx         sound-effect hits, labelled with CLAP, risers
  voice       voiceover / lyrics with word timings (Whisper)
  camera      per-shot camera moves (zoom, pan, rotate) with fitted eases
  elements    per-element tracks (SAM 2): position, scale, opacity, eases, stagger
  text        on-screen text (Apple Vision OCR), reveal timing, size, closest font
  look        palette, grade, contrast, grain, vignette, sharpness per shot
  sync        how every event sits on the beat grid
  report      AUDIT.md, charts and contact sheets
"""
import argparse
import importlib
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas.core import Entry, VIDEOS, log  # noqa: E402
from atlas.ingest import run_stage as ingest, slug_for  # noqa: E402

ORDER = ["facts", "shots", "stems", "beats", "music", "sfx", "voice", "camera", "elements", "text", "look", "sync", "report"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file, URL, or an existing slug")
    ap.add_argument("--slug")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--force", default="")
    a = ap.parse_args()

    existing = os.path.isdir(os.path.join(VIDEOS, a.source)) and not os.path.exists(a.source)
    slug = a.slug or (a.source if existing else slug_for(a.source))
    e = Entry(slug)
    only = [s for s in a.only.split(",") if s]
    skip = [s for s in a.skip.split(",") if s]
    force = ORDER if a.force == "all" else [s for s in a.force.split(",") if s]
    log(f"auditing {slug} -> {e.dir}")
    failed = []
    for st in ORDER:
        if only and st not in only:
            continue
        if st in skip:
            continue
        if e.has(st) and "error" not in e.load(st) and st not in force and st != "report":
            log(f"[{st}] done already")
            continue
        log(f"[{st}]")
        t0 = time.time()
        try:
            if st == "facts":
                if existing and not e.has("facts"):
                    raise SystemExit("no facts for this slug; pass the video file or URL")
                ingest(e, e.load("facts")["source"] if existing else a.source)
            else:
                importlib.import_module(f"atlas.{st}").run(e)
        except SystemExit:
            raise
        except Exception as ex:  # keep going; the report lists what failed
            failed.append(st)
            traceback.print_exc()
            e.save(st, {"error": f"{type(ex).__name__}: {ex}"})
        log(f"[{st}] {time.time() - t0:.1f}s")
    if failed:
        log(f"stages that failed: {', '.join(failed)} (see their json)")
    log(f"done: {e.dir}")


if __name__ == "__main__":
    main()
