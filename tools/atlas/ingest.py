"""Stage `facts`: get the video in and measure the container.

Accepts a local file or a URL (yt-dlp). Records exact fps as a rational,
checks for variable frame rate, extracts every frame (JPEG q2) and the audio
(48 kHz stereo WAV)."""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
from fractions import Fraction

from .core import Entry, log, run, r


def slug_for(src: str) -> str:
    base = os.path.splitext(os.path.basename(src.rstrip("/")))[0] if not re.match(r"https?://", src) else src
    if re.match(r"https?://", src):
        base = re.sub(r"^https?://(www\.)?", "", src)
    s = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")
    return s[:48] or "video"


def fetch(e: Entry, src: str) -> str:
    """Copy or download the source into cache/<slug>/source.<ext>."""
    have = glob.glob(os.path.join(e.cache, "source.*"))
    if have:
        return have[0]
    if re.match(r"https?://", src):
        log(f"  downloading {src}")
        run(["yt-dlp", "-f", "bv*+ba/b", "--merge-output-format", "mp4", "--no-playlist",
             "-o", os.path.join(e.cache, "source.%(ext)s"), src])
        got = glob.glob(os.path.join(e.cache, "source.*"))
        if not got:
            raise SystemExit("yt-dlp produced no file")
        return got[0]
    ext = os.path.splitext(src)[1] or ".mp4"
    dst = os.path.join(e.cache, "source" + ext)
    shutil.copy2(src, dst)
    return dst


def run_stage(e: Entry, src: str):
    local = fetch(e, src)
    with open(os.path.join(e.dir, "source.json"), "w") as fh:
        json.dump({"source": src, "cached_as": os.path.relpath(local, e.dir)}, fh, indent=1)

    probe = json.loads(run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", local]))
    v = next(s for s in probe["streams"] if s["codec_type"] == "video")
    a = next((s for s in probe["streams"] if s["codec_type"] == "audio"), None)
    rfr, afr = Fraction(v["r_frame_rate"]), Fraction(v.get("avg_frame_rate", "0/1") or "0/1")

    # frame timestamps: variable frame rate shows as uneven steps
    pts = [float(x) for x in run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                  "frame=pts_time", "-of", "csv=p=0", local]).replace(",", " ").split() if x.strip() not in ("", "N/A")]
    steps = [b - a_ for a_, b in zip(pts, pts[1:])]
    vfr = False
    if steps:
        exp = 1 / float(rfr)
        bad = sum(1 for s in steps if abs(s - exp) > exp * 0.25)
        vfr = bad > max(2, len(steps) * 0.01)

    if not glob.glob(os.path.join(e.frames_dir, "*.jpg")):
        log("  extracting frames")
        run(["ffmpeg", "-v", "error", "-y", "-i", local, "-fps_mode", "passthrough", "-q:v", "2",
             "-start_number", "0", os.path.join(e.frames_dir, "%05d.jpg")])
    n = len(glob.glob(os.path.join(e.frames_dir, "*.jpg")))
    if a and not os.path.exists(e.audio):
        log("  extracting audio")
        run(["ffmpeg", "-v", "error", "-y", "-i", local, "-vn", "-ac", "2", "-ar", "48000", e.audio])

    w, h = int(v["width"]), int(v["height"])
    sar = v.get("sample_aspect_ratio", "1:1")
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    facts = {
        "source": src,
        "cache_source": local,
        "fps": float(rfr),
        "fps_rational": f"{rfr.numerator}/{rfr.denominator}",
        "avg_fps": r(float(afr), 4) if afr else None,
        "variable_frame_rate": vfr,
        "frames": n,
        "frames_reported": int(v["nb_frames"]) if v.get("nb_frames", "").isdigit() else None,
        "duration_s": r(n / float(rfr), 4),
        "container_duration_s": r(float(probe["format"].get("duration", 0)), 4),
        "width": w, "height": h, "aspect": r(w / h, 4), "sample_aspect_ratio": sar, "rotation": rot,
        "video_codec": v.get("codec_name"), "pix_fmt": v.get("pix_fmt"), "color_space": v.get("color_space"),
        "video_bitrate": int(v["bit_rate"]) if v.get("bit_rate", "").isdigit() else None,
        "first_pts": r(pts[0], 5) if pts else None,
        "audio": None if not a else {
            "codec": a.get("codec_name"), "sample_rate": int(a.get("sample_rate", 0)), "channels": a.get("channels"),
            "start": r(float(a.get("start_time", 0) or 0), 5), "duration_s": r(float(a.get("duration", 0) or 0), 4),
        },
        "notes": [],
    }
    if vfr:
        facts["notes"].append("Variable frame rate: frame numbers are decode order, timings may drift. Re-encode to CFR for exact work.")
    if facts["frames_reported"] and facts["frames_reported"] != n:
        facts["notes"].append(f"Container reports {facts['frames_reported']} frames, {n} decoded.")
    if a and facts["first_pts"] is not None and abs(float(a.get("start_time", 0) or 0) - facts["first_pts"]) > 0.01:
        facts["notes"].append("Audio and video start at different times; sound timings are relative to the audio start.")
    e._facts = facts
    e.save("facts", facts)
    log(f"  {w}x{h} @ {facts['fps_rational']} ({facts['fps']:.3f} fps), {n} frames, {facts['duration_s']} s")
    _ = e.small  # build the diff cache now
