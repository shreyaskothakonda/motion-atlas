"""compare.py <reference-slug> <render-slug>
Puts a render's audit next to its reference's: pace, music grid, sync, eases,
look. Then pairs every reference cut with the render's nearest one and flags
anything over +/-1 frame (scaled when the frame rates differ).
Audit your render first:  atlas audit out/video.mp4 --slug my-render"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas.core import Entry, die  # noqa: E402


def j(e, st):
    d = e.load(st, {})
    return {} if d.get("error") or d.get("skipped") else d


if len(sys.argv) < 3:
    die(__doc__)
A, B = Entry(sys.argv[1]), Entry(sys.argv[2])
fa, fb = j(A, "facts"), j(B, "facts")
k = fb["fps"] / fa["fps"]
rows = [
    ("fps", fa["fps_rational"], fb["fps_rational"]),
    ("duration s", fa["duration_s"], fb["duration_s"]),
]
for st, key in (("shots", "shots"), ("shots", "avg_shot_s"), ("shots", "cuts_per_minute"), ("shots", "moving_pct")):
    rows.append((key, j(A, st).get("summary", {}).get(key), j(B, st).get("summary", {}).get(key)))
rows.append(("transitions", j(A, "shots").get("summary", {}).get("types"), j(B, "shots").get("summary", {}).get("types")))
rows.append(("bpm", j(A, "beats").get("bpm"), j(B, "beats").get("bpm")))
rows.append(("LUFS", j(A, "music").get("integrated_lufs"), j(B, "music").get("integrated_lufs")))
sa, sb = j(A, "sync").get("summary", {}), j(B, "sync").get("summary", {})
for ev in sorted(set(sa) | set(sb)):
    rows.append((f"{ev} on beat %", (sa.get(ev) or {}).get("on_beat_pct"), (sb.get(ev) or {}).get("on_beat_pct")))
la, lb = j(A, "look").get("summary", {}), j(B, "look").get("summary", {})
for key in ("median_luma", "contrast_p95_p5", "saturation", "warmth_b"):
    rows.append((key, la.get(key), lb.get(key)))
w = max(len(r[0]) for r in rows)
print(f"{'':{w}}  {A.slug:>24}  {B.slug:>24}")
for name, a, b in rows:
    print(f"{name:{w}}  {str(a):>24}  {str(b):>24}")
ca = [t["start"] for t in j(A, "shots").get("transitions", [])]
cb = [t["start"] for t in j(B, "shots").get("transitions", [])]
if ca and cb:
    print("\nboundaries (reference -> render, in render frames):")
    for f in ca:
        g = f * k
        n = min(cb, key=lambda x: abs(x - g))
        flag = "" if abs(n - g) <= 1 else "   <-- off by more than 1"
        print(f"  {f:5d} -> {n:5d} ({n - g:+.1f}){flag}")
