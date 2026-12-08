"""pack.py [--sheets]        library -> export/motion-atlas/   (Project knowledge)
   pack.py --job <name>      one job  -> export/jobs/<name>/   (attach to the chat)

Library pack: INDEX.md, patterns/*.md, each entry's AUDIT.md, SKILL.md and
PROMPT.md (--sheets adds their PNG charts), and studio-reference.md: the
shared Remotion helpers and the job template, so the assistant writes code against
the real API. Re-upload after each new audit, replacing older copies.

Job pack: whatever the job has so far (brief.md, MUSIC.md, plan.md,
plan.json, CHECK.md, board.png) plus code.md, the job's current
composition in the `=== path ===` format that `atlas apply` reads back.
"""
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas.core import ROOT, VIDEOS  # noqa: E402


def bundle(paths, title, note):
    """Files as one markdown doc of `=== path ===` sections (what atlas apply reads)."""
    out = [f"# {title}", "", note, "", "````text"]
    for p in paths:
        out += [f"=== {os.path.relpath(p, ROOT)} ===", open(p).read().rstrip("\n")]
    out += ["````", ""]
    return "\n".join(out)


def library(sheets):
    out = os.path.join(ROOT, "export", "motion-atlas")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    n = 0
    for p in [os.path.join(ROOT, "INDEX.md")] + sorted(glob.glob(os.path.join(ROOT, "patterns", "*.md"))):
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, ("patterns--" if "/patterns/" in p else "") + os.path.basename(p)))
            n += 1
    for d in sorted(glob.glob(os.path.join(VIDEOS, "*"))):
        slug = os.path.basename(d)
        for name in ("AUDIT.md", "SKILL.md", "PROMPT.md"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(out, f"{slug}--{name}"))
                n += 1
        if sheets:
            for p in glob.glob(os.path.join(d, "sheets", "*.png")):
                shutil.copy2(p, os.path.join(out, f"{slug}--{os.path.basename(p)}"))
                n += 1
    s = os.path.join(ROOT, "studio")
    code = (sorted(glob.glob(os.path.join(s, "src", "lib", "*.ts")) + glob.glob(os.path.join(s, "src", "lib", "*.tsx"))) + [os.path.join(s, "src", "Root.tsx")]
            + sorted(glob.glob(os.path.join(s, "src", "jobs", "_template", "*")))
            + [os.path.join(ROOT, "templates", "brief.md"), os.path.join(ROOT, "templates", "plan.json")])
    with open(os.path.join(out, "studio-reference.md"), "w") as fh:
        fh.write(bundle(code, "Motion Atlas studio: shared code and job template",
                        "Remotion 4.0.548, React 19. `atlas new <name>` copies studio/src/jobs/_template/ to "
                        "studio/src/jobs/<name>/ (replacing __JOB__) and templates/*.json|md into jobs/<name>/. "
                        "Assets resolve through studio/public/<name> -> jobs/<name>/assets."))
    n += 1
    print(f"{n} files in {out}")
    print("Upload them to the Motion Atlas project's knowledge (replace older copies).")


def job(name):
    jd = os.path.join(ROOT, "jobs", name)
    if not os.path.isdir(jd):
        sys.exit(f"no jobs/{name}")
    out = os.path.join(ROOT, "export", "jobs", name)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    got = []
    for f in ("brief.md", "MUSIC.md", "plan.md", "plan.json", "CHECK.md"):
        p = os.path.join(jd, f)
        if os.path.exists(p):
            # .json -> .txt so any chat upload accepts it
            shutil.copy2(p, os.path.join(out, f.replace(".json", ".json.txt")))
            got.append(f)
    b = os.path.join(jd, "board", "board.png")
    if os.path.exists(b):
        shutil.copy2(b, os.path.join(out, "board.png"))
        got.append("board.png")
    c = os.path.join(ROOT, "studio", "src", "jobs", name)
    files = sorted(p for p in glob.glob(os.path.join(c, "**", "*"), recursive=True) if os.path.isfile(p))
    if files:
        with open(os.path.join(out, "code.md"), "w") as fh:
            fh.write(bundle(files, f"{name}: current composition", "Edit and return in the same `=== path ===` format for `atlas apply`."))
        got.append("code.md")
    # references named in the plan that the Project may not have yet
    try:
        refs = [r["slug"] for r in json.load(open(os.path.join(jd, "plan.json"))).get("references", [])]
    except Exception:
        refs = []
    for slug in refs:
        for nm in ("AUDIT.md", "SKILL.md"):
            p = os.path.join(VIDEOS, slug, nm)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(out, f"{slug}--{nm}"))
                got.append(f"{slug}--{nm}")
    print(f"{out}:")
    for g in got:
        print(f"  {g}")
    print("Attach these to the chat in the Motion Atlas project.")


if __name__ == "__main__":
    if "--job" in sys.argv:
        job(sys.argv[sys.argv.index("--job") + 1])
    else:
        library("--sheets" in sys.argv)
