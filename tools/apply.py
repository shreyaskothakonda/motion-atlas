"""apply.py <job> [file]   (or: pbpaste | atlas apply <job>)

Writes the files from a chat reply into the job. The reply is one block
of sections, each starting with a header line:

    === studio/src/jobs/<job>/timing.ts ===
    ...file content...
    === jobs/<job>/plan.json ===
    ...

Paths are relative to motion-atlas/. Only these can be written:
  studio/src/jobs/<job>/**            the composition code
  jobs/<job>/plan.md, plan.json, brief.md
Anything else is refused. Existing files are backed up to
jobs/<job>/.history/<time>/ before being replaced. Prints what changed.
"""
import os
import re
import shutil
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HEAD = re.compile(r"^===\s*(\S+)\s*===\s*$")


def allowed(job, rel):
    rel = os.path.normpath(rel)
    if rel.startswith("..") or os.path.isabs(rel):
        return False
    if rel.startswith(f"studio/src/jobs/{job}/"):
        return True
    return rel in (f"jobs/{job}/plan.md", f"jobs/{job}/plan.json", f"jobs/{job}/brief.md")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    job = sys.argv[1]
    if not os.path.isdir(os.path.join(ROOT, "jobs", job)):
        sys.exit(f"no jobs/{job} (atlas new {job} first)")
    text = open(sys.argv[2]).read() if len(sys.argv) > 2 else sys.stdin.read()
    files, cur = {}, None
    for line in text.splitlines():
        m = HEAD.match(line)
        if m:
            cur = m.group(1)
            files[cur] = []
        elif cur is not None:
            files[cur].append(line)
    if not files:
        sys.exit("no '=== path ===' sections found: copy the whole code block from the reply")
    bad = [p for p in files if not allowed(job, p)]
    if bad:
        sys.exit("refused (outside this job): " + ", ".join(bad))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for rel, lines in files.items():
        # drop code-fence lines the copy may have picked up around a section
        while lines and lines[-1].strip() in ("", "```"):
            lines.pop()
        while lines and lines[0].strip().startswith("```"):
            lines.pop(0)
        body = "\n".join(lines) + "\n"
        dst = os.path.join(ROOT, rel)
        state = "new"
        if os.path.exists(dst):
            if open(dst).read() == body:
                print(f"  same     {rel}")
                continue
            bak = os.path.join(ROOT, "jobs", job, ".history", stamp, rel)
            os.makedirs(os.path.dirname(bak), exist_ok=True)
            shutil.copy2(dst, bak)
            state = "updated"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "w") as fh:
            fh.write(body)
        print(f"  {state:8} {rel}")
    print(f"next: atlas board {job} <frames>  (or atlas render {job}); backups in jobs/{job}/.history/")


if __name__ == "__main__":
    main()
