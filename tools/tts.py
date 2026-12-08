"""atlas tts <job> [--only N]   voice-over with Kokoro TTS (local, free, nothing leaves the Mac).

Reads jobs/<job>/vo.json:
  { "voice": "af_heart", "speed": 1.0, "lang": "a", "fps": 30,
    "lines": [ { "at": 0.5, "text": "One short sentence per line." } ] }
Writes, for each line, jobs/<job>/assets/voice/vo-NN.wav (48 kHz mono), then
jobs/<job>/out/<job>.vtt (WebVTT, timed from the real audio lengths), and prints the
`voice.lines` array (text, file, from, frames) to paste into the composition's defaultProps.

Voices: af_heart (default), af_bella, af_nicole, am_michael, am_fenrir, bf_emma, bm_george ...
lang: "a" American English, "b" British English. First run downloads the model (~330 MB).
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
A = Path(__file__).resolve().parent.parent
SR = 24000


def ts(s):
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def main():
    ap = argparse.ArgumentParser(description="Kokoro voice-over for a job")
    ap.add_argument("job")
    ap.add_argument("--only", type=int, help="regenerate only line N (1-based)")
    a = ap.parse_args()
    J = A / "jobs" / a.job
    v = json.loads((J / "vo.json").read_text())
    fps, voice, speed = v["fps"], v.get("voice", "af_heart"), v.get("speed", 1.0)

    import numpy as np, soundfile as sf
    from kokoro import KPipeline
    pipe = KPipeline(lang_code=v.get("lang", voice[0]), repo_id="hexgrad/Kokoro-82M")

    (J / "assets/voice").mkdir(parents=True, exist_ok=True)
    (J / "out").mkdir(exist_ok=True)
    vtt, props, lines = ["WEBVTT", ""], [], v["lines"]
    for i, l in enumerate(lines):
        rel = f"voice/vo-{i + 1:02d}.wav"
        wav = J / "assets" / rel
        if a.only is None or a.only == i + 1 or not wav.exists():
            audio = np.concatenate([np.asarray(chunk.audio) for chunk in pipe(l["text"], voice=voice, speed=speed)])
            with tempfile.NamedTemporaryFile(suffix=".wav") as t:
                sf.write(t.name, audio, SR)
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", t.name, "-ar", "48000", "-ac", "1",
                                "-c:a", "pcm_s16le", str(wav)], check=True)
        d = sf.info(str(wav)).duration
        nxt = lines[i + 1]["at"] if i + 1 < len(lines) else float("inf")
        if l["at"] + d > nxt - 0.15:
            print(f"warning: line {i + 1} ({d:.2f} s) runs into line {i + 2}", file=sys.stderr)
        vtt += [str(i + 1), f"{ts(l['at'])} --> {ts(l['at'] + d)}", l["text"], ""]
        props.append({"text": l["text"], "file": rel, "from": round(l["at"] * fps), "frames": int(d * fps) + 1})
    out = J / "out" / f"{a.job}.vtt"
    out.write_text("\n".join(vtt))
    print(f"{out}", file=sys.stderr)
    print(json.dumps(props, ensure_ascii=False))


if __name__ == "__main__":
    main()
