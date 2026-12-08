"""Stage `voice`: voiceover or lyrics with word timings, from the Demucs vocals
stem, with Whisper large-v3-turbo on Apple Silicon (mlx-whisper).
Skipped when the vocals stem is near silent. Flags likely singing (long, steady
pitched notes) so lyrics aren't read as a voiceover script."""
from __future__ import annotations

import os

import numpy as np

from .core import Entry, log, r

MODEL = "mlx-community/whisper-large-v3-turbo"


def run(e: Entry):
    stems = e.load("stems", {})
    voc = (stems.get("stems") or {}).get("vocals")
    path = e.stem("vocals") if os.path.exists(e.stem("vocals")) else None
    if not path or not voc:
        e.save("voice", {"skipped": "no vocals stem"})
        return
    present_s = sum(b - a for a, b in voc["present_spans_s"])
    if present_s < 1.5:
        e.save("voice", {"skipped": f"vocals present for only {present_s:.1f} s", "present_spans_s": voc["present_spans_s"]})
        log("  no voice")
        return
    import librosa
    import mlx_whisper
    fps = e.fps
    y, sr = librosa.load(path, sr=16000, mono=True)
    log(f"  Whisper on {present_s:.1f} s of vocals")
    out = mlx_whisper.transcribe(y, path_or_hf_repo=MODEL, word_timestamps=True, condition_on_previous_text=False,
                                 hallucination_silence_threshold=1.0)
    segs, words = [], []
    db = np.array([v if v is not None else -120 for v in voc["db_per_half_second"]])

    def audible(t0, t1):
        a, b = int(t0 / 0.5), max(int(t0 / 0.5) + 1, int(np.ceil(t1 / 0.5)))
        return float(np.max(db[a:b])) > -30 if a < len(db) else False

    dropped = []
    for s in out.get("segments", []):
        # Whisper invents text over silence and music ("Thank you.", "Thanks
        # for watching"); keep only segments where the vocals stem is audible.
        if s.get("no_speech_prob", 0) > 0.6 or not audible(s["start"], s["end"]):
            dropped.append(s["text"].strip())
            continue
        segs.append({"start_frame": r(s["start"] * fps, 1), "end_frame": r(s["end"] * fps, 1), "text": s["text"].strip(),
                     "no_speech_prob": r(s.get("no_speech_prob", 0), 3)})
        for w in s.get("words", []):
            words.append({"word": w["word"].strip(), "start_frame": r(w["start"] * fps, 1), "end_frame": r(w["end"] * fps, 1),
                          "p": r(w.get("probability", 0), 3)})
    # sung or spoken: singing holds pitched notes much longer than speech
    f0, vf, _ = librosa.pyin(y, fmin=70, fmax=900, sr=16000, frame_length=1024, hop_length=320)
    runs, cur = [], 0
    for v in vf:
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    med_note_s = float(np.median(runs)) * 320 / 16000 if runs else 0
    sung = med_note_s > 0.25
    wpm = None
    if words:
        span = (words[-1]["end_frame"] - words[0]["start_frame"]) / fps
        wpm = r(len(words) / span * 60, 1) if span > 0 else None
    e.save("voice", {"model": MODEL, "language": out.get("language"), "likely_sung": sung,
                     "median_voiced_run_s": r(med_note_s, 3), "words_per_minute": wpm,
                     "segments": segs, "words": words, "dropped_as_hallucination": dropped,
                     "note": "Timings are Whisper word timestamps (good to ~2-3 frames at 24-30 fps)."})
    log(f"  {len(words)} words, {'sung' if sung else 'spoken'}, language {out.get('language')}")
