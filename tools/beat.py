"""beat.py <audio.wav> [fps=24000/1001] [min_bpm=70] [max_bpm=180]
Measures the music's beat grid in video frames.

A single tempo estimate is often off by 1-3 BPM, which drifts by several frames
over 30 seconds. So this scans every tempo in range, scores how well a grid of
that period lines up with the onset strength across the whole track, then
refines the winner with a straight-line fit through the onsets that sit on it.
Prints frames-per-beat, BPM, the grid offset and the fit error, then onset
frames (likely sound-effect hits) and where the audio goes silent."""
import sys
from fractions import Fraction

import librosa
import numpy as np

if len(sys.argv) < 2:
    sys.exit(__doc__)
fps = float(Fraction(sys.argv[2])) if len(sys.argv) > 2 else 24000 / 1001
lo_bpm = float(sys.argv[3]) if len(sys.argv) > 3 else 70
hi_bpm = float(sys.argv[4]) if len(sys.argv) > 4 else 180
y, sr = librosa.load(sys.argv[1], sr=22050, mono=True)
hop = 128
env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
env = env / (env.max() or 1)
t_env = np.arange(len(env)) * hop / sr
dur = len(y) / sr

guess = float(np.atleast_1d(librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop)[0])[0])


def score(period_s, phase_s):
    ts = np.arange(phase_s, dur, period_s)
    return np.interp(ts, t_env, env).mean()


best = (-1, 0, 0)
for bpm in np.arange(lo_bpm, hi_bpm, 0.05):
    p = 60 / bpm
    for ph in np.linspace(0, p, 48, endpoint=False):
        s = score(p, ph)
        if s > best[0]:
            best = (s, p, ph)
_, p, ph = best
for _ in range(2):  # local refinement
    cands = [(score(pp, qq), pp, qq) for pp in np.linspace(p * 0.998, p * 1.002, 41)
             for qq in np.linspace(ph - 0.02, ph + 0.02, 41)]
    _, p, ph = max(cands)

on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, units="time", delta=0.08)
k = np.round((on - ph) / p)
near = np.abs(on - (ph + k * p)) < 0.06
if near.sum() >= 4:
    slope, icpt = np.polyfit(k[near], on[near], 1)
    p, ph = slope, icpt
    err = np.abs(on[near] - (ph + k[near] * p)) * fps
else:
    err = np.array([np.nan])
period_f = p * fps
offset_f = (ph * fps) % period_f
print(f"librosa's own tempo guess: {guess:.2f} BPM (often a little off; not used)")
print(f"grid: {period_f:.4f} frames per beat = {60 / p:.2f} BPM, first beat at frame {offset_f:.3f}")
print(f"onsets on the grid: {int(near.sum())} of {len(on)}; error mean {np.nanmean(err):.2f}f, max {np.nanmax(err):.2f}f")
print("  (if the BPM looks half or double what you hear, rerun with a narrower min/max)")
print("in TypeScript:  export const BEAT = %.4f; export const BEAT_OFFSET = %.3f;" % (period_f, offset_f))
print("onset frames (hits, cuts, risers landing):", [int(round(o * fps)) for o in on])

rms = librosa.feature.rms(y=y, hop_length=512)[0]
db = 20 * np.log10(np.maximum(rms, 1e-9) / max(rms.max(), 1e-9))
loud = np.nonzero(db > -45)[0]
total = dur * fps
if len(loud):
    last = (loud[-1] + 1) * 512 / sr * fps
    print(f"audible until frame {last:.0f} of {total:.0f}" + ("  (silent tail: stop your music there too)" if total - last > fps else ""))
print("loudness per 24 frames (dB below peak; use it for section levels):")
cells = []
for f in range(0, int(total), 24):
    i0, i1 = int(f / fps * sr / 512), int((f + 24) / fps * sr / 512)
    cells.append(f"{f}:{db[i0:max(i1, i0 + 1)].mean():.0f}")
print("  " + " ".join(cells))
