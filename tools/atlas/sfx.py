"""Stage `sfx`: sound-effect hits and risers.

Onsets are found in drums+other (Demucs), where effects end up, so bass and
vocals don't trigger them. Each hit gets a 1 s window labelled zero-shot by
CLAP (laion/clap-htsat-unfused) against a vocabulary of effect and music
sounds. A hit counts as an effect when an effect label beats every music
label; otherwise it's a music hit. Labels are best guesses: the report says so.

Risers: stretches of 0.4-4 s where level and brightness climb together and
end on a hit.
"""
from __future__ import annotations

import numpy as np
import soundfile as sf

from .core import Entry, log, r, torch_device

SFX = ["whoosh", "swoosh transition", "riser sweep", "impact hit", "deep boom", "mouse click", "button click", "pop",
       "bubble pop", "camera shutter", "typing on a keyboard", "digital glitch", "bell ding", "notification chime",
       "swipe", "paper crumple", "cash register", "finger snap", "beep", "reverse cymbal", "zap", "slide whistle",
       "sparkle shimmer", "record scratch", "tape stop"]
MUSIC = ["kick drum", "snare drum", "hi-hat", "drum fill", "bass note", "piano chord", "synth chord", "guitar strum",
         "cymbal crash", "clap", "music"]


def _emb(o):
    """transformers 5 returns an output object; older versions a tensor."""
    return o if hasattr(o, "norm") else o.pooler_output


def _load_mix(e: Entry):
    import os
    names = ["drums", "other"]
    if all(os.path.exists(e.stem(n)) for n in names):
        xs = [sf.read(e.stem(n), always_2d=True, dtype="float32") for n in names]
        sr = xs[0][1]
        x = sum(a[0] for a in xs).mean(axis=1)
        return x, sr, "drums+other stems"
    x, sr = sf.read(e.audio, always_2d=True, dtype="float32")
    return x.mean(axis=1), sr, "full mix (no stems)"


def run(e: Entry):
    if not e.facts.get("audio"):
        e.save("sfx", {"skipped": "no audio stream"})
        return
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor
    fps = e.fps
    x, sr, src = _load_mix(e)
    y = librosa.resample(x, orig_sr=sr, target_sr=48000) if sr != 48000 else x
    sr = 48000
    hop = 256
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, units="frames", delta=0.12, wait=int(0.08 * sr / hop))
    if len(on) == 0:
        e.save("sfx", {"source": src, "hits": [], "risers": []})
        return
    strength = env[on] / (env.max() or 1)
    keep = strength > 0.12
    on, strength = on[keep], strength[keep]
    times = librosa.frames_to_time(on, sr=sr, hop_length=hop)

    log(f"  CLAP on {len(on)} hits")
    dev = torch_device()
    model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(dev).eval()
    proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    labels = SFX + MUSIC
    with torch.no_grad():
        ti = proc(text=[f"the sound of a {l}" for l in labels], return_tensors="pt", padding=True)
        tf = _emb(model.get_text_features(**{k: v.to(dev) for k, v in ti.items()}))
        tf = tf / tf.norm(dim=-1, keepdim=True)
    clips = []
    for t in times:
        a = int(max(0, t - 0.05) * sr)
        clips.append(y[a:a + sr])
    probs = []
    with torch.no_grad():
        for i in range(0, len(clips), 16):
            ai = proc(audio=[c for c in clips[i:i + 16]], sampling_rate=sr, return_tensors="pt", padding=True)
            af = _emb(model.get_audio_features(**{k: v.to(dev) for k, v in ai.items()}))
            af = af / af.norm(dim=-1, keepdim=True)
            logits = (af @ tf.T) * model.logit_scale_a.exp()
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    P = np.vstack(probs)

    beats = e.load("beats", {})
    grid = np.array(beats.get("beat_frames") or [])
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    hits = []
    for i, (fr, t, st) in enumerate(zip(on, times, strength)):
        p = P[i]
        order = np.argsort(-p)
        s_best = max(range(len(SFX)), key=lambda j: p[j])
        m_best = max(range(len(SFX), len(labels)), key=lambda j: p[j])
        kind = "effect" if p[s_best] > p[m_best] * 1.15 else "music" if p[m_best] > p[s_best] * 1.15 else "unclear"
        # decay: until the level falls 20 dB below the hit's peak (max 2 s)
        pk = rms[fr:fr + 8].max() if fr < len(rms) else 0
        j = fr
        while j < len(rms) - 1 and j < fr + int(2 * sr / hop) and rms[j] > pk * 0.1:
            j += 1
        frame = t * fps
        off = None
        if len(grid):
            k = int(np.argmin(np.abs(grid - frame)))
            off = frame - grid[k]
        hits.append({
            "frame": r(frame, 1), "time_s": r(t, 3), "strength": r(st, 3), "kind": kind,
            "label": labels[s_best] if kind == "effect" else labels[m_best] if kind == "music" else labels[order[0]],
            "top3": [{"label": labels[j], "p": r(p[j], 3)} for j in order[:3]],
            "decay_frames": r((j - fr) * hop / sr * fps, 1),
            "beat_offset_frames": r(off, 2),
        })

    # risers: level and spectral centroid climbing together into a hit
    cen = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    risers = []
    for h in hits:
        if h["strength"] < 0.3:
            continue
        end = int(h["time_s"] * sr / hop)
        for dur in (4.0, 3.0, 2.0, 1.5, 1.0, 0.7, 0.4):
            a = end - int(dur * sr / hop)
            if a < 0:
                continue
            lv = 20 * np.log10(np.maximum(rms[a:end], 1e-6))
            cc = cen[a:end]
            if len(lv) < 8:
                continue
            idx = np.arange(len(lv))
            rl = np.corrcoef(idx, lv)[0, 1]
            rc = np.corrcoef(idx, cc)[0, 1]
            if rl > 0.85 and rc > 0.6 and lv[-4:].mean() - lv[:4].mean() > 8:
                risers.append({"start_frame": r(a * hop / sr * fps, 1), "end_frame": h["frame"], "seconds": dur,
                               "level_rise_db": r(float(lv[-4:].mean() - lv[:4].mean()), 1)})
                break
    eff = [h for h in hits if h["kind"] == "effect"]
    counts = {}
    for h in eff:
        counts[h["label"]] = counts.get(h["label"], 0) + 1
    on_beat = [h for h in eff if h["beat_offset_frames"] is not None and abs(h["beat_offset_frames"]) <= 1]
    e.save("sfx", {
        "source": src, "model": "laion/clap-htsat-unfused", "vocabulary": {"effects": SFX, "music": MUSIC},
        "hits": hits, "risers": risers,
        "summary": {"hits": len(hits), "effects": len(eff), "labels": counts,
                    "effects_on_beat_pct": r(100 * len(on_beat) / len(eff), 1) if eff else None, "risers": len(risers)},
        "note": "Effect labels are CLAP's best guess from a fixed vocabulary; check the important ones by ear.",
    })
    log(f"  {len(hits)} hits, {len(eff)} effects {counts}, {len(risers)} risers")
