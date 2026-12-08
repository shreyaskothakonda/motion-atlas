"""Stage `stems`: split the soundtrack with Demucs (htdemucs) into drums, bass,
other and vocals, then measure how present each one is over time.
Later stages hunt sound effects in drums+other and transcribe the vocals."""
from __future__ import annotations

import os

import numpy as np
import soundfile as sf

from .core import Entry, log, r, segments, torch_device


def _db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def run(e: Entry):
    if not e.facts.get("audio"):
        e.save("stems", {"skipped": "no audio stream"})
        return
    names = ["drums", "bass", "other", "vocals"]
    if not all(os.path.exists(e.stem(nm)) for nm in names):
        import torch
        from demucs.api import Separator
        wav, sr = sf.read(e.audio, always_2d=True, dtype="float32")
        dev = torch_device()
        for attempt in (dev, "cpu"):
            try:
                log(f"  Demucs htdemucs on {attempt}")
                sep = Separator(model="htdemucs", device=attempt, progress=False)
                if sr != sep.samplerate:
                    import soxr
                    wav = soxr.resample(wav, sr, sep.samplerate)
                    sr = sep.samplerate
                _, out = sep.separate_tensor(torch.from_numpy(wav.T.copy()), sr)
                break
            except Exception as ex:  # MPS can lack an op; CPU always works
                if attempt == "cpu":
                    raise
                log(f"  {attempt} failed ({type(ex).__name__}); retrying on CPU")
        for nm, t in out.items():
            sf.write(e.stem(nm), t.cpu().numpy().T, sr)
    # presence per stem, per half second, in dB below the loudest moment of the mix
    mix, sr = sf.read(e.audio, always_2d=True, dtype="float32")
    hop = int(sr * 0.5)

    def blocks(x):
        m = x.mean(axis=1)
        nb = len(m) // hop
        return np.sqrt((m[: nb * hop].reshape(nb, hop) ** 2).mean(axis=1) + 1e-12)

    ref = blocks(mix).max()
    res = {"model": "htdemucs", "block_s": 0.5, "stems": {}}
    for nm in names:
        x, ssr = sf.read(e.stem(nm), always_2d=True, dtype="float32")
        if ssr != sr:
            import soxr
            x = soxr.resample(x, ssr, sr)
        b = blocks(x)
        db = _db(b / ref)
        present = db > -30
        spans = [(r(a * 0.5, 2), r((bb + 1) * 0.5, 2)) for a, bb in segments(present, min_len=2, join=1)]
        res["stems"][nm] = {
            "energy_share_pct": None,
            "db_per_half_second": [r(v, 1) for v in db],
            "present_pct": r(100 * float(present.mean()), 1),
            "present_spans_s": spans,
            "_e": float((x ** 2).sum()),
        }
    tot = sum(v["_e"] for v in res["stems"].values()) or 1
    for v in res["stems"].values():
        v["energy_share_pct"] = r(100 * v.pop("_e") / tot, 1)
    e.save("stems", res)
    log("  " + ", ".join(f"{k} {v['energy_share_pct']}%" for k, v in res["stems"].items()))
