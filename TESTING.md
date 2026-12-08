# What the auditor was checked against

Two videos with known answers, run on 2026-12-02 (M4, 16 GB):

- **Film A:** a Remotion render whose source code gives every frame, position and easing curve exactly. 1920×1080, 50 fps, 44.9 s.
- **Film B:** a commercial reference, hand-measured frame by frame. 1920×1080, 23.976 fps, 35.0 s, animated partly on twos, mostly black backgrounds.

Use this file to decide how far to trust each stage.

## facts: exact

- Both videos: fps (as a rational), frame count, size and duration match ffprobe and the hand spec exactly.

## shots: cuts exact on clean edits, a first pass on motion graphics

- **Film A, hard cuts:** all 5 found at the exact frame (703, 1114, 1320, 1821, 2120), with no false cuts. Two of these (1114, 1821) open on fast motion, which is what the one-sided-spike rule exists for.
- **Film A, soft spans:** the blur into the big lines (524–538), the counter fade (1204–1211), project → board (1416–1433), and the closing fade to black (2232–2242; the source fades 2226–2245).
- **Film B:** 18 of the 25 hand-listed picture changes are found, as cuts, swaps or animated transitions. These include the break-apart reveal (79–81) and the whip into 388.
  - Missed: 95, 117, 137, 510, 602, 620, 690. Most are phrase swaps where the plain difference is only ~5 grey levels.
  - Extra "swaps" are real hard changes inside shots (fill swaps 405 and 418, glyph changes). They're kept apart from cuts.
- **Animation cadence:** Film B's on-twos stretch (284–341) is labelled "mixed". Film A (on ones) shows no false "twos".
- **Colour cuts (added 2026-12-02):** two cards of similar brightness but different hue (grey difference 2–4, histogram jump 1.0) were invisible to the grey tests. A colour rule now catches them (one-sided, histogram jump > 0.5). Re-run on both references: Film A unchanged (5/5); Film B unchanged except the 79–81 break-apart now reads as a cut at 81 (the hand spec's shot start). Film B's in-shot background colour shifts (337, 345; jump 0.41–0.44) stay below the threshold.
- **Conclusion:** always confirm boundaries by eye. The `video-audit` skill makes this a required step (`atlas peek`).

## beats: very accurate

- **Film B:** 11.992 frames/beat (119.96 BPM). Hand fit: 12.0019. One straight grid, residual max 0.47 f.
- **Film A:** the soundtrack is edited (two tempos spliced at 1320).
  - Grids measured: 25.65 f/beat (source 25.67) and 24.98 f/beat (source 25.00).
  - The split lands at frame 1394 instead of 1320. Split points are good to about ±3 beats; periods are exact.
  - The quiet breakdown (431–497) is reported as its own short grids, because the pulse really is irregular there.

## music

- **Film A:** the drop is found at frame 703, the exact frame the film cuts to dark. Section labels are judged from level and are rough.
- **Film B:** reported audible until frame 709; the hand spec has silence from 720. The −50 dB threshold calls the reverb tail silent.

## sfx: labels are best guesses

- **Film B:** the paper crumple at frame 531 is labelled at p = 0.99. The hand spec has "Scrap it" crumpling into a bin, 510–559.
- Most hits in music-led videos are drums (correctly labelled music, on the half-beat grid).

## voice

- **Film B:** the sung vocal chop is flagged `likely_sung`. Whisper's "Thank you." over the silent tail is dropped as a hallucination: segments must sit where the vocals stem is audible.

## camera: eases exact when the tracker holds

- **Film A pull-back:** measured 191–242 with bezier(0.636, 0.014, 0.344, 0.999). Source: 190–242 with `CAMERA` = (0.65, 0, 0.35, 1).
- **Film A end logo:** easeOutBack-like with 14% overshoot. Source: `POP` = (0.34, 1.56, 0.64, 1).
- **Weakness:** the 293–463 zoom-out is found only as 335–424, because the tracker loses its lock while clutter tiles pop in over the board. Camera confidence per shot is in the json.

## elements (SAM 2): accurate on clear moves, noisy elsewhere

Film A, measured against the source:

| Move | Frames: measured (source) | Ease: measured (source) |
|---|---|---|
| Logo pop | 704–721 (703–721) | bezier(.33, 1.65, .62, 1.01) ≈ easeOutBack (POP .34, 1.56, .64, 1) |
| Logo dock | 806–846 (806–846) | bezier(.649, −.005, .342, .978) (CAMERA .65, 0, .35, 1) |
| Render slide | 910–946 (909–949) | easeInOutCubic (CAMERA) |
| Product cards fade-in | starts exact, ends −3 to +5 | easeOutExpo/Quart/Quint (EXPO_OUT) |
| Card stagger | 12.67 f (12.835 f) | |

- **Runtime:** 584 s for 44.9 s at 50 fps. SAM 2.1-small tracks at 384 px because the Mac GPU has no fast attention; set `ATLAS_ELEMENTS_STRIDE=2` for long videos.
- **Shared motion:**
  - When the camera, or a group moving as one layer, moves many elements together, only the biggest element keeps the move (`group_leader`). The rest are tagged `camera_driven` and left out of eases, staggers, sync and patterns.
  - A camera move only claims element moves when two or more elements share it, and the camera stage flags moves held by points covering less than 25% of the frame as `likely_element`. This is what stops a logo on an empty frame from reading as a camera push.
- **Weaknesses:**
  - Opacity is approximate: it's relative to the key frame and is disturbed by things passing behind an element.
  - Ease-out tails can end a move up to 5 frames early.
  - Elements nested inside others on the key frame (cutouts inside cards) aren't tracked separately.
  - Rotation and scale jitter moves are marked `confidence: low`.

## text (Apple Vision OCR + font matching): timings and sizes exact on real type

Film A, measured against the source:

| Check | Source | Measured |
|---|---|---|
| "A beautiful render" word starts | 30 / 44 / 62 | 30 / 44 / 62 |
| "Usually leads…" word starts | 299 + 5 per word | 299, 304, 309, 314, 319, 324 |
| "The search can take longer" | 520 + 5 per word | 520 … 540 |
| "What if it does not have to?" | 642 / 656 / 672 (three runs) | 642 / 656 / 672 |
| Rise | 24 px, EXPO_OUT | 24.4–25 px; easeOutExpo/Quart |
| Sizes | 58 / 96 / 104 / 120 px | 58.5 / 95.3 / 104.2 / 119.5 px |
| Font, sans lines | Questrial | Questrial, score 0.93–0.97 |
| Font, serif words | Source Serif 4 Italic | Source Serif 4 Italic, score 0.97 (sizes 2–3% low) |

- **Runtime:** ~380 s cold (OCR is cached in `cache/<slug>/text_ocr.json`, ~300 s after that).
- **Weaknesses:**
  - Small UI text (under ~25 px) rarely gets a confident font: 109 of 148 items say "no confident match", which is correct but unhelpful.
  - Text riding a camera move gets slide/scale reveal labels from the camera.
  - Typed search queries aren't recognised as type-on.
  - The matcher can only name fonts in `fonts/` or the system, so drop the fonts you expect into `fonts/`.
