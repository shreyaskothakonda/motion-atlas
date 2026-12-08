# Motion Atlas

Make new videos from reference videos. Share the references, say what you want, drop in your assets. Motion Atlas measures how the references are cut, timed and animated (to the frame, on the beat), plans your video on the same rhythm, builds it in Remotion, and checks the render against the plan and the references.

## Setup (once)

```bash
git clone https://github.com/shreyaskothakonda/motion-atlas.git && cd motion-atlas
```

```bash
./tools/setup.sh
```

```bash
cd studio && npm install
```

```bash
npx playwright install chromium
```

`setup.sh` needs `uv`, `ffmpeg` and `espeak-ng` (`brew install uv ffmpeg espeak-ng`). It builds a Python 3.12 venv; the models (about 3 GB, plus about 330 MB for the Kokoro voice) download the first time they're used. The studio needs Node 20+ and Google Chrome. The last line installs the headless Chromium that Playwright captures product footage with (run it in `studio/`).

## Default tools

| Job | Tool |
|---|---|
| Footage of a real app or website | Playwright + headless Chromium: a script per take clicks and types through the real product at human speed (`templates/capture.mjs`) |
| Build and render each video | Remotion (React): one composition per video in `studio/` |
| Final files | ffmpeg: H.264 web MP4 and poster (`atlas encode`) |
| Voice-over, only when you ask for one | Kokoro TTS, local and free (`atlas tts`), with WebVTT captions |

## Copy prompt

Open your coding agent in the `motion-atlas` folder and paste this, filling in the brackets:

```text
Make a new video with Motion Atlas.

Job name: [short-name, lowercase with hyphens]
References: [paths or links to 1-3 reference videos]
What to take from each: [e.g. cut rhythm from ref 1, type reveals from ref 2]
What the video is for: [product, audience, where it will run]
Format: [1920x1080 / 1080x1920 / 1080x1080], [length in seconds], [fps]
Copy: [every line of on-screen text, in order]
Assets: [paths to music, fonts, logo, images, footage]
Look: [colours, mood]

Steps:
1. Run ./atlas new <job name> and fill jobs/<job name>/brief.md from the above.
2. Audit each reference with ./atlas audit and check the cuts by eye with ./atlas peek.
3. Measure the music with ./atlas music <track> --job <job name>.
4. Write plan.md and plan.json on the music's beat grid. Don't stop for my approval.
5. Build the composition in studio/src/jobs/<job name>/. Every text,
   colour, asset, position and layer must be a Studio prop, never a literal in code.
   Studio must open with no errors or warnings.
6. Render with ./atlas render, then run ./atlas check and fix what it flags.
7. Only then send me the final video for review, with plan.md, CHECK.md and any calls
   you made on my behalf.

References give timing, motion and structure only. All content comes from my brief and
assets.
```

## Make a video

Drive it from a coding agent opened in this folder, or by hand with `atlas`. With a chat assistant, it plans and writes the code; you run `./atlas` in Terminal and paste its files back with `pbpaste | ./atlas apply <job>`.

1. Open your coding agent in the `motion-atlas` folder.
2. Start a job:

   ```bash
   ./atlas new spring-launch
   ```

3. Fill `jobs/spring-launch/brief.md`: what it's for, which reference to take what from, story, copy, format, look, sound.
4. Drop reference videos in `jobs/spring-launch/refs/` (or put links in the brief), and your files in `assets/music`, `assets/fonts`, `assets/images` and `assets/footage`.
5. Tell the agent:

   > make the video in jobs/spring-launch

The make-video workflow:
1. audits each reference into the library (or reuses it);
2. measures your music's beat grid;
3. writes a style plan and a beat sheet (no approval stop);
4. builds the composition in `studio/`;
5. renders to `jobs/spring-launch/out/` and encodes the web file and poster with ffmpeg;
6. writes `CHECK.md`: every planned cut vs where it landed, and pace and beat-lock next to the references.
7. sends you the final video for review. That's the first time it asks you for anything.

You can also skip steps 2–4 and just describe the video and attach paths in chat; the agent makes the job folder for you.

Preview any job in Remotion Studio: `cd studio && npm run dev`, then open the job's composition.

## A job folder

```
jobs/<name>/
  brief.md       what you want (you)
  refs/          reference videos (you)
  assets/        music/ fonts/ images/ footage/ (you)
  MUSIC.md       beat grid of your track on the film's frames (atlas music)
  plan.md        style plan: what's borrowed from which reference, and the beat sheet
  plan.json      format, grid, music, references, shot frames: the one source of shot timing
  board/         storyboard stills (atlas board)
  out/           renders (atlas render)
  CHECK.md       render vs plan, render vs references (atlas check)
  check/         the render's full audit
studio/src/jobs/<name>/   the Remotion composition: timing.ts, easing.ts, layout.ts, Video.tsx, shots/
```

## The library

Every reference a job uses is audited once into `videos/<slug>/` (AUDIT.md, a style SKILL.md, a PROMPT.md, the json and charts) and indexed in `INDEX.md`, with cross-video rules in `patterns/`. Later jobs reuse entries, and you can add references on their own:

> audit ~/Downloads/some-video.mp4 into Motion Atlas

## What the audit measures

| Stage | Measures | With |
|---|---|---|
| facts | exact fps (rational), variable-frame-rate check, frame count, size, codecs, audio offset | ffprobe, ffmpeg |
| shots | cuts to the frame; swaps (hard changes inside a shot); soft transitions classified as dissolve, fade, flash, wipe, iris, push, zoom, whip or animated; holds; animation on ones/twos/threes; pace | frame difference, a motion-compensated residual, TransNetV2, PySceneDetect, optical flow |
| stems | drums, bass, other and vocals, with presence over time | Demucs htdemucs |
| beats | beats, downbeats, metre, frames per beat; one grid per stretch when the music is edited | beat_this |
| music | integrated and short-term LUFS, peak, loudness range, silence, sections labelled intro, build, drop, breakdown or outro | pyloudnorm, librosa |
| sfx | effect hits with labels, their decay and beat offset; risers | onsets on the drums+other stem, CLAP zero-shot |
| voice | words with frame timings, sung vs spoken, words per minute; hallucinations dropped | Whisper large-v3-turbo (mlx), pYIN |
| camera | push, pull, pan, tilt and roll per shot, with fitted eases | Lucas-Kanade + RANSAC similarity |
| elements | each on-screen element tracked through its shot: position, scale, approximate opacity, eases, staggers | SAM 2 |
| text | every text item with exact in/out frames, reveal and exit style, word timings, size in px, colours, closest font | Apple Vision OCR (ocrmac), font rendering with fontTools and Pillow |
| look | palette, black/white points, contrast, saturation, warmth, grain, vignette, sharpness, per shot | OpenCV, k-means in Lab |
| sync | every event's offset to the beat, half-beat and downbeat; lead or lag; accents (cut + effect + beat) | from the stages above |
| report | AUDIT.md, timeline, shot sheet, ease charts, meta.json | matplotlib |

Every move is fitted three ways:
- a free cubic-bezier (Remotion `Easing.bezier`, CSS);
- the nearest named ease (easings.net and the CSS keywords);
- a spring.

Each fit carries its rms error and the After Effects keyframe influence. `TESTING.md` records what the pipeline was checked against and where it falls short.

## Tools

`./atlas` with no arguments lists everything.

| Command | Does |
|---|---|
| `atlas new <name>` | start a job: `jobs/<name>/` + `studio/src/jobs/<name>/` + asset link |
| `atlas music <track> --job <name> [--fps n]` | the track's beats, downbeats, frames per beat (one grid per stretch if edited), sections, loudness, on the film's frame grid: MUSIC.md |
| `atlas board <name> <frame…>` | stills of the composition at those frames, tiled into `board/board.png` |
| `atlas render <name>` | render to `jobs/<name>/out/<name>.mp4` |
| `atlas check <name> [--full]` | audit the render, write CHECK.md |
| `atlas encode <name> [crf] [poster-second]` | ffmpeg: `<name>-web.mp4` (H.264, faststart, CRF 23) and `<name>.jpg` poster from the render |
| `atlas tts <name> [--only N]` | Kokoro voice-over from `jobs/<name>/vo.json`: one wav per line, `out/<name>.vtt`, and the `voice.lines` props |
| `node jobs/<name>/capture.mjs <out>` | Playwright capture of the real product (copy from `templates/capture.mjs`): `<out>.mp4` CRF 14 source clip + `<out>.events.json` |
| `pbpaste \| atlas apply <name>` | write the files from a chat reply (`=== path ===` sections) into the job; refuses paths outside it, backs up what it replaces |
| `atlas audit <file/URL/slug> [--slug s] [--only a,b] [--force a,b\|all]` | audit a reference into the library |
| `atlas peek <slug> <frames> [cols]` | contact sheet of any frames, e.g. `100:140:2` |
| `atlas entry <slug>` | write SKILL.md and PROMPT.md from the audit, with WRITE markers for the judged parts |
| `atlas index` | rebuild INDEX.md, index.json and `patterns/` |
| `atlas compare <a> <b>` | two library entries side by side, cut by cut |
| `atlas pack [--sheets]` | library + studio-reference.md → `export/motion-atlas/` (chat project knowledge) |
| `atlas pack --job <name>` | a job's brief, music, plan, board, check and code → `export/jobs/<name>/` (attach to the chat) |

The older motion-kit tools (`probe`, `cuts`, `measure`, `words`, `track`, `fit_ease`, `beat`, `colors`, `sheet`, `match_stills`, `frames`) are still here for hand measurement on a work folder.

## Folders

```
jobs/<name>/             one per video (see above)
studio/                  the shared Remotion project; src/jobs/<name>/ per job, src/lib/ helpers
templates/               brief.md and plan.json for new jobs, capture.mjs for product footage
videos/<slug>/           library entries: AUDIT.md, SKILL.md, PROMPT.md, meta.json, audit/*.json, sheets/*.png
INDEX.md, index.json     the library index
patterns/                easing.md, transitions.md, sound.md, type.md, patterns.json
cache/                   videos, frames, audio, stems (big; safe to delete)
fonts/                   extra candidate fonts for the font matcher (ttf/otf/woff2)
tools/                   what `atlas` runs; tools/atlas/ = one module per audit stage
TESTING.md               how accurate each audit stage is
```

Drop the fonts you expect to see in references (brand fonts, Google Fonts) into `fonts/`; the matcher also searches system fonts but can only name a font it has.

## What's not in this repo

- `jobs/` and `videos/` hold client work and the reference videos audited for it, so they stay local. `INDEX.md`, `index.json` and `patterns/` are generated from `videos/`, so they stay local too. A fresh clone starts with an empty library; `atlas audit` fills it and `atlas index` rebuilds the index.
- The Remotion agent skills listed in `studio/skills-lock.json` are Remotion's own. Install them with `npx skills add remotion-dev/skills` from `studio/`.
- `cache/`, `export/`, renders, `node_modules/` and the Python venv are rebuilt by the setup steps above.

## Remotion license

Motion Atlas uses [Remotion](https://www.remotion.dev) as an npm dependency; no Remotion source is included here. Remotion has its own license, separate from this repo's: it is free for individuals and for companies of up to 3 people, and larger companies need a [Remotion Company License](https://www.remotion.dev/docs/license). Check the [license](https://github.com/remotion-dev/remotion/blob/main/LICENSE.md) for the version you install.
