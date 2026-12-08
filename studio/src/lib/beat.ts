/**
 * Beat grids in frames. Numbers come from `atlas music <track> --job <name>`
 * (or a reference's AUDIT.md): frames per beat and the grid offset, both at
 * the job's fps. Edited music has one grid per stretch; chain them with
 * `from` so beat 0 of the second grid is where the splice lands.
 */
export type Grid = {
  framesPerBeat: number;
  /** Frame of beat 0. */
  offset: number;
  beatsPerBar: number;
  /** Frame of beat n (fractional beats allowed: 0.5 = the off-beat). */
  beat: (n: number) => number;
  /** Frame of the first beat of bar n. */
  bar: (n: number) => number;
  /** Nearest beat frame to f. */
  snap: (f: number) => number;
  /** Length of n beats in frames. */
  beats: (n: number) => number;
};

export const makeGrid = ({
  framesPerBeat,
  offset = 0,
  beatsPerBar = 4,
}: {
  framesPerBeat: number;
  offset?: number;
  beatsPerBar?: number;
}): Grid => {
  const beat = (n: number) => Math.round(offset + n * framesPerBeat);
  return {
    framesPerBeat,
    offset,
    beatsPerBar,
    beat,
    bar: (n) => beat(n * beatsPerBar),
    snap: (f) => beat(Math.round((f - offset) / framesPerBeat)),
    beats: (n) => Math.round(n * framesPerBeat),
  };
};

/** Scale a frame count measured at one fps to another (eases don't change). */
export const rescale = (frames: number, fromFps: number, toFps: number) => Math.round((frames * toFps) / fromFps);
