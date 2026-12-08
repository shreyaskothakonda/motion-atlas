import { makeGrid } from "../../lib/beat";
import plan from "../../../../jobs/__JOB__/plan.json";

/**
 * __JOB__: every frame number in the film lives here or in plan.json.
 * plan.json (jobs/__JOB__/plan.json) holds the approved beat sheet: format,
 * grid, music and shot boundaries; `atlas check` measures the render against
 * it, so change shot frames there, not here. Moves inside shots go below.
 * Frames are absolute, 0-based, at FPS.
 */
export const JOB = plan.job;
export const FPS = plan.fps;
export const WIDTH = plan.width;
export const HEIGHT = plan.height;

/** Numbers from MUSIC.md (`atlas music`). For edited tracks add GRID_2 … from its table. */
export const GRID = makeGrid(plan.grid);

/* The soundtrack is a prop (audio.music in index.tsx, editable in Studio);
   keep it in step with plan.json "music", which `atlas music` and `atlas check` read. */

export type Shot = { id: string; from: number; to: number; transition_in: string; note: string };

/** One row per shot of the beat sheet. `to` is inclusive. */
export const SHOTS: Shot[] = plan.shots;

export const DURATION = SHOTS[SHOTS.length - 1].to + 1;

/* ── Moves inside shots (absolute frames), one const per shot ─────────────── */
// export const OPEN_T = { title: [GRID.beat(1), GRID.beat(1) + 18] as const };
