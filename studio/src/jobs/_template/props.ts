import { z } from "zod";
import { zColor } from "@remotion/zod-types";
import { zLayers } from "../../lib/edit";

/**
 * Everything editable in Remotion Studio's Props panel: copy, colours,
 * asset paths, sizes, positions and layers. The values live in index.tsx
 * (defaultProps); Studio's save button writes them back there.
 *
 * Grow this as the film is built: every line of copy, colour, image/footage
 * path, size and position goes here (grouped by shot), never hard-coded in a
 * component. Name one layer per element the user may want to move, hide or
 * restack. Use zColor() for colours, z.enum for fixed choices, .min/.max for
 * ranges. Paths are inside jobs/__JOB__/assets/.
 */
export const schema = z.object({
  colors: z.object({ bg: zColor(), ink: zColor(), accent: zColor(), tones: z.array(zColor()).min(1) }),
  fontSize: z.object({ title: z.number(), body: z.number() }),
  layout: z.object({ safe: z.object({ x: z.number(), y: z.number() }) }),
  audio: z.object({
    /** Soundtrack inside assets/ ("" = silent). Keep in step with plan.json "music". */
    music: z.string(),
    volume: z.number().min(0).max(1),
  }),
  layers: zLayers(["title", "note"] as const),
});

export type Props = z.infer<typeof schema>;
