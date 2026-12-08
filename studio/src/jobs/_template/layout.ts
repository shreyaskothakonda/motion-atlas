import { assets } from "../../lib/job";
import { liveProps } from "../../lib/edit";
import type { Props } from "./props";
import { JOB } from "./timing";

/**
 * Every size, position, colour and line of copy comes from the composition's
 * props (props.ts for the schema, index.tsx for the values, editable in
 * Studio). These objects always read the current props: use them inside
 * components, never at module level (make a function instead).
 */
export const asset = assets(JOB);
export const live = liveProps<Props>(JOB);

export const COLORS = live.pick((p) => p.colors);
export const AUDIO = live.pick((p) => p.audio);
export const SAFE = live.pick((p) => p.layout.safe);
export const LAYERS = live.pick((p) => p.layers);

/**
 * Font families. Load brand fonts with loadJobFont(JOB, "fonts/<file>", family)
 * in Video.tsx at module level; the family name stays here (not a prop),
 * sizes are props.
 */
const FAMILY = "Helvetica Neue, Arial, sans-serif";
export const FONT = live.pick((p) => ({ family: FAMILY, ...p.fontSize }));
