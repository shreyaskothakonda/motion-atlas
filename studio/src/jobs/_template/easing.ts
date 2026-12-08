import { bez, named } from "../../lib/ease";

/**
 * Every curve in the film, named by what it's for. Start from the reference
 * entries' SKILL.md constants (videos/<slug>/SKILL.md) and note the source.
 */
/** Entrances: fast in, soft landing. */
export const ENTER = named.easeOutExpo;
/** Exits: accelerate away. */
export const EXIT = named.easeInExpo;
/** Camera moves and big re-framings. */
export const CAMERA = named.easeInOutCubic;
/** Pops with overshoot. */
export const POP = bez(0.34, 1.56, 0.64, 1);
/** Opacity fades. */
export const FADE = named.easeInOutSine;
