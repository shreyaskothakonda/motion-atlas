import { Easing, spring } from "remotion";

/**
 * The same named curves the auditor fits against (tools/atlas/ease.py NAMED),
 * so an AUDIT.md line like "easeOutExpo (rms 0.012)" maps to `named.easeOutExpo`.
 * For a measured free fit, use `bez(x1, y1, x2, y2)` with the audit's numbers.
 */
export const NAMED = {
  linear: [0, 0, 1, 1],
  ease: [0.25, 0.1, 0.25, 1],
  "ease-in": [0.42, 0, 1, 1],
  "ease-out": [0, 0, 0.58, 1],
  "ease-in-out": [0.42, 0, 0.58, 1],
  easeInSine: [0.12, 0, 0.39, 0],
  easeOutSine: [0.61, 1, 0.88, 1],
  easeInOutSine: [0.37, 0, 0.63, 1],
  easeInQuad: [0.11, 0, 0.5, 0],
  easeOutQuad: [0.5, 1, 0.89, 1],
  easeInOutQuad: [0.45, 0, 0.55, 1],
  easeInCubic: [0.32, 0, 0.67, 0],
  easeOutCubic: [0.33, 1, 0.68, 1],
  easeInOutCubic: [0.65, 0, 0.35, 1],
  easeInQuart: [0.5, 0, 0.75, 0],
  easeOutQuart: [0.25, 1, 0.5, 1],
  easeInOutQuart: [0.76, 0, 0.24, 1],
  easeInQuint: [0.64, 0, 0.78, 0],
  easeOutQuint: [0.22, 1, 0.36, 1],
  easeInOutQuint: [0.83, 0, 0.17, 1],
  easeInExpo: [0.7, 0, 0.84, 0],
  easeOutExpo: [0.16, 1, 0.3, 1],
  easeInOutExpo: [0.87, 0, 0.13, 1],
  easeInCirc: [0.55, 0, 1, 0.45],
  easeOutCirc: [0, 0.55, 0.45, 1],
  easeInOutCirc: [0.85, 0, 0.15, 1],
  easeInBack: [0.36, 0, 0.66, -0.56],
  easeOutBack: [0.34, 1.56, 0.64, 1],
  easeInOutBack: [0.68, -0.6, 0.32, 1.6],
} as const satisfies Record<string, readonly [number, number, number, number]>;

export type EaseName = keyof typeof NAMED;
export type EaseFn = (t: number) => number;

/** A cubic-bezier, e.g. straight from an audit fit. */
export const bez = (x1: number, y1: number, x2: number, y2: number): EaseFn => Easing.bezier(x1, y1, x2, y2);

/** A named curve by its audit name. */
export const named = Object.fromEntries(
  Object.entries(NAMED).map(([k, p]) => [k, bez(p[0], p[1], p[2], p[3])]),
) as Record<EaseName, EaseFn>;

/**
 * A Remotion spring as an ease over a fixed duration (the auditor reports
 * springs as stiffness / damping / mass). Overshoots past 1 when underdamped.
 */
export const springEase =
  (durationInFrames: number, fps: number, config: { stiffness: number; damping: number; mass?: number }): EaseFn =>
  (t) =>
    spring({ frame: t * durationInFrames, fps, config: { mass: 1, ...config }, durationRestThreshold: 0.0001 });
