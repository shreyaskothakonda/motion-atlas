import { interpolate } from "remotion";
import type { EaseFn } from "./ease";

/**
 * One keyframed move: value goes a -> b between frames [start, end] with an
 * ease, held before and after. The building block for every planned move,
 * so the plan's "frames 120-138, 0 -> 1, easeOutExpo" is one line.
 */
export const move = (
  frame: number,
  [start, end]: readonly [number, number],
  [a, b]: readonly [number, number],
  ease?: EaseFn,
) =>
  interpolate(frame, [start, end], [a, b], {
    easing: ease,
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

/** Start frames for n items `gap` frames apart (a measured stagger). */
export const stagger = (start: number, n: number, gap: number) =>
  Array.from({ length: n }, (_, i) => Math.round(start + i * gap));
