import React from "react";
import { AbsoluteFill } from "remotion";
import { z } from "zod";

/**
 * Studio editing. Every job's text, colours, asset paths, positions and
 * layers are props: a zod schema in props.ts and the values inline in the
 * job's <Composition defaultProps={{…}}> (index.tsx). Remotion Studio shows
 * them in the right-hand Props panel; its save button writes them back into
 * index.tsx, and renders use them.
 *
 * Rules that keep "Save" working:
 * - index.tsx renders <Composition id="<literal>" … defaultProps={{ literal }} />.
 *   No variables, spreads or function calls inside defaultProps.
 * - layout.ts reads values through `live.pick(...)`, so read them inside
 *   components (render time), never at module level.
 */

/** One layer: order (stacking, higher = on top), visibility and a nudge on top of its animation. */
export const zLayer = z.object({
  visible: z.boolean(),
  order: z.number().int(),
  x: z.number(),
  y: z.number(),
  scale: z.number().min(0),
  rotate: z.number(),
  opacity: z.number().min(0).max(1),
});
export type LayerProps = z.infer<typeof zLayer>;

/** An object of named layers, e.g. zLayers(["background", "title", "logo"]). */
export const zLayers = <K extends string>(names: readonly K[]) =>
  z.object(Object.fromEntries(names.map((n) => [n, zLayer])) as Record<K, typeof zLayer>);

/**
 * Wraps one layer of the film. With the defaults (visible, x 0, y 0, scale 1,
 * rotate 0, opacity 1) it draws its children exactly as before. Scale and
 * rotate turn about the frame's centre unless `origin` says otherwise.
 *
 * `order` is a z-index, so it competes with every layer in the same stacking
 * context: give each shot its own (wrap it in <Shot> or style it with
 * isolation: "isolate"), or one shot's layers draw over the next shot's
 * during transitions.
 */
export const Layer: React.FC<{ of: LayerProps; origin?: string; children: React.ReactNode }> = ({ of: l, origin, children }) => {
  if (!l.visible) return null;
  const moved = l.x !== 0 || l.y !== 0 || l.scale !== 1 || l.rotate !== 0;
  return (
    <AbsoluteFill
      style={{
        zIndex: l.order,
        opacity: l.opacity === 1 ? undefined : l.opacity,
        transform: moved ? `translate(${l.x}px, ${l.y}px) rotate(${l.rotate}deg) scale(${l.scale})` : undefined,
        transformOrigin: origin,
        pointerEvents: "none",
      }}
    >
      {children}
    </AbsoluteFill>
  );
};

/** A full-frame group that keeps its layers' order to itself (one per shot). */
export const Shot: React.FC<{ children: React.ReactNode; style?: React.CSSProperties }> = ({ children, style }) => (
  <AbsoluteFill style={{ isolation: "isolate", ...style }}>{children}</AbsoluteFill>
);

/**
 * The props of the composition being drawn, readable from anywhere below it.
 * Video calls `live.use(props)` first thing; layout.ts exports
 * `live.pick((p) => p.colors)` etc., which behave like plain objects but
 * always read the current props. One composition is drawn per page in the
 * Studio and in renders, so one current value is enough.
 */
export const liveProps = <P extends object>(job: string) => {
  let current: P | undefined;
  const get = (): P => {
    if (!current) throw new Error(`${job}: props read before <Video> rendered. Read layout values inside components, not at module level.`);
    return current;
  };
  const pick = <T extends object>(select: (p: P) => T): T =>
    new Proxy({} as T, {
      get: (_t, k) => Reflect.get(select(get()), k),
      has: (_t, k) => Reflect.has(select(get()), k),
      ownKeys: () => Reflect.ownKeys(select(get())),
      getOwnPropertyDescriptor: (_t, k) => {
        const d = Reflect.getOwnPropertyDescriptor(select(get()), k);
        return d ? { ...d, configurable: true } : undefined;
      },
    });
  return {
    /** Call at the top of the composition's component with its props. */
    use: (p: P) => {
      current = p;
    },
    get,
    pick,
  };
};
