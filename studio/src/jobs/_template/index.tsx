import { Composition } from "remotion";
import { schema } from "./props";
import { DURATION, FPS, HEIGHT, WIDTH } from "./timing";
import { Video } from "./Video";

/**
 * The composition and every editable value. Remotion Studio's Props panel
 * edits defaultProps and its save button writes them back here, so keep the
 * id a string and defaultProps a plain literal: no variables, spreads or
 * function calls inside it.
 */
export const composition = (
  <Composition
    id="__JOB__"
    component={Video}
    schema={schema}
    fps={FPS}
    width={WIDTH}
    height={HEIGHT}
    durationInFrames={DURATION}
    defaultProps={{
      colors: {
        bg: "#0b0b0c",
        ink: "#f4f2ee",
        accent: "#ff5a36",
        tones: ["#1d2b3a", "#3a1d2b", "#2b3a1d", "#3a2b1d", "#1d3a35", "#2f1d3a"],
      },
      fontSize: { title: 96, body: 40 },
      layout: { safe: { x: 120, y: 96 } },
      audio: { music: "", volume: 1 },
      layers: {
        title: { visible: true, order: 1, x: 0, y: 0, scale: 1, rotate: 0, opacity: 1 },
        note: { visible: true, order: 2, x: 0, y: 0, scale: 1, rotate: 0, opacity: 1 },
      },
    }}
  />
);
