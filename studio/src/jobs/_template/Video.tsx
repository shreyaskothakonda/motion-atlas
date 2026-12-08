import { AbsoluteFill, Sequence, useCurrentFrame } from "remotion";
import { Audio } from "@remotion/media";
import { Layer, Shot } from "../../lib/edit";
import { move } from "../../lib/move";
import { ENTER } from "./easing";
import { asset, AUDIO, COLORS, FONT, LAYERS, live, SAFE } from "./layout";
import type { Props } from "./props";
import { SHOTS, type Shot as ShotRow } from "./timing";

/**
 * Blocking placeholder: one card per shot so the beat sheet can be checked
 * as stills and timing before any real design. Replace each shot with its
 * own component (shots/<id>.tsx) as the build goes.
 *
 * Editable by default: Video takes the props, calls live.use(props) first,
 * and every element sits in a <Layer of={LAYERS.<name>}> inside a <Shot>
 * (which keeps layer order per shot). Distinct tones (props colors.tones)
 * make each placeholder shot read as its own cut in stills and in `atlas check`.
 */
const Placeholder: React.FC<{ shot: ShotRow; index: number }> = ({ shot, index }) => {
  const f = useCurrentFrame();
  const y = move(f, [0, 12], [24, 0], ENTER);
  const o = move(f, [0, 12], [0, 1], ENTER);
  const pad: React.CSSProperties = { color: COLORS.ink, fontFamily: FONT.family, padding: `${SAFE.y}px ${SAFE.x}px` };
  return (
    <Shot style={{ background: COLORS.tones[index % COLORS.tones.length] }}>
      <Layer of={LAYERS.title}>
        <div style={{ ...pad, fontSize: FONT.title, transform: `translateY(${y}px)`, opacity: o }}>{shot.id}</div>
      </Layer>
      <Layer of={LAYERS.note}>
        <div style={{ ...pad, paddingTop: SAFE.y + FONT.title * 1.25, fontSize: FONT.body, opacity: 0.6 }}>
          frames {shot.from}–{shot.to} {shot.note}
        </div>
      </Layer>
    </Shot>
  );
};

export const Video: React.FC<Props> = (props) => {
  live.use(props);
  return (
    <AbsoluteFill style={{ background: COLORS.bg }}>
      {SHOTS.map((s, i) => (
        <Sequence key={s.id} from={s.from} durationInFrames={s.to - s.from + 1} name={s.id}>
          <Placeholder shot={s} index={i} />
        </Sequence>
      ))}
      {AUDIO.music ? <Audio src={asset(AUDIO.music)} volume={AUDIO.volume} /> : null}
    </AbsoluteFill>
  );
};
