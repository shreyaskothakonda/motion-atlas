import React from "react";
import { AbsoluteFill, Composition } from "remotion";

/**
 * Every job registers itself: any src/jobs/<name>/index.tsx that exports
 * `composition` (a <Composition> element with its schema and defaultProps)
 * shows up in the Studio. Folders starting with "_" (the template) are
 * skipped. No need to edit this file when adding a job. The <Composition>
 * stays in the job's index.tsx so Studio's Props panel can save into it.
 */
declare const require: {
  context: (dir: string, deep: boolean, re: RegExp) => { keys: () => string[]; (k: string): { composition?: React.ReactElement<{ id: string }> } };
};
const ctx = require.context("./jobs", true, /^\.\/[^_/][^/]*\/index\.tsx$/);
const jobs = ctx
  .keys()
  .map((k) => ctx(k).composition)
  .filter((c): c is React.ReactElement<{ id: string }> => Boolean(c))
  .sort((a, b) => a.props.id.localeCompare(b.props.id));

/** Shown only while there are no jobs, so a fresh studio isn't blank. */
const StartHere: React.FC = () => (
  <AbsoluteFill style={{ background: "#0b0b0c", color: "#f4f2ee", fontFamily: "Helvetica Neue, Arial, sans-serif", padding: 120, fontSize: 48, gap: 24 }}>
    <div>No jobs yet.</div>
    <div style={{ opacity: 0.6, fontSize: 36 }}>./atlas new &lt;name&gt; in motion-atlas, then ask your agent: make the video in jobs/&lt;name&gt;</div>
  </AbsoluteFill>
);

export const RemotionRoot: React.FC = () => (
  <>
    {jobs.length === 0 ? (
      <Composition id="start-here" component={StartHere} fps={30} width={1920} height={1080} durationInFrames={30} />
    ) : null}
    {jobs.map((c) => React.cloneElement(c, { key: c.props.id }))}
  </>
);
