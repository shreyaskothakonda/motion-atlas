import { staticFile } from "remotion";
import { loadFont } from "@remotion/fonts";

/*
 * Each src/jobs/<name>/index.tsx exports `composition`: a <Composition> with
 * id = the job folder name, schema (props.ts) and inline defaultProps.
 * Root registers it. See lib/edit.tsx for the editing rules.
 */

/**
 * Files in jobs/<name>/assets/, served through the public/<name> symlink.
 * asset("logo.svg") -> jobs/<name>/assets/logo.svg
 */
export const assets = (job: string) => (path: string) => staticFile(`${job}/${path}`);

/** Load a font file from the job's assets (fonts/Brand-Bold.woff2 etc.). */
export const loadJobFont = (job: string, path: string, family: string, weight = "400", style = "normal") =>
  loadFont({ family, url: staticFile(`${job}/${path}`), weight, style });
