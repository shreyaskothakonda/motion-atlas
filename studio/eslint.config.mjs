import { config } from "@remotion/eslint-config-flat";

export default [
  ...config,
  // The template's composition id is the __JOB__ placeholder until `atlas new` fills it in.
  { files: ["src/jobs/_template/**"], rules: { "@remotion/valid-composition-and-folder-name": "off" } },
];
