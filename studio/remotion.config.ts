/**
 * Motion Atlas studio: one Remotion project, one composition per job.
 * Jobs live in src/jobs/<name>/; their assets are served from
 * public/<name> -> ../../jobs/<name>/assets (made by `atlas new`).
 */
import { Config } from "@remotion/cli/config";

Config.setRspack(true);
Config.setVideoImageFormat("jpeg");
Config.setOverwriteOutput(true);
Config.setDefaultPremountInSeconds(2);

// Remotion's bundled chrome-headless-shell (158) hangs on this Mac since
// 2026-12-02, even on a blank page. The installed Google Chrome renders fine.
Config.setBrowserExecutable("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome");
Config.setPublicLicenseKey('free-license');
Config.setHighContrast(false);
