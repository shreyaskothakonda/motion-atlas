// Capture real product footage with Playwright + headless Chromium.
// Copy to jobs/<job>/capture.mjs, edit the steps at the bottom, then run:
//   APP_URL=http://localhost:3000 node jobs/<job>/capture.mjs jobs/<job>/assets/footage/<take>
// Writes <take>.mp4 (H.264, CRF 14, constant fps: a clean source clip for Remotion)
// and <take>.events.json (time in seconds, action, target box and mouse point per step),
// so the composition can draw the cursor and zoom to the action. Headless frames have no cursor.
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import fs from "node:fs";
import path from "node:path";

// Playwright is installed in studio/ (jobs/<job>/capture.mjs -> ../../studio).
const studio = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../studio/package.json");
const { chromium } = fs.existsSync(studio) ? createRequire(studio)("playwright") : await import("playwright");

const OUT = path.resolve(process.argv[2] ?? "take");
const APP_URL = process.env.APP_URL ?? "http://localhost:3000";
const W = Number(process.env.W ?? 1920), H = Number(process.env.H ?? 1200), FPS = Number(process.env.FPS ?? 60);

fs.mkdirSync(path.dirname(OUT), { recursive: true });
const tmp = fs.mkdtempSync(OUT + "-frames-");
const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
const cdp = await page.context().newCDPSession(page);

// Frames come from the CDP screencast: lossless-quality JPEGs, timestamped, only when the page changes.
const frames = [];
cdp.on("Page.screencastFrame", async ({ data, metadata, sessionId }) => {
  const file = path.join(tmp, `${String(frames.length).padStart(6, "0")}.jpg`);
  fs.writeFileSync(file, Buffer.from(data, "base64"));
  frames.push({ file, t: metadata.timestamp });
  await cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
});

const events = [];
let t0 = 0;
const now = () => Date.now() / 1000 - t0;
const wait = (ms) => page.waitForTimeout(ms);
const mouse = { x: W / 2, y: H / 2 };
async function moveTo(x, y, ms = 600) {
  const steps = Math.max(8, Math.round(ms / 16));
  for (let i = 1; i <= steps; i++) {
    const k = i / steps, e = k < 0.5 ? 4 * k ** 3 : 1 - (-2 * k + 2) ** 3 / 2; // easeInOutCubic
    await page.mouse.move(mouse.x + (x - mouse.x) * e, mouse.y + (y - mouse.y) * e);
    await wait(ms / steps);
  }
  mouse.x = x; mouse.y = y;
}
async function box(selector) {
  const el = page.locator(selector).first();
  await el.waitFor({ state: "visible" });
  await el.scrollIntoViewIfNeeded();
  return el.boundingBox();
}
// Human-speed helpers. Each logs an event for the composition.
async function click(selector, { pause = 350 } = {}) {
  const b = await box(selector);
  const x = b.x + b.width / 2, y = b.y + b.height / 2;
  await moveTo(x, y);
  await wait(120);
  events.push({ t: now(), action: "click", selector, box: b, x, y });
  await page.mouse.click(x, y);
  await wait(pause);
}
async function type(selector, text, { delay = 70 } = {}) {
  await click(selector);
  events.push({ t: now(), action: "type", selector, text, box: await box(selector) });
  await page.keyboard.type(text, { delay });
  await wait(300);
}
async function mark(name) { events.push({ t: now(), action: "mark", name }); }

// ---- Set up (not recorded): open the app with demo data, skip onboarding. ----
await page.goto(APP_URL, { waitUntil: "networkidle" });
// e.g. await page.evaluate(() => localStorage.setItem("onboarding-done", "1")); await page.reload();

// ---- Record ----
await cdp.send("Page.startScreencast", { format: "jpeg", quality: 100, maxWidth: W, maxHeight: H, everyNthFrame: 1 });
t0 = Date.now() / 1000;
await wait(800);

// Steps for this take. Edit these.
await mark("start");
// await click("text=New note");
// await type("textarea", "The button is cut off on mobile");
await wait(1200);

await cdp.send("Page.stopScreencast");
const end = Date.now() / 1000;
await browser.close();

// ---- Encode: variable-rate screencast frames -> constant-fps CRF 14 source clip ----
if (!frames.length) throw new Error("no frames captured");
const shift = frames[0].t - t0; // screencast clock vs. our clock
const list = frames.map((f, i) => {
  const next = i + 1 < frames.length ? frames[i + 1].t : end;
  return `file '${f.file}'\nduration ${Math.max(next - f.t, 1 / FPS).toFixed(4)}`;
});
list.push(`file '${frames.at(-1).file}'`);
const listFile = path.join(tmp, "list.txt");
fs.writeFileSync(listFile, list.join("\n"));
execFileSync("ffmpeg", ["-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", listFile,
  // Screencast JPEGs are full-range BT.601: convert to tv-range BT.709 so every player shows the right contrast.
  "-vf", `fps=${FPS},scale=${W}:${H}:flags=lanczos:out_range=tv:out_color_matrix=bt709,format=yuv420p`,
  "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
  "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-movflags", "+faststart", OUT + ".mp4"]);
// Events are timed from the first captured frame, which is t=0 of the clip.
for (const e of events) e.t = +(e.t - shift).toFixed(3);
fs.writeFileSync(OUT + ".events.json", JSON.stringify({ fps: FPS, width: W, height: H, events }, null, 2));
fs.rmSync(tmp, { recursive: true, force: true });
console.log(`${OUT}.mp4  (${frames.length} frames, ${(end - frames[0].t).toFixed(1)} s)`);
