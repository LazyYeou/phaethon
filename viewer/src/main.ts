import "./style.css";
import {
  type Index,
  type Lap,
  type Sample,
  type TrackData,
  duration,
  loadIndex,
  loadLap,
  loadTrack,
  sampleAt,
  timeAtDistance,
} from "./data";

const COLOR_A = "#38bdf8";
const COLOR_B = "#f472b6";
const G = 9.81;
const RAMP = [
  [109, 40, 217],
  [37, 99, 235],
  [16, 185, 129],
  [250, 204, 21],
];
const BUCKETS = 32;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

function ramp(u: number): string {
  const f = Math.min(1, Math.max(0, u)) * (RAMP.length - 1);
  const i = Math.min(Math.floor(f), RAMP.length - 2);
  const k = f - i;
  const c = RAMP[i].map((a, j) => Math.round(a + (RAMP[i + 1][j] - a) * k));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function formatTime(t: number): string {
  const m = Math.floor(t / 60);
  return `${m}:${(t - 60 * m).toFixed(3).padStart(6, "0")}`;
}

// ---- canvases ---------------------------------------------------------------

interface Surface {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  w: number;
  h: number;
  dpr: number;
}

function surface(id: string): Surface {
  const canvas = $<HTMLCanvasElement>(id);
  const s: Surface = { canvas, ctx: canvas.getContext("2d")!, w: 1, h: 1, dpr: 1 };
  new ResizeObserver(() => {
    s.dpr = window.devicePixelRatio || 1;
    s.w = canvas.clientWidth;
    s.h = canvas.clientHeight;
    canvas.width = Math.round(s.w * s.dpr);
    canvas.height = Math.round(s.h * s.dpr);
    needsFit = true;
  }).observe(canvas);
  return s;
}

const map = surface("map");
const trace = surface("trace");
const gg = surface("gg");

// ---- state ------------------------------------------------------------------

interface Scene {
  track: TrackData;
  a: Lap;
  b: Lap | null;
  surface: Path2D;
  edges: Path2D;
  start: Path2D;
  speedPaths: Path2D[]; // lap A split into speed buckets
  ghostPath: Path2D | null;
  vMin: number;
  vMax: number;
  gMax: number;
  end: number;
}

let index: Index = { tracks: [], runs: {} };
let scene: Scene | null = null;
let time = 0;
let playing = false;
let rate = 1;
let follow = false;
let needsFit = true;
const view = { cx: 0, cy: 0, scale: 1 };

function buildScene(track: TrackData, a: Lap, b: Lap | null): Scene {
  const n = track.x.length;
  const surf = new Path2D();
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    surf.moveTo(track.left_x[i], track.left_y[i]);
    surf.lineTo(track.left_x[j], track.left_y[j]);
    surf.lineTo(track.right_x[j], track.right_y[j]);
    surf.lineTo(track.right_x[i], track.right_y[i]);
    surf.closePath();
  }
  const edges = new Path2D();
  for (const [xs, ys] of [
    [track.left_x, track.left_y],
    [track.right_x, track.right_y],
  ]) {
    edges.moveTo(xs[0], ys[0]);
    for (let i = 1; i < n; i++) edges.lineTo(xs[i], ys[i]);
    edges.closePath();
  }
  const start = new Path2D();
  start.moveTo(track.left_x[0], track.left_y[0]);
  start.lineTo(track.right_x[0], track.right_y[0]);

  const vs = b ? [...a.v, ...b.v] : a.v;
  const vMin = Math.min(...vs);
  const vMax = Math.max(...vs);
  const speedPaths = Array.from({ length: BUCKETS }, () => new Path2D());
  for (let i = 0; i + 1 < a.x.length; i++) {
    const u = (0.5 * (a.v[i] + a.v[i + 1]) - vMin) / Math.max(vMax - vMin, 1e-6);
    const p = speedPaths[Math.min(BUCKETS - 1, Math.floor(u * BUCKETS))];
    p.moveTo(a.x[i], a.y[i]);
    p.lineTo(a.x[i + 1], a.y[i + 1]);
  }
  let ghostPath: Path2D | null = null;
  if (b) {
    ghostPath = new Path2D();
    ghostPath.moveTo(b.x[0], b.y[0]);
    for (let i = 1; i < b.x.length; i++) ghostPath.lineTo(b.x[i], b.y[i]);
  }
  const accels = [a, ...(b ? [b] : [])].flatMap((l) => [...l.ax, ...l.ay].map(Math.abs));
  return {
    track,
    a,
    b,
    surface: surf,
    edges,
    start,
    speedPaths,
    ghostPath,
    vMin,
    vMax,
    gMax: Math.max(2, Math.ceil(Math.max(...accels) / G)),
    end: Math.max(duration(a), b ? duration(b) : 0),
  };
}

function fitView(): void {
  if (!scene) return;
  const { left_x, left_y, right_x, right_y } = scene.track;
  const xs = [...left_x, ...right_x];
  const ys = [...left_y, ...right_y];
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  view.cx = (x0 + x1) / 2;
  view.cy = (y0 + y1) / 2;
  view.scale = 0.92 * Math.min(map.w / (x1 - x0), map.h / (y1 - y0));
}

function setFollow(on: boolean): void {
  follow = on;
  $("follow").setAttribute("aria-pressed", String(on));
  if (on) view.scale = Math.max(view.scale, 4);
}

// ---- drawing ----------------------------------------------------------------

function drawCar(ctx: CanvasRenderingContext2D, s: Sample, color: string, alpha: number): void {
  const len = Math.max(5.6, 16 / view.scale);
  const wid = len * 0.36;
  ctx.save();
  ctx.translate(s.x, s.y);
  ctx.rotate(s.psi);
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  ctx.strokeStyle = "#0f1115";
  ctx.lineWidth = 1.5 / view.scale;
  ctx.beginPath();
  ctx.moveTo(len / 2, 0);
  ctx.lineTo(len / 4, wid / 2);
  ctx.lineTo(-len / 2, wid / 2);
  ctx.lineTo(-len / 2, -wid / 2);
  ctx.lineTo(len / 4, -wid / 2);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function drawMap(sa: Sample, sb: Sample | null): void {
  const { ctx, w, h, dpr } = map;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0f1115";
  ctx.fillRect(0, 0, w, h);
  if (!scene) return;
  if (needsFit && w > 1 && h > 1) {
    if (!follow) fitView();
    needsFit = false;
  }
  if (follow) {
    view.cx = sa.x;
    view.cy = sa.y;
  }
  const k = view.scale;
  // world -> screen, with y pointing up
  ctx.setTransform(dpr * k, 0, 0, -dpr * k, dpr * (w / 2 - view.cx * k), dpr * (h / 2 + view.cy * k));
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.fillStyle = "#262a32";
  ctx.fill(scene.surface);
  ctx.strokeStyle = "#5b6270";
  ctx.lineWidth = 1 / k;
  ctx.stroke(scene.edges);
  ctx.strokeStyle = "#f4f4f5";
  ctx.lineWidth = 2.5 / k;
  ctx.stroke(scene.start);

  if (scene.ghostPath) {
    ctx.strokeStyle = COLOR_B;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1.5 / k;
    ctx.stroke(scene.ghostPath);
    ctx.globalAlpha = 1;
  }
  ctx.lineWidth = 3 / k;
  scene.speedPaths.forEach((p, i) => {
    ctx.strokeStyle = ramp((i + 0.5) / BUCKETS);
    ctx.stroke(p);
  });
  if (sb) drawCar(ctx, sb, COLOR_B, 0.75);
  drawCar(ctx, sa, COLOR_A, 1);
}

const PAD = { l: 38, r: 8, t: 8, b: 20 };

function traceGeometry() {
  const pw = trace.w - PAD.l - PAD.r;
  const ph = trace.h - PAD.t - PAD.b;
  const vTop = Math.ceil((scene!.vMax * 3.6) / 50) * 50;
  return {
    pw,
    ph,
    vTop,
    sx: (s: number) => PAD.l + (s / scene!.track.length) * pw,
    sy: (v: number) => PAD.t + ph - ((v * 3.6) / vTop) * ph,
  };
}

function drawTrace(sa: Sample, sb: Sample | null): void {
  const { ctx, w, h, dpr } = trace;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!scene) return;
  const { ph, vTop, sx, sy } = traceGeometry();
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#8b93a1";
  ctx.strokeStyle = "#262a33";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let v = 0; v <= vTop; v += 50) {
    const y = sy(v / 3.6);
    ctx.beginPath();
    ctx.moveTo(PAD.l, y);
    ctx.lineTo(w - PAD.r, y);
    ctx.stroke();
    if (v % 100 === 0) ctx.fillText(String(v), PAD.l - 6, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let km = 0; km * 1000 <= scene.track.length; km++) {
    ctx.fillText(`${km} km`, sx(km * 1000), PAD.t + ph + 5);
  }
  const line = (lap: Lap, color: string, width: number) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    lap.s.forEach((s, i) => (i ? ctx.lineTo(sx(s), sy(lap.v[i])) : ctx.moveTo(sx(s), sy(lap.v[i]))));
    ctx.stroke();
  };
  if (scene.b) line(scene.b, COLOR_B, 1.25);
  line(scene.a, COLOR_A, 1.5);

  ctx.strokeStyle = "#e5e7eb55";
  ctx.beginPath();
  ctx.moveTo(sx(sa.s), PAD.t);
  ctx.lineTo(sx(sa.s), PAD.t + ph);
  ctx.stroke();
  const dot = (s: Sample, color: string) => {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(sx(s.s), sy(s.v), 4, 0, 2 * Math.PI);
    ctx.fill();
  };
  if (sb) dot(sb, COLOR_B);
  dot(sa, COLOR_A);
}

function drawGG(): void {
  const { ctx, w, h, dpr } = gg;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!scene) return;
  const r = Math.min(w, h) / 2 - 18;
  if (r <= 0) return; // not laid out yet
  const cx = w / 2;
  const cy = h / 2;
  const k = r / (scene.gMax * G);
  ctx.font = "11px system-ui, sans-serif";
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#262a33";
  ctx.fillStyle = "#8b93a1";
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  for (let g = 1; g <= scene.gMax; g++) {
    ctx.beginPath();
    ctx.arc(cx, cy, g * G * k, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.fillText(`${g}g`, cx + g * G * k * 0.71 + 2, cy - g * G * k * 0.71);
  }
  ctx.beginPath();
  ctx.moveTo(cx - r, cy);
  ctx.lineTo(cx + r, cy);
  ctx.moveTo(cx, cy - r);
  ctx.lineTo(cx, cy + r);
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.fillText("accel", cx, cy - r - 2);
  ctx.textBaseline = "top";
  ctx.fillText("brake", cx, cy + r + 2);
  // x: lateral (left turn plotted left), y: longitudinal (accel up)
  const px = (ay: number) => cx - ay * k;
  const py = (ax: number) => cy - ax * k;
  const cloud = (lap: Lap, color: string) => {
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.18;
    for (let i = 0; i < lap.ax.length; i += 2) ctx.fillRect(px(lap.ay[i]) - 1, py(lap.ax[i]) - 1, 2, 2);
    ctx.globalAlpha = 1;
  };
  const trail = (lap: Lap, color: string) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let first = true;
    for (let i = 0; i < lap.t.length && lap.t[i] <= time; i++) {
      if (lap.t[i] < time - 1.5) continue;
      if (first) ctx.moveTo(px(lap.ay[i]), py(lap.ax[i]));
      else ctx.lineTo(px(lap.ay[i]), py(lap.ax[i]));
      first = false;
    }
    ctx.stroke();
    const s = sampleAt(lap, time);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(px(s.ay), py(s.ax), 5, 0, 2 * Math.PI);
    ctx.fill();
  };
  if (scene.b) cloud(scene.b, COLOR_B);
  cloud(scene.a, COLOR_A);
  if (scene.b) trail(scene.b, COLOR_B);
  trail(scene.a, COLOR_A);
}

function setBars(suffix: string, s: Sample): void {
  $(`speed-${suffix}`).textContent = (s.v * 3.6).toFixed(0);
  $(`steer-${suffix}`).style.left = `${50 - 50 * s.steer}%`; // positive steer = left
  const pedal = $(`pedal-${suffix}`);
  pedal.style.width = `${50 * Math.abs(s.pedal)}%`;
  pedal.style.left = s.pedal >= 0 ? "50%" : `${50 - 50 * Math.abs(s.pedal)}%`;
  pedal.style.background = s.pedal >= 0 ? "#22c55e" : "#ef4444";
}

function render(): void {
  if (!scene) {
    drawMap({} as Sample, null);
    return;
  }
  const sa = sampleAt(scene.a, time);
  const sb = scene.b ? sampleAt(scene.b, time) : null;
  drawMap(sa, sb);
  drawTrace(sa, sb);
  drawGG();
  setBars("a", sa);
  if (sb) setBars("b", sb);
  $("clock").textContent = formatTime(time);
  ($("scrub") as HTMLInputElement).value = String(time);
  $("dist").textContent = `${(sa.s / 1000).toFixed(2)} km`;
  const tb = scene.b ? timeAtDistance(scene.b, sa.s) : null;
  const ta = timeAtDistance(scene.a, sa.s);
  $("gap").textContent = tb !== null && ta !== null ? `${tb - ta >= 0 ? "+" : ""}${(tb - ta).toFixed(2)}` : "–";
}

// ---- loading and controls -----------------------------------------------------

const lapLabel = (lap: Lap | null) =>
  !lap ? "–" : lap.completed && lap.lap_time !== null ? formatTime(lap.lap_time) : "DNF";

function fillSelect(id: string, values: string[], keep: string | null, extra: string[] = []): void {
  const sel = $<HTMLSelectElement>(id);
  sel.replaceChildren(...[...extra, ...values].map((v) => new Option(v, v)));
  if (keep && [...extra, ...values].includes(keep)) sel.value = keep;
}

async function load(): Promise<void> {
  const track = $<HTMLSelectElement>("track").value;
  const runA = $<HTMLSelectElement>("run-a").value;
  const runB = $<HTMLSelectElement>("run-b").value;
  const hasB = runB !== "none" && (index.runs[runB] ?? []).includes(track);
  $("status").textContent = "Loading…";
  try {
    const [t, a, b] = await Promise.all([
      loadTrack(track),
      loadLap(runA, track),
      hasB ? loadLap(runB, track) : Promise.resolve(null),
    ]);
    scene = buildScene(t, a, b);
    $("status").textContent = `${t.name} · ${(t.length / 1000).toFixed(2)} km`;
  } catch (err) {
    scene = null;
    $("status").textContent = `Could not load telemetry: ${(err as Error).message}`;
    return;
  }
  $("name-a").textContent = runA;
  $("name-b").textContent = hasB ? runB : "no ghost";
  $("lap-a").textContent = lapLabel(scene.a);
  $("lap-b").textContent = lapLabel(scene.b);
  document.querySelector<HTMLElement>(".card.b")!.style.opacity = hasB ? "1" : "0.4";
  $("v-min").textContent = `${(scene.vMin * 3.6).toFixed(0)} km/h`;
  $("v-max").textContent = `${(scene.vMax * 3.6).toFixed(0)} km/h`;
  const scrub = $<HTMLInputElement>("scrub");
  scrub.max = String(scene.end);
  time = 0;
  needsFit = true;
  if (follow) setFollow(true);
}

function onRunAChange(): void {
  const runA = $<HTMLSelectElement>("run-a").value;
  fillSelect("track", index.runs[runA] ?? [], $<HTMLSelectElement>("track").value);
  void load();
}

function setPlaying(on: boolean): void {
  playing = on && scene !== null;
  if (playing && scene && time >= scene.end) time = 0;
  $("play").textContent = playing ? "❚❚" : "▶";
  $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
}

function seek(t: number): void {
  if (scene) time = Math.min(Math.max(t, 0), scene.end);
}

function wireControls(): void {
  $("track").addEventListener("change", () => void load());
  $("run-a").addEventListener("change", onRunAChange);
  $("run-b").addEventListener("change", () => void load());
  $("play").addEventListener("click", () => setPlaying(!playing));
  $("rate").addEventListener("change", (e) => (rate = Number((e.target as HTMLSelectElement).value)));
  $("scrub").addEventListener("input", (e) => seek(Number((e.target as HTMLInputElement).value)));
  $("fit").addEventListener("click", () => {
    setFollow(false);
    fitView();
  });
  $("follow").addEventListener("click", () => setFollow(!follow));
  window.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLSelectElement) return;
    if (e.code === "Space") {
      e.preventDefault();
      setPlaying(!playing);
    } else if (e.code === "ArrowRight") seek(time + 1);
    else if (e.code === "ArrowLeft") seek(time - 1);
  });

  trace.canvas.addEventListener("click", (e) => {
    if (!scene) return;
    const { pw } = traceGeometry();
    const s = ((e.offsetX - PAD.l) / pw) * scene.track.length;
    const t = timeAtDistance(scene.a, Math.min(Math.max(s, 0), scene.track.length));
    if (t !== null) seek(t);
  });

  map.canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const f = Math.exp(-e.deltaY * 0.0015);
      // keep the world point under the cursor fixed
      const wx = view.cx + (e.offsetX - map.w / 2) / view.scale;
      const wy = view.cy - (e.offsetY - map.h / 2) / view.scale;
      view.scale = Math.min(Math.max(view.scale * f, 0.02), 60);
      if (!follow) {
        view.cx = wx - (e.offsetX - map.w / 2) / view.scale;
        view.cy = wy + (e.offsetY - map.h / 2) / view.scale;
      }
    },
    { passive: false },
  );
  let drag: { x: number; y: number } | null = null;
  map.canvas.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY };
    map.canvas.setPointerCapture(e.pointerId);
  });
  map.canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    if (follow) setFollow(false);
    view.cx -= (e.clientX - drag.x) / view.scale;
    view.cy += (e.clientY - drag.y) / view.scale;
    drag = { x: e.clientX, y: e.clientY };
  });
  map.canvas.addEventListener("pointerup", () => (drag = null));
}

let last = performance.now();
function frame(now: number): void {
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;
  if (playing && scene) {
    time += dt * rate;
    if (time >= scene.end) {
      time = scene.end;
      setPlaying(false);
    }
  }
  try {
    render();
  } finally {
    requestAnimationFrame(frame);
  }
}

async function main(): Promise<void> {
  wireControls();
  requestAnimationFrame(frame);
  try {
    index = await loadIndex();
  } catch {
    $("status").textContent = "No telemetry found. Run scripts/export_telemetry.py first.";
    return;
  }
  const runs = Object.keys(index.runs);
  if (runs.length === 0) {
    $("status").textContent = "No runs in index.json.";
    return;
  }
  fillSelect("run-a", runs, runs[0]);
  fillSelect("run-b", runs, runs[1] ?? "none", ["none"]);
  fillSelect("track", index.runs[runs[0]], "Monza");
  await load();
}

void main();
