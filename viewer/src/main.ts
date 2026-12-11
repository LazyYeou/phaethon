import "./style.css";
import { LIVERIES, drawCar } from "./car";
import {
  type Index,
  type Lap,
  type Sample,
  type Scenery,
  type TrackData,
  duration,
  loadIndex,
  loadLap,
  loadScenery,
  loadTrack,
  sampleAt,
  timeAtDistance,
} from "./data";
import { type World, buildWorld, drawWorld } from "./world";

const COLOR_A = "#3d7cf2";
const COLOR_B = "#e3342f";
const G = 9.81;
const RAMP = [
  [109, 40, 217],
  [37, 99, 235],
  [16, 185, 129],
  [250, 204, 21],
];
const BUCKETS = 32;
const CHART_FONT = "italic bold 10px 'Arial Narrow', Arial, sans-serif";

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

/** "pursuit-cautious" -> "CAU": last word, three letters, like a timing-screen code. */
const code = (run: string) => (run.split(/[-_]/).pop() ?? run).slice(0, 3).toUpperCase();

// ---- canvases ---------------------------------------------------------------

interface Surface {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  w: number;
  h: number;
  dpr: number;
}

let needsFit = true;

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
  world: World;
  a: Lap;
  b: Lap | null;
  speedPaths: Path2D[]; // lap A split into speed buckets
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
let follow = true;
let showSpeed = false;
const view = { cx: 0, cy: 0, scale: 6 };
const cache = { canvas: document.createElement("canvas"), key: "" };

function buildScene(track: TrackData, a: Lap, b: Lap | null, scenery: Scenery | null): Scene {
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
  const accels = [a, ...(b ? [b] : [])].flatMap((l) => [...l.ax, ...l.ay].map(Math.abs));
  return {
    track,
    world: buildWorld(map.ctx, track, scenery),
    a,
    b,
    speedPaths,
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
  view.scale = 0.85 * Math.min(map.w / (x1 - x0), map.h / (y1 - y0));
}

function setFollow(on: boolean): void {
  follow = on;
  $("follow").setAttribute("aria-pressed", String(on));
  if (on) view.scale = Math.max(view.scale, 6);
}

// ---- drawing ----------------------------------------------------------------

function drawMap(sa: Sample, sb: Sample | null): void {
  const { ctx, w, h, dpr } = map;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#3d6a2a";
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
  const half = [w / 2 / k, h / 2 / k];
  const rect: [number, number, number, number] = [
    view.cx - half[0],
    view.cy - half[1],
    view.cx + half[0],
    view.cy + half[1],
  ];
  const worldToScreen = ctx.getTransform();
  if (follow) {
    drawWorldTiles(ctx, scene, k, rect);
  } else {
    // static camera: render the scenery once and reuse the bitmap
    const key = `${scene.track.name},${view.cx},${view.cy},${k},${map.canvas.width},${map.canvas.height}`;
    if (cache.key !== key) {
      cache.canvas.width = map.canvas.width;
      cache.canvas.height = map.canvas.height;
      const c = cache.canvas.getContext("2d")!;
      c.setTransform(worldToScreen);
      drawWorld(c, scene.world, k, rect);
      cache.key = key;
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(cache.canvas, 0, 0);
    ctx.setTransform(worldToScreen);
  }
  if (showSpeed) {
    ctx.lineCap = "round";
    ctx.lineWidth = Math.max(0.8, 3 / k);
    scene.speedPaths.forEach((p, i) => {
      ctx.strokeStyle = ramp((i + 0.5) / BUCKETS);
      ctx.stroke(p);
    });
  }
  const grow = Math.max(1, 16 / (5.6 * k));
  if (sb) drawCar(ctx, sb, LIVERIES[1], grow, 0.8);
  drawCar(ctx, sa, LIVERIES[0], grow, 1);
}

// Moving camera: the scenery is rasterised into 512 px tiles per zoom level (half-octave
// steps) and reused while the car drives; only tiles coming into view are rendered.
const TILE_PX = 512;
const MAX_TILES = 64;
const tiles = new Map<string, HTMLCanvasElement>(); // insertion order = LRU order
let tilesFor = "";

function worldTile(world: World, level: number, tx: number, ty: number, m: number): HTMLCanvasElement {
  const key = `${level},${tx},${ty}`;
  const hit = tiles.get(key);
  if (hit) {
    tiles.delete(key);
    tiles.set(key, hit);
    return hit;
  }
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = TILE_PX;
  const c = canvas.getContext("2d")!;
  const ppm = TILE_PX / m;
  c.setTransform(ppm, 0, 0, -ppm, -tx * m * ppm, (ty + 1) * m * ppm);
  drawWorld(c, world, level, [tx * m, ty * m, (tx + 1) * m, (ty + 1) * m]);
  tiles.set(key, canvas);
  if (tiles.size > MAX_TILES) tiles.delete(tiles.keys().next().value!);
  return canvas;
}

function drawWorldTiles(
  ctx: CanvasRenderingContext2D,
  s: Scene,
  k: number,
  [x0, y0, x1, y1]: [number, number, number, number],
): void {
  if (tilesFor !== s.track.name) {
    tiles.clear();
    tilesFor = s.track.name;
  }
  const level = 2 ** (Math.round(Math.log2(k) * 2) / 2);
  const m = TILE_PX / (level * map.dpr); // tile size in metres
  for (let tx = Math.floor(x0 / m); tx <= Math.floor(x1 / m); tx++)
    for (let ty = Math.floor(y0 / m); ty <= Math.floor(y1 / m); ty++) {
      const img = worldTile(s.world, level, tx, ty, m);
      ctx.save();
      ctx.translate(tx * m, (ty + 1) * m);
      ctx.scale(m / TILE_PX, -m / TILE_PX);
      ctx.drawImage(img, 0, 0, TILE_PX + 0.75, TILE_PX + 0.75); // hide seams
      ctx.restore();
    }
}

// Chart backgrounds (grid, full-lap traces, G-G cloud) only change with the scene, so they
// are drawn once into an offscreen layer; each frame only adds the moving markers.
let sceneId = 0;
const layers = new Map<Surface, { key: string; canvas: HTMLCanvasElement }>();

function withStaticLayer(sf: Surface, draw: (c: CanvasRenderingContext2D) => void): void {
  const key = `${sceneId},${sf.canvas.width},${sf.canvas.height}`;
  let layer = layers.get(sf);
  if (!layer || layer.key !== key) {
    const canvas = layer?.canvas ?? document.createElement("canvas");
    canvas.width = sf.canvas.width;
    canvas.height = sf.canvas.height;
    const c = canvas.getContext("2d")!;
    c.setTransform(sf.dpr, 0, 0, sf.dpr, 0, 0);
    draw(c);
    layer = { key, canvas };
    layers.set(sf, layer);
  }
  sf.ctx.setTransform(1, 0, 0, 1, 0, 0);
  sf.ctx.drawImage(layer.canvas, 0, 0);
  sf.ctx.setTransform(sf.dpr, 0, 0, sf.dpr, 0, 0);
}

const PAD = { l: 34, r: 10, t: 8, b: 18 };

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
  const sc = scene;
  withStaticLayer(trace, (ctx) => {
    ctx.font = CHART_FONT;
    ctx.fillStyle = "#aab0bb";
    ctx.strokeStyle = "rgba(255,255,255,0.1)";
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
    for (let km = 0; km * 1000 <= sc.track.length; km++) {
      ctx.fillText(`${km} KM`, sx(km * 1000), PAD.t + ph + 4);
    }
    const line = (lap: Lap, color: string, width: number) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      lap.s.forEach((s, i) => (i ? ctx.lineTo(sx(s), sy(lap.v[i])) : ctx.moveTo(sx(s), sy(lap.v[i]))));
      ctx.stroke();
    };
    if (sc.b) line(sc.b, COLOR_B, 1.25);
    line(sc.a, COLOR_A, 1.5);
  });

  ctx.strokeStyle = "rgba(255,210,0,0.6)";
  ctx.beginPath();
  ctx.moveTo(sx(sa.s), PAD.t);
  ctx.lineTo(sx(sa.s), PAD.t + ph);
  ctx.stroke();
  const dot = (s: Sample, color: string) => {
    ctx.fillStyle = color;
    ctx.strokeStyle = "#fff";
    ctx.beginPath();
    ctx.arc(sx(s.s), sy(s.v), 4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  };
  if (sb) dot(sb, COLOR_B);
  dot(sa, COLOR_A);
}

function drawGG(): void {
  const { ctx, w, h, dpr } = gg;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const r = Math.min(w, h) / 2 - 18;
  if (!scene || r <= 0) return; // not laid out yet
  const cx = w / 2;
  const cy = h / 2;
  const k = r / (scene.gMax * G);
  // x: lateral (left turn plotted left), y: longitudinal (accel up)
  const px = (ay: number) => cx - ay * k;
  const py = (ax: number) => cy - ax * k;
  const sc = scene;
  withStaticLayer(gg, (ctx) => {
    ctx.font = CHART_FONT;
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.fillStyle = "#aab0bb";
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    for (let g = 1; g <= sc.gMax; g++) {
      ctx.beginPath();
      ctx.arc(cx, cy, g * G * k, 0, 2 * Math.PI);
      ctx.stroke();
      if (g % 2 === 0 || sc.gMax <= 3) ctx.fillText(`${g}G`, cx + g * G * k * 0.71 + 2, cy - g * G * k * 0.71);
    }
    ctx.beginPath();
    ctx.moveTo(cx - r, cy);
    ctx.lineTo(cx + r, cy);
    ctx.moveTo(cx, cy - r);
    ctx.lineTo(cx, cy + r);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText("ACCEL", cx, cy - r - 2);
    ctx.textBaseline = "top";
    ctx.fillText("BRAKE", cx, cy + r + 2);
    const cloud = (lap: Lap, color: string) => {
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.2;
      for (let i = 0; i < lap.ax.length; i += 2) ctx.fillRect(px(lap.ay[i]) - 1, py(lap.ax[i]) - 1, 2, 2);
      ctx.globalAlpha = 1;
    };
    if (sc.b) cloud(sc.b, COLOR_B);
    cloud(sc.a, COLOR_A);
  });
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
    ctx.strokeStyle = "#fff";
    ctx.beginPath();
    ctx.arc(px(s.ay), py(s.ax), 5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  };
  if (scene.b) trail(scene.b, COLOR_B);
  trail(scene.a, COLOR_A);
}

function setCarBox(suffix: string, s: Sample): void {
  $(`speed-${suffix}`).textContent = (s.v * 3.6).toFixed(0);
  $(`thr-${suffix}`).style.width = `${100 * Math.max(0, s.pedal)}%`;
  $(`brk-${suffix}`).style.width = `${100 * Math.max(0, -s.pedal)}%`;
  $(`steer-${suffix}`).style.left = `${50 - 50 * s.steer}%`; // positive steer = left
}

interface Entry {
  id: "a" | "b";
  lap: Lap;
  s: Sample;
}

/** Running order like a timing tower: by distance, interval measured at the same point. */
function updateTower(entries: Entry[]): void {
  const finished = (e: Entry) => e.lap.completed && time >= duration(e.lap);
  entries.sort((p, q) => {
    if (finished(p) && finished(q)) return duration(p.lap) - duration(q.lap);
    return q.s.s - p.s.s;
  });
  const leader = entries[0];
  entries.forEach((e, i) => {
    const row = $(`row-${e.id}`);
    row.style.order = String(i);
    row.querySelector(".pos")!.textContent = String(i + 1);
    $(`pos-${e.id}`).textContent = String(i + 1);
    const gapEl = row.querySelector<HTMLElement>(".gap")!;
    gapEl.classList.toggle("leader", i === 0);
    if (i === 0) {
      gapEl.textContent = finished(e) ? formatTime(duration(e.lap)) : "LEADER";
      return;
    }
    if (!e.lap.completed && time >= duration(e.lap)) {
      gapEl.textContent = "DNF";
      return;
    }
    const tLeader = finished(e) ? duration(leader.lap) : timeAtDistance(leader.lap, e.s.s);
    const tSelf = finished(e) ? duration(e.lap) : time;
    gapEl.textContent = tLeader === null ? "–" : `+${Math.max(0, tSelf - tLeader).toFixed(3)}`;
  });
  const done = entries.every((e) => time >= duration(e.lap));
  $("lap-no").textContent = done ? "FINISH" : "1 / 1";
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
  setCarBox("a", sa);
  const entries: Entry[] = [{ id: "a", lap: scene.a, s: sa }];
  if (scene.b && sb) {
    setCarBox("b", sb);
    entries.push({ id: "b", lap: scene.b, s: sb });
  }
  updateTower(entries);
  $("clock").textContent = formatTime(time);
  ($("scrub") as HTMLInputElement).value = String(time);
}

// ---- loading and controls -----------------------------------------------------

function fillSelect(id: string, values: string[], keep: string | null, extra: string[] = []): void {
  const sel = $<HTMLSelectElement>(id);
  sel.replaceChildren(...[...extra, ...values].map((v) => new Option(v, v)));
  if (keep && [...extra, ...values].includes(keep)) sel.value = keep;
}

function towerRow(id: "a" | "b", run: string): HTMLLIElement {
  const li = document.createElement("li");
  li.id = `row-${id}`;
  li.innerHTML = `<span class="pos"></span><i class="stripe ${id}"></i><b></b><span class="gap"></span>`;
  li.querySelector("b")!.textContent = code(run);
  return li;
}

async function load(): Promise<void> {
  const track = $<HTMLSelectElement>("track").value;
  const runA = $<HTMLSelectElement>("run-a").value;
  const runB = $<HTMLSelectElement>("run-b").value;
  const hasB = runB !== "none" && (index.runs[runB] ?? []).includes(track);
  $("status").textContent = "Loading…";
  try {
    const [t, a, b, scenery] = await Promise.all([
      loadTrack(track),
      loadLap(runA, track),
      hasB ? loadLap(runB, track) : Promise.resolve(null),
      loadScenery(track),
    ]);
    scene = buildScene(t, a, b, scenery);
    sceneId++;
    $("status").textContent = "";
  } catch (err) {
    scene = null;
    $("status").textContent = `Could not load telemetry: ${(err as Error).message}`;
    return;
  }
  $("track-name").textContent = `${scene.track.name} · ${(scene.track.length / 1000).toFixed(3)} km`;
  $("code-a").textContent = code(runA);
  $("name-a").textContent = runA;
  $("code-b").textContent = hasB ? code(runB) : "—";
  $("name-b").textContent = hasB ? runB : "no ghost";
  $("car-b").classList.toggle("ghosted", !hasB);
  $("attribution").textContent = scene.world.attribution ?? "";
  $("tower").replaceChildren(towerRow("a", runA), ...(hasB ? [towerRow("b", runB)] : []));
  $("v-min").textContent = `${(scene.vMin * 3.6).toFixed(0)} KM/H`;
  $("v-max").textContent = `${(scene.vMax * 3.6).toFixed(0)} KM/H`;
  $<HTMLInputElement>("scrub").max = String(scene.end);
  time = 0;
  needsFit = true;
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
  $("speedmap").addEventListener("click", () => {
    showSpeed = !showSpeed;
    $("speedmap").setAttribute("aria-pressed", String(showSpeed));
    $("legend").hidden = !showSpeed;
  });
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
  // the racing-line run leads by default, with the next run as its ghost
  const first = runs.includes("raceline") ? "raceline" : runs[0];
  fillSelect("run-a", runs, first);
  fillSelect("run-b", runs, runs.find((r) => r !== first) ?? "none", ["none"]);
  fillSelect("track", index.runs[first], "Monza");
  await load();
}

void main();
