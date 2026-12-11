// Top-down scenery: OpenStreetMap surroundings when available (land use, water, roads,
// buildings), otherwise generated woods; plus asphalt, rubbered racing line, kerbs,
// run-off, gravel traps, start grid and trees. Built once per circuit in metres.

import type { Scenery, TrackData } from "./data";

const ROAD_LAYERS = {
  waterway: { color: "#3f78ab", width: 7 },
  railway: { color: "#5e5852", width: 3 },
  path: { color: "#cdbf98", width: 1.8 },
  minor_road: { color: "#8e9094", width: 4.5 },
  road: { color: "#86888d", width: 8 },
  major_road: { color: "#7d7f84", width: 14 },
  raceway: { color: "#55575c", width: 10 }, // pit lane, other layouts
} as const;
type RoadLayer = keyof typeof ROAD_LAYERS;

/** Land cover drawn as individual polygons (they may have holes), bottom to top. */
const AREA_STYLE: Record<string, string> = {
  farmland: "#a3ad68",
  residential: "#b7b0a3",
  industrial: "#a9a6a8",
  grass: "#79a84d",
  scrub: "#6b8c43",
  sand: "#d8c79a",
  water: "#3f78ab",
  forest: "#3b6a33",
  parking: "#7c7e82",
  building: "#d4d0c8",
  grandstand: "#c3cad6",
};
const AREA_ORDER = Object.keys(AREA_STYLE);
const BIG_BUILDING = 60; // m; larger buildings are culled individually, not by tile

const LAYERS = [
  ...(Object.keys(ROAD_LAYERS) as RoadLayer[]),
  "rubber",
  "building",
  "buildingShadow",
  "grandstand",
  "surface",
  "runoff",
  "gravel",
  "lines",
  "kerbRed",
  "kerbWhite",
  "shadow",
  "canopy",
  "light",
] as const;
type LayerName = (typeof LAYERS)[number];

/** Square of the world with its own paths, so only tiles on screen are drawn. */
interface Tile extends Record<LayerName, Path2D> {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

class Tiles {
  readonly map = new Map<string, Tile>();
  /** Path for a layer in the tile containing (x, y). */
  at(x: number, y: number, layer: LayerName): Path2D {
    const tx = Math.floor(x / TILE);
    const ty = Math.floor(y / TILE);
    const key = `${tx},${ty}`;
    let tile = this.map.get(key);
    if (!tile) {
      const paths = Object.fromEntries(LAYERS.map((l) => [l, new Path2D()])) as Record<LayerName, Path2D>;
      // geometry starting in a tile may reach TILE_MARGIN metres beyond it
      tile = {
        ...paths,
        x0: tx * TILE - TILE_MARGIN,
        y0: ty * TILE - TILE_MARGIN,
        x1: (tx + 1) * TILE + TILE_MARGIN,
        y1: (ty + 1) * TILE + TILE_MARGIN,
      };
      this.map.set(key, tile);
    }
    return tile[layer];
  }
}

interface Area {
  cls: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  path: Path2D;
}

export interface World {
  tiles: Tile[];
  areas: Area[];
  attribution: string | null;
  checkBlack: Path2D;
  checkWhite: Path2D;
  grid: Path2D;
  grass: CanvasPattern;
  asphalt: CanvasPattern;
  sand: CanvasPattern;
}

const TILE = 250; // m
const TILE_MARGIN = 45; // m
const TREE_CLEARANCE = 42; // m from the centerline

function mulberry32(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** Seamless noise tile: per-pixel grain plus soft blobs, wrapped at the borders. */
function noiseTile(
  size: number,
  base: [number, number, number],
  grain: number,
  blobs: { color: string; count: number; r: [number, number] }[],
  rand: () => number,
): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d")!;
  const img = g.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    const n = (rand() - 0.5) * grain;
    img.data[4 * i] = base[0] + n;
    img.data[4 * i + 1] = base[1] + n;
    img.data[4 * i + 2] = base[2] + n * 0.6;
    img.data[4 * i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  for (const blob of blobs) {
    g.fillStyle = blob.color;
    for (let i = 0; i < blob.count; i++) {
      const x = rand() * size;
      const y = rand() * size;
      const r = blob.r[0] + rand() * (blob.r[1] - blob.r[0]);
      for (const dx of [-size, 0, size])
        for (const dy of [-size, 0, size]) {
          g.beginPath();
          g.arc(x + dx, y + dy, r, 0, 2 * Math.PI);
          g.fill();
        }
    }
  }
  return c;
}

function pattern(ctx: CanvasRenderingContext2D, tile: HTMLCanvasElement, mPerPx: number) {
  const p = ctx.createPattern(tile, "repeat")!;
  p.setTransform(new DOMMatrix().scaleSelf(mPerPx, mPerPx));
  return p;
}

function quad(p: Path2D, a: number[], b: number[], c: number[], d: number[]): void {
  p.moveTo(a[0], a[1]);
  p.lineTo(b[0], b[1]);
  p.lineTo(c[0], c[1]);
  p.lineTo(d[0], d[1]);
  p.closePath();
}

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

function ringsPath(rings: number[][], dx = 0, dy = 0): Path2D {
  const p = new Path2D();
  for (const r of rings) {
    p.moveTo(r[0] + dx, r[1] + dy);
    for (let i = 2; i < r.length; i += 2) p.lineTo(r[i] + dx, r[i + 1] + dy);
    p.closePath();
  }
  return p;
}

function bbox(rings: number[][]): [number, number, number, number] {
  let [x0, y0, x1, y1] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const r of rings)
    for (let i = 0; i < r.length; i += 2) {
      x0 = Math.min(x0, r[i]);
      x1 = Math.max(x1, r[i]);
      y0 = Math.min(y0, r[i + 1]);
      y1 = Math.max(y1, r[i + 1]);
    }
  return [x0, y0, x1, y1];
}

function addScenery(s: Scenery, tiles: Tiles, areas: Area[]): void {
  for (const cls of AREA_ORDER) {
    for (const rings of s.polygons[cls] ?? []) {
      const [x0, y0, x1, y1] = bbox(rings);
      const small = Math.max(x1 - x0, y1 - y0) < BIG_BUILDING;
      if ((cls === "building" || cls === "grandstand") && small) {
        // many small buildings: batch them per tile, with a cast shadow
        tiles.at(rings[0][0], rings[0][1], cls).addPath(ringsPath(rings));
        tiles.at(rings[0][0], rings[0][1], "buildingShadow").addPath(ringsPath(rings, 1.8, -1.8));
        continue;
      }
      areas.push({ cls, x0, y0, x1, y1, path: ringsPath(rings) });
    }
  }
  for (const layer of Object.keys(ROAD_LAYERS) as RoadLayer[]) {
    for (const pts of s.lines[layer] ?? []) {
      for (let i = 0; i + 3 < pts.length; i += 2) {
        // split long segments so per-tile culling never drops a visible piece
        const [ax, ay, bx, by] = [pts[i], pts[i + 1], pts[i + 2], pts[i + 3]];
        const n = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / 30));
        for (let k = 0; k < n; k++) {
          const sx = ax + ((bx - ax) * k) / n;
          const sy = ay + ((by - ay) * k) / n;
          const path = tiles.at(sx, sy, layer);
          path.moveTo(sx, sy);
          path.lineTo(ax + ((bx - ax) * (k + 1)) / n, ay + ((by - ay) * (k + 1)) / n);
        }
      }
    }
  }
}

export function buildWorld(
  ctx: CanvasRenderingContext2D,
  t: TrackData,
  scenery: Scenery | null,
): World {
  const n = t.x.length;
  const rand = mulberry32(hashString(t.name));

  // unit normals toward each edge, and signed curvature (positive = left turn), smoothed
  const nl: number[][] = [];
  const nr: number[][] = [];
  const kappa: number[] = [];
  for (let i = 0; i < n; i++) {
    const lx = t.left_x[i] - t.x[i];
    const ly = t.left_y[i] - t.y[i];
    const rx = t.right_x[i] - t.x[i];
    const ry = t.right_y[i] - t.y[i];
    nl.push([lx / Math.hypot(lx, ly), ly / Math.hypot(lx, ly)]);
    nr.push([rx / Math.hypot(rx, ry), ry / Math.hypot(rx, ry)]);
    const p = (i - 1 + n) % n;
    const q = (i + 1) % n;
    const h1 = Math.atan2(t.y[i] - t.y[p], t.x[i] - t.x[p]);
    const h2 = Math.atan2(t.y[q] - t.y[i], t.x[q] - t.x[i]);
    kappa.push(wrap(h2 - h1) / (0.5 * Math.hypot(t.x[q] - t.x[p], t.y[q] - t.y[p])));
  }
  const W = 7;
  const ks = kappa.map((_, i) => {
    let sum = 0;
    for (let j = -W; j <= W; j++) sum += kappa[(i + j + n) % n];
    return sum / (2 * W + 1);
  });

  const tiles = new Tiles();
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    quad(
      tiles.at(t.x[i], t.y[i], "surface"),
      [t.left_x[i], t.left_y[i]],
      [t.left_x[j], t.left_y[j]],
      [t.right_x[j], t.right_y[j]],
      [t.right_x[i], t.right_y[i]],
    );
  }

  const sides = [
    { ex: t.left_x, ey: t.left_y, nrm: nl, sign: 1 },
    { ex: t.right_x, ey: t.right_y, nrm: nr, sign: -1 },
  ];
  for (const { ex, ey, nrm, sign } of sides) {
    const at = (i: number, off: number) => [ex[i] + nrm[i][0] * off, ey[i] + nrm[i][1] * off];
    const gravelW = (i: number) => Math.min(22, Math.max(0, (-sign * ks[i] - 1 / 220) * 3500));
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const layer = (name: LayerName) => tiles.at(ex[i], ey[i], name);
      // white line painted 0.4 m inside the edge
      const [l0, l1] = [at(i, -0.4), at(j, -0.4)];
      layer("lines").moveTo(l0[0], l0[1]);
      layer("lines").lineTo(l1[0], l1[1]);
      const k = sign * ks[i]; // > 0: this edge is on the inside of the turn
      if (k > 1 / 180 || -k > 1 / 90) {
        const kerb = layer((i >> 1) % 2 ? "kerbRed" : "kerbWhite");
        quad(kerb, at(i, -0.2), at(j, -0.2), at(j, 1.2), at(i, 1.2));
      }
      const gi = gravelW(i);
      const gj = gravelW(j);
      if (gi > 0.5 || gj > 0.5) {
        quad(layer("runoff"), at(i, 0), at(j, 0), at(j, 4.5), at(i, 4.5));
        quad(layer("gravel"), at(i, 4.5), at(j, 4.5), at(j, 4.5 + gj), at(i, 4.5 + gi));
      }
    }
  }

  // chequered start line, two squares deep, and a staggered grid behind it
  const checkBlack = new Path2D();
  const checkWhite = new Path2D();
  const width = Math.hypot(t.left_x[0] - t.right_x[0], t.left_y[0] - t.right_y[0]);
  const u = [(t.left_x[0] - t.right_x[0]) / width, (t.left_y[0] - t.right_y[0]) / width];
  const tl = Math.hypot(t.x[1] - t.x[0], t.y[1] - t.y[0]);
  const tg = [(t.x[1] - t.x[0]) / tl, (t.y[1] - t.y[0]) / tl];
  for (let a = 0; a < width; a += 1) {
    const sz = Math.min(1, width - a);
    for (let b = 0; b < 2; b++) {
      const c0 = [t.right_x[0] + u[0] * a + tg[0] * (b - 1), t.right_y[0] + u[1] * a + tg[1] * (b - 1)];
      quad(
        (Math.floor(a) + b) % 2 ? checkBlack : checkWhite,
        c0,
        [c0[0] + u[0] * sz, c0[1] + u[1] * sz],
        [c0[0] + u[0] * sz + tg[0], c0[1] + u[1] * sz + tg[1]],
        [c0[0] + tg[0], c0[1] + tg[1]],
      );
    }
  }
  const grid = new Path2D();
  const ds = tl;
  for (let k = 1; k <= 10; k++) {
    const i = (n - Math.round((8 * k) / ds) + n) % n;
    const off = k % 2 ? 2.4 : -2.4;
    const j = (i + 1) % n;
    const dl = Math.hypot(t.x[j] - t.x[i], t.y[j] - t.y[i]);
    const d = [(t.x[j] - t.x[i]) / dl, (t.y[j] - t.y[i]) / dl];
    const c = [t.x[i] + nl[i][0] * off, t.y[i] + nl[i][1] * off];
    for (const s of [-1, 1]) {
      const e = [c[0] + nl[i][0] * 0.9 * s, c[1] + nl[i][1] * 0.9 * s];
      grid.moveTo(c[0], c[1]);
      grid.lineTo(e[0], e[1]);
      grid.lineTo(e[0] - d[0] * 1.4, e[1] - d[1] * 1.4);
    }
  }

  // rubber laid down along the racing line: a darker band on the asphalt
  if (t.line_x && t.line_y) {
    const lx = t.line_x;
    const ly = t.line_y;
    for (let i = 0; i < lx.length; i++) {
      const j = (i + 1) % lx.length;
      const p = tiles.at(lx[i], ly[i], "rubber");
      p.moveTo(lx[i], ly[i]);
      p.lineTo(lx[j], ly[j]);
    }
  }

  const areas: Area[] = [];
  if (scenery) {
    addScenery(scenery, tiles, areas);
    // real woods may reach the fence: keep only the track, kerbs and run-off clear
    plantInAreas(areas, clearance(t, 22), rand, tiles);
  } else {
    plantTrees(t, clearance(t, TREE_CLEARANCE), rand, tiles);
  }
  return {
    tiles: [...tiles.map.values()],
    areas,
    attribution: scenery?.attribution ?? null,
    checkBlack,
    checkWhite,
    grid,
    grass: pattern(
      ctx,
      noiseTile(
        256,
        [92, 138, 60],
        26,
        [
          { color: "rgba(120,165,80,0.35)", count: 60, r: [6, 22] },
          { color: "rgba(60,100,40,0.30)", count: 60, r: [5, 18] },
        ],
        rand,
      ),
      0.5,
    ),
    asphalt: pattern(ctx, noiseTile(128, [88, 90, 95], 18, [], rand), 0.15),
    sand: pattern(
      ctx,
      noiseTile(128, [214, 196, 150], 34, [{ color: "rgba(160,140,100,0.4)", count: 200, r: [0.5, 1.2] }], rand),
      0.1,
    ),
  };
}

/** Test "is (x, y) at least ``dist`` metres from the centerline", via a spatial hash. */
function clearance(t: TrackData, dist: number): (x: number, y: number) => boolean {
  const cell = 50;
  const buckets = new Map<string, number[]>();
  for (let i = 0; i < t.x.length; i += 2) {
    const key = `${Math.floor(t.x[i] / cell)},${Math.floor(t.y[i] / cell)}`;
    (buckets.get(key) ?? buckets.set(key, []).get(key)!).push(i);
  }
  return (x: number, y: number) => {
    const cx = Math.floor(x / cell);
    const cy = Math.floor(y / cell);
    for (let dx = -1; dx <= 1; dx++)
      for (let dy = -1; dy <= 1; dy++)
        for (const i of buckets.get(`${cx + dx},${cy + dy}`) ?? [])
          if (Math.hypot(t.x[i] - x, t.y[i] - y) < dist) return false;
    return true;
  };
}

function addTree(tiles: Tiles, px: number, py: number, r: number): void {
  const shadow = tiles.at(px, py, "shadow");
  shadow.moveTo(px + 1.6 + r, py - 1.6);
  shadow.arc(px + 1.6, py - 1.6, r, 0, 2 * Math.PI);
  const canopy = tiles.at(px, py, "canopy");
  canopy.moveTo(px + r, py);
  canopy.arc(px, py, r, 0, 2 * Math.PI);
  const light = tiles.at(px, py, "light");
  light.moveTo(px - 0.3 * r + 0.5 * r, py + 0.3 * r);
  light.arc(px - 0.3 * r, py + 0.3 * r, 0.5 * r, 0, 2 * Math.PI);
}

/** Trees inside real woods (dense), scrub (sparse bushes) and parks (scattered). */
function plantInAreas(
  areas: Area[],
  clear: (x: number, y: number) => boolean,
  rand: () => number,
  tiles: Tiles,
): void {
  const probe = document.createElement("canvas").getContext("2d")!; // identity transform
  const spec: Record<string, { step: number; keep: number; r: [number, number] }> = {
    forest: { step: 7, keep: 0.85, r: [2.4, 5] },
    scrub: { step: 8, keep: 0.35, r: [1.2, 2.2] },
    grass: { step: 14, keep: 0.06, r: [2.5, 5] },
  };
  for (const a of areas) {
    const sp = spec[a.cls];
    if (!sp) continue;
    for (let x = a.x0; x < a.x1; x += sp.step)
      for (let y = a.y0; y < a.y1; y += sp.step) {
        if (rand() > sp.keep) continue;
        const px = x + (rand() - 0.5) * sp.step;
        const py = y + (rand() - 0.5) * sp.step;
        if (!probe.isPointInPath(a.path, px, py, "evenodd") || !clear(px, py)) continue;
        addTree(tiles, px, py, sp.r[0] + rand() * (sp.r[1] - sp.r[0]));
      }
  }
}

/** Generated woods and clearings, used when a circuit has no OpenStreetMap scenery. */
function plantTrees(
  t: TrackData,
  clear: (x: number, y: number) => boolean,
  rand: () => number,
  tiles: Tiles,
): void {
  const xs = [...t.left_x, ...t.right_x];
  const ys = [...t.left_y, ...t.right_y];
  const x0 = Math.min(...xs) - 250;
  const x1 = Math.max(...xs) + 250;
  const y0 = Math.min(...ys) - 250;
  const y1 = Math.max(...ys) + 250;

  // value noise on a 160 m lattice gives woods and clearings
  const lattice = new Map<string, number>();
  const lat = (i: number, j: number) => {
    const key = `${i},${j}`;
    if (!lattice.has(key)) lattice.set(key, rand());
    return lattice.get(key)!;
  };
  const density = (x: number, y: number) => {
    const gx = x / 160;
    const gy = y / 160;
    const i = Math.floor(gx);
    const j = Math.floor(gy);
    const fx = gx - i;
    const fy = gy - j;
    const sx = fx * fx * (3 - 2 * fx);
    const sy = fy * fy * (3 - 2 * fy);
    const top = lat(i, j) + (lat(i + 1, j) - lat(i, j)) * sx;
    const bot = lat(i, j + 1) + (lat(i + 1, j + 1) - lat(i, j + 1)) * sx;
    return top + (bot - top) * sy;
  };

  const step = 9;
  for (let x = x0; x < x1; x += step)
    for (let y = y0; y < y1; y += step) {
      const px = x + (rand() - 0.5) * step;
      const py = y + (rand() - 0.5) * step;
      const d = density(px, py);
      if (rand() > (d - 0.35) * 1.6 || !clear(px, py)) continue;
      addTree(tiles, px, py, 2.2 + rand() * 3);
    }
}

/** Draw the scenery; ctx must already map metres to pixels (scale k px/m). */
export function drawWorld(
  ctx: CanvasRenderingContext2D,
  w: World,
  k: number,
  view: [number, number, number, number],
): void {
  const [x0, y0, x1, y1] = view;
  ctx.fillStyle = w.grass;
  ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  const visible = w.tiles.filter((t) => t.x1 >= x0 && t.x0 <= x1 && t.y1 >= y0 && t.y0 <= y1);
  const fill = (layer: LayerName, style: string | CanvasPattern) => {
    ctx.fillStyle = style;
    for (const t of visible) ctx.fill(t[layer]);
  };
  const areas = w.areas.filter((a) => a.x1 >= x0 && a.x0 <= x1 && a.y1 >= y0 && a.y0 <= y1);
  const drawAreas = (pred: (cls: string) => boolean) => {
    for (const a of areas) {
      if (!pred(a.cls)) continue;
      ctx.fillStyle = AREA_STYLE[a.cls];
      ctx.fill(a.path, "evenodd");
      if (a.cls === "water") {
        ctx.strokeStyle = "rgba(225,215,170,0.8)"; // sandy shore
        ctx.lineWidth = Math.max(1.5, 1 / k);
        ctx.stroke(a.path);
      }
    }
  };
  const isBuilt = (c: string) => c === "building" || c === "grandstand";
  drawAreas((c) => !isBuilt(c));
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const [layer, st] of Object.entries(ROAD_LAYERS) as [RoadLayer, { color: string; width: number }][]) {
    ctx.strokeStyle = st.color;
    ctx.lineWidth = Math.max(st.width, 1 / k);
    for (const t of visible) ctx.stroke(t[layer]);
  }
  fill("runoff", "#6d7076");
  fill("gravel", w.sand);
  fill("surface", w.asphalt);
  ctx.strokeStyle = "rgba(22,22,26,0.22)";
  ctx.lineWidth = 2.4;
  for (const t of visible) ctx.stroke(t.rubber);
  ctx.strokeStyle = "rgba(22,22,26,0.18)";
  ctx.lineWidth = 1.1;
  for (const t of visible) ctx.stroke(t.rubber);
  ctx.strokeStyle = "#eef0f2";
  ctx.lineWidth = Math.max(0.3, 0.8 / k);
  for (const t of visible) ctx.stroke(t.lines);
  fill("kerbRed", "#c8102e");
  fill("kerbWhite", "#f4f4f4");
  ctx.fillStyle = "#f4f4f4";
  ctx.fill(w.checkWhite);
  ctx.fillStyle = "#111";
  ctx.fill(w.checkBlack);
  ctx.strokeStyle = "#f4f4f4";
  ctx.lineWidth = 0.25;
  ctx.stroke(w.grid);
  fill("buildingShadow", "rgba(0,0,0,0.3)");
  fill("building", AREA_STYLE.building);
  fill("grandstand", AREA_STYLE.grandstand);
  drawAreas(isBuilt);
  ctx.strokeStyle = "rgba(60,58,54,0.55)";
  ctx.lineWidth = Math.max(0.3, 0.6 / k);
  for (const t of visible) ctx.stroke(t.building);
  fill("shadow", "rgba(0,0,0,0.28)");
  fill("canopy", "#2c5a29");
  fill("light", "#43793a");
}
