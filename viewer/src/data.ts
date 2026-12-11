// Loading and sampling of telemetry written by scripts/export_telemetry.py.

export interface Index {
  tracks: string[];
  runs: Record<string, string[]>;
}

export interface TrackData {
  name: string;
  length: number;
  x: number[];
  y: number[];
  left_x: number[];
  left_y: number[];
  right_x: number[];
  right_y: number[];
  line_x?: number[]; // reference racing line, when exported
  line_y?: number[];
}

/** OpenStreetMap surroundings in the track frame (scripts/osm_scenery.py). */
export interface Scenery {
  polygons: Record<string, number[][][]>; // class -> polygons -> rings -> [x0, y0, x1, y1, ...]
  lines: Record<string, number[][]>; // class -> polylines
  bounds: number[];
  attribution: string;
}

export interface Lap {
  run: string;
  track: string;
  completed: boolean;
  lap_time: number | null;
  t: number[];
  x: number[];
  y: number[];
  psi: number[];
  v: number[];
  ax: number[];
  ay: number[];
  steer: number[];
  pedal: number[];
  s: number[];
}

export interface Sample {
  x: number;
  y: number;
  psi: number;
  v: number;
  ax: number;
  ay: number;
  steer: number;
  pedal: number;
  s: number;
}

const url = (path: string) => `${import.meta.env.BASE_URL}${path}`;

async function fetchJson<T>(path: string): Promise<T> {
  const res = await fetch(url(path));
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  let bytes = new Uint8Array(await res.arrayBuffer());
  // some servers already undo the gzip via Content-Encoding; check the magic bytes
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return JSON.parse(new TextDecoder().decode(bytes)) as T;
}

export const loadIndex = () => fetchJson<Index>("index.json");
export const loadTrack = (name: string) => fetchJson<TrackData>(`tracks/${name}.json.gz`);
/** Scenery is optional: circuits without an OSM match fall back to generated scenery. */
export async function loadScenery(track: string): Promise<Scenery | null> {
  try {
    return await fetchJson<Scenery>(`scenery/${track}.json.gz`);
  } catch {
    return null;
  }
}
export const loadLap = (run: string, track: string) =>
  fetchJson<Lap>(`${run}/${track}.json.gz`);

/** Last index i with a[i] <= v (a sorted ascending), clamped to the array. */
function search(a: number[], v: number): number {
  let lo = 0;
  let hi = a.length - 1;
  if (v <= a[lo]) return 0;
  if (v >= a[hi]) return hi;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (a[mid] <= v) lo = mid;
    else hi = mid;
  }
  return lo;
}

export const duration = (lap: Lap) => lap.t[lap.t.length - 1];

/** Linearly interpolated state at time t (held at the last sample after the lap ends). */
export function sampleAt(lap: Lap, t: number): Sample {
  const i = search(lap.t, t);
  const j = Math.min(i + 1, lap.t.length - 1);
  const span = lap.t[j] - lap.t[i];
  const k = span > 0 ? Math.min(1, Math.max(0, (t - lap.t[i]) / span)) : 0;
  const lerp = (a: number[]) => a[i] + (a[j] - a[i]) * k;
  const dpsi = Math.atan2(Math.sin(lap.psi[j] - lap.psi[i]), Math.cos(lap.psi[j] - lap.psi[i]));
  return {
    x: lerp(lap.x),
    y: lerp(lap.y),
    psi: lap.psi[i] + dpsi * k,
    v: lerp(lap.v),
    ax: lerp(lap.ax),
    ay: lerp(lap.ay),
    steer: lerp(lap.steer),
    pedal: lerp(lap.pedal),
    s: lerp(lap.s),
  };
}

/** Time at which the car first covered distance s, or null if it never did. */
export function timeAtDistance(lap: Lap, s: number): number | null {
  if (s > lap.s[lap.s.length - 1] || s < lap.s[0]) return null;
  const i = search(lap.s, s);
  const j = Math.min(i + 1, lap.s.length - 1);
  const span = lap.s[j] - lap.s[i];
  const k = span > 0 ? (s - lap.s[i]) / span : 0;
  return lap.t[i] + (lap.t[j] - lap.t[i]) * k;
}
