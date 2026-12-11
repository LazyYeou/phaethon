"""Real circuit surroundings from OpenStreetMap for the web viewer.

Usage: uv run python scripts/osm_scenery.py [--tracks Monza Spa ...] [--refresh]

For each circuit: download raceways near its approximate location (Overpass API), fit the
track centerline onto them, download land use, water, buildings and roads around the
fitted track, and write telemetry/scenery/<track>.json.gz in the track's own frame.
Raw Overpass responses are cached in data/osm/. Map data (c) OpenStreetMap contributors,
available under the Open Database License (ODbL).
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from phaethon.track.loader import load_track
from phaethon.track.osm import build_scenery, densify, fit_rigid, to_latlon, to_local

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "osm"
OUT = ROOT / "telemetry" / "scenery"
# public Overpass instances serving the same OSM data; retries rotate through them
OVERPASS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
MARGIN = 500.0  # m of scenery around the track
MAX_RESIDUAL = 6.0  # m; worse fits are rejected

# Approximate circuit locations (lat, lon); only used to search for the raceway.
LOCATIONS = {
    "Austin": (30.1328, -97.6411),
    "BrandsHatch": (51.3569, 0.2630),
    "Budapest": (47.5789, 19.2486),
    "Catalunya": (41.5700, 2.2611),
    "Hockenheim": (49.3278, 8.5656),
    "IMS": (39.7950, -86.2347),
    "Melbourne": (-37.8497, 144.9680),
    "MexicoCity": (19.4042, -99.0907),
    "Montreal": (45.5048, -73.5272),
    "Monza": (45.6156, 9.2811),
    "MoscowRaceway": (55.9939, 35.5617),
    "Norisring": (49.4307, 11.1238),
    "Nuerburgring": (50.3356, 6.9475),
    "Oschersleben": (52.0272, 11.2803),
    "Sakhir": (26.0325, 50.5106),
    "SaoPaulo": (-23.7036, -46.6997),
    "Sepang": (2.7608, 101.7381),
    "Shanghai": (31.3389, 121.2197),
    "Silverstone": (52.0786, -1.0169),
    "Sochi": (43.4057, 39.9578),
    "Spa": (50.4372, 5.9714),
    "Spielberg": (47.2197, 14.7647),
    "Suzuka": (34.8431, 136.5410),
    "YasMarina": (24.4672, 54.6031),
    "Zandvoort": (52.3888, 4.5409),
}

FEATURES = """
[out:json][timeout:180];
(
  way["natural"~"^(water|wood|scrub|heath|sand|beach|wetland|grassland|bare_rock)$"]({b});
  relation["natural"~"^(water|wood|scrub|wetland|grassland)$"]({b});
  way["water"]({b});
  way["landuse"]({b});
  relation["landuse"]({b});
  way["leisure"~"^(park|garden|golf_course|pitch|track|stadium)$"]({b});
  way["building"]({b});
  way["highway"]({b});
  way["amenity"="parking"]({b});
  way["waterway"~"^(river|canal|stream)$"]({b});
  way["railway"="rail"]({b});
);
out geom;
"""


def overpass(query: str, cache: Path, refresh: bool) -> dict:
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    data = urllib.parse.urlencode({"data": query}).encode()
    for attempt in range(6):
        url = OVERPASS[attempt % len(OVERPASS)]
        req = urllib.request.Request(url, data=data, headers={"User-Agent": "phaethon-viewer/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=240) as res:
                body = res.read()
            parsed = json.loads(body)  # busy servers can answer 200 with an HTML error page
            break
        except (OSError, json.JSONDecodeError) as err:
            if attempt == 5:
                raise OSError(f"overpass failed after retries: {err}") from err
            print(f"  overpass error ({err}); retrying", flush=True)
            time.sleep(20 * (attempt + 1))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(body)
    time.sleep(2)  # be polite to the shared public instances
    return parsed


def process(name: str, refresh: bool) -> str:
    lat0, lon0 = LOCATIONS[name]
    track = load_track(name)
    raw = overpass(
        f'[out:json][timeout:90];way["highway"="raceway"](around:6000,{lat0},{lon0});out geom;',
        CACHE / f"{name}-raceway.json",
        refresh,
    )
    lines = [
        to_local(
            np.array([g["lat"] for g in w["geometry"]]),
            np.array([g["lon"] for g in w["geometry"]]),
            lat0,
            lon0,
        )
        for w in raw["elements"]
        if w.get("geometry")
    ]
    if not lines:
        return "no raceway in OSM near the given location"
    centerline = np.stack([track.x, track.y], 1)[::4]
    fit = fit_rigid(centerline, densify(lines))
    if fit.residual > MAX_RESIDUAL:
        return f"raceway fit rejected (mean error {fit.residual:.1f} m)"

    lo = np.minimum(track.left.min(0), track.right.min(0)) - MARGIN
    hi = np.maximum(track.left.max(0), track.right.max(0)) + MARGIN
    corners = fit.to_osm(np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]]))
    ll = to_latlon(corners, lat0, lon0)
    bbox = f"{ll[:, 0].min():.6f},{ll[:, 1].min():.6f},{ll[:, 0].max():.6f},{ll[:, 1].max():.6f}"
    feats = overpass(FEATURES.replace("{b}", bbox), CACHE / f"{name}-features.json", refresh)
    scenery = build_scenery(feats["elements"], fit, lat0, lon0, np.concatenate([lo, hi]))
    scenery |= {
        "bounds": [round(float(v), 1) for v in np.concatenate([lo, hi])],
        "fit_error_m": round(fit.residual, 2),
        "attribution": "© OpenStreetMap contributors",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json.gz"
    path.write_bytes(gzip.compress(json.dumps(scenery, separators=(",", ":")).encode(), mtime=0))
    counts = {k: len(v) for k, v in scenery["polygons"].items() if v}
    return f"fit {fit.residual:.2f} m, {path.stat().st_size // 1024} KB, {counts}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", nargs="+", default=sorted(LOCATIONS))
    parser.add_argument("--refresh", action="store_true", help="ignore cached Overpass data")
    args = parser.parse_args()
    for name in args.tracks:
        try:
            result = process(name, args.refresh)
        except OSError as err:  # network failure on one circuit should not stop the rest
            result = f"failed: {err}"
        print(f"{name:14s} {result}", flush=True)


if __name__ == "__main__":
    main()
