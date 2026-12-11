"""Turn OpenStreetMap elements around a circuit into scenery in the track's own frame.

The track CSVs carry no geographic reference, so the OSM raceway is matched to the
centerline with a rigid 2D fit (rotation, translation and an optional mirror) by ICP.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

F64 = NDArray[np.float64]
EARTH_RADIUS = 6_371_000.0  # m

POLYGON_CLASSES = (
    "farmland",
    "residential",
    "industrial",
    "grass",
    "scrub",
    "forest",
    "sand",
    "water",
    "parking",
    "building",
    "grandstand",
)
LINE_CLASSES = ("waterway", "railway", "path", "minor_road", "road", "major_road", "raceway")


def to_local(lat: F64, lon: F64, lat0: float, lon0: float) -> F64:
    """Equirectangular projection around (lat0, lon0): (N, 2) metres, x east, y north."""
    x = np.deg2rad(lon - lon0) * EARTH_RADIUS * np.cos(np.deg2rad(lat0))
    y = np.deg2rad(lat - lat0) * EARTH_RADIUS
    return np.stack([x, y], axis=-1)


def to_latlon(xy: F64, lat0: float, lon0: float) -> F64:
    lat = lat0 + np.rad2deg(xy[..., 1] / EARTH_RADIUS)
    lon = lon0 + np.rad2deg(xy[..., 0] / (EARTH_RADIUS * np.cos(np.deg2rad(lat0))))
    return np.stack([lat, lon], axis=-1)


def classify(tags: dict[str, str]) -> str | None:
    """Scenery class of an OSM element, or None to skip it."""
    if tags.get("building") == "grandstand" or tags.get("leisure") == "stadium":
        return "grandstand"
    if "building" in tags:
        return "building"
    hw = tags.get("highway")
    if hw == "raceway":
        return "raceway"
    if hw in {"motorway", "trunk", "primary", "motorway_link", "trunk_link"}:
        return "major_road"
    if hw in {"secondary", "tertiary", "unclassified", "residential", "primary_link"}:
        return "road"
    if hw in {"service", "living_street", "track"}:
        return "minor_road"
    if hw in {"footway", "path", "cycleway", "pedestrian", "bridleway", "steps"}:
        return "path"
    if tags.get("waterway") in {"river", "canal", "stream"}:
        return "waterway"
    if tags.get("railway") == "rail":
        return "railway"
    natural, landuse, leisure = tags.get("natural"), tags.get("landuse"), tags.get("leisure")
    if natural == "water" or "water" in tags or landuse in {"reservoir", "basin"}:
        return "water"
    if natural == "wood" or landuse == "forest":
        return "forest"
    if natural in {"scrub", "heath"}:
        return "scrub"
    if natural in {"sand", "beach", "bare_rock"} or landuse == "quarry":
        return "sand"
    if tags.get("amenity") == "parking":
        return "parking"
    if natural in {"grassland", "wetland"} or landuse in {
        "grass",
        "meadow",
        "recreation_ground",
        "village_green",
        "cemetery",
    }:
        return "grass"
    if leisure in {"park", "garden", "golf_course", "pitch", "track"}:
        return "grass"
    if landuse in {"farmland", "orchard", "vineyard", "allotments", "farmyard"}:
        return "farmland"
    if landuse == "residential":
        return "residential"
    if landuse in {"industrial", "commercial", "retail", "railway", "construction"}:
        return "industrial"
    return None


def stitch_rings(ways: Iterable[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """Join open way segments that share endpoints into closed rings (multipolygon members)."""
    pending = [list(w) for w in ways if len(w) >= 2]
    rings: list[list[tuple[float, float]]] = []
    while pending:
        ring = pending.pop()
        while ring[0] != ring[-1]:
            for i, w in enumerate(pending):
                if w[0] == ring[-1]:
                    ring += w[1:]
                elif w[-1] == ring[-1]:
                    ring += w[-2::-1]
                elif w[-1] == ring[0]:
                    ring = w[:-1] + ring
                elif w[0] == ring[0]:
                    ring = w[:0:-1] + ring
                else:
                    continue
                pending.pop(i)
                break
            else:
                break  # cannot close: keep what we have
        if len(ring) >= 4:
            rings.append(ring)
    return rings


@dataclass(frozen=True)
class RigidFit:
    """Maps track coordinates p to local OSM metres: q = R @ diag(1, mirror) @ p + t."""

    rotation: F64  # (2, 2)
    translation: F64  # (2,)
    mirror: int  # 1 or -1
    residual: float  # mean distance of centerline points to the nearest raceway point, m

    def to_osm(self, p: F64) -> F64:
        return np.asarray((p * [1, self.mirror]) @ self.rotation.T + self.translation)

    def to_track(self, q: F64) -> F64:
        return np.asarray(((q - self.translation) @ self.rotation) * [1, self.mirror])


def _kabsch(src: F64, dst: F64) -> tuple[F64, F64]:
    cs, cd = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    r = (u @ vt).T
    if np.linalg.det(r) < 0:  # keep a proper rotation; mirroring is handled separately
        vt[-1] *= -1
        r = (u @ vt).T
    return r, cd - r @ cs


def _icp(src: F64, tree: cKDTree, r: F64, t: F64, iters: int) -> tuple[F64, F64, float]:
    for _ in range(iters):
        moved = src @ r.T + t
        dist, nn = tree.query(moved)
        dist = np.asarray(dist)
        keep = dist <= np.quantile(dist, 0.8)
        r, t = _kabsch(src[keep], tree.data[np.asarray(nn)[keep]])
    dist, _ = tree.query(src @ r.T + t)
    return r, t, float(np.mean(dist))


def fit_rigid(centerline: F64, raceway: F64, rot_step_deg: float = 5.0) -> RigidFit:
    """Fit the track centerline (N, 2) onto dense raceway points (M, 2) in local metres.

    Global search over rotation, mirror and two start translations (raceway centroid and
    the densest raceway point), coarse ICP for each, then a long ICP on the best few.
    """
    tree = cKDTree(raceway)
    src0 = centerline - centerline.mean(0)
    starts = [raceway.mean(0)]
    probes = raceway[:: max(1, len(raceway) // 400)]
    counts = np.asarray(tree.query_ball_point(probes, 300.0, return_length=True))
    starts.append(probes[int(np.argmax(counts))])
    trials = []
    for mirror in (1, -1):
        src = src0 * [1, mirror]
        for deg in np.arange(0.0, 360.0, rot_step_deg):
            a = np.deg2rad(deg)
            r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            for c in starts:
                r1, t1, err = _icp(src, tree, r, c, iters=8)
                trials.append((err, mirror, r1, t1))
    trials.sort(key=lambda x: x[0])
    best: RigidFit | None = None
    for _, mirror, r, t in trials[:6]:
        src = src0 * [1, mirror]
        r2, t2, err = _icp(src, tree, r, t, iters=60)
        if best is None or err < best.residual:
            # undo the centring of the source: q = R (p - mean) + t
            best = RigidFit(r2, t2 - r2 @ (centerline.mean(0) * [1, mirror]), mirror, err)
    assert best is not None
    return best


def densify(lines: Iterable[F64], step: float = 2.0) -> F64:
    """Points every ``step`` metres along polylines (each (K, 2))."""
    out = []
    for pts in lines:
        for a, b in itertools.pairwise(pts):
            n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
            out.append(a + (b - a) * np.arange(n)[:, None] / n)
    return np.concatenate(out) if out else np.zeros((0, 2))


def build_scenery(
    elements: list[dict[str, Any]], fit: RigidFit, lat0: float, lon0: float, bounds: F64
) -> dict[str, Any]:
    """Classify elements and convert them to rounded track-frame coordinates.

    bounds: [xmin, ymin, xmax, ymax] in the track frame; elements entirely outside are dropped.
    Polygons are lists of rings (first outer, then holes) as flat [x0, y0, x1, y1, ...].
    """

    def convert(geom: list[dict[str, float]]) -> F64:
        ll = np.array([[g["lat"], g["lon"]] for g in geom])
        return fit.to_track(to_local(ll[:, 0], ll[:, 1], lat0, lon0))

    def inside(pts: F64) -> bool:
        lo, hi = pts.min(0), pts.max(0)
        return bool(
            hi[0] >= bounds[0] and lo[0] <= bounds[2] and hi[1] >= bounds[1] and lo[1] <= bounds[3]
        )

    def flat(pts: F64) -> list[float]:
        return [float(v) for v in np.round(pts, 1).ravel()]

    polygons: dict[str, list[list[list[float]]]] = {c: [] for c in POLYGON_CLASSES}
    lines: dict[str, list[list[float]]] = {c: [] for c in LINE_CLASSES}
    for el in elements:
        cls = classify(el.get("tags", {}))
        if cls is None:
            continue
        if el["type"] == "way" and "geometry" in el:
            pts = convert(el["geometry"])
            if len(pts) < 2 or not inside(pts):
                continue
            closed = el["geometry"][0] == el["geometry"][-1] and len(pts) >= 4
            if cls in polygons and closed:
                polygons[cls].append([flat(pts)])
            elif cls in lines:
                lines[cls].append(flat(pts))
        elif el["type"] == "relation" and cls in polygons:
            rings: dict[str, list[list[tuple[float, float]]]] = {"outer": [], "inner": []}
            for role in rings:
                members = [
                    [(g["lat"], g["lon"]) for g in m["geometry"]]
                    for m in el.get("members", [])
                    if m.get("role") == role and m.get("geometry")
                ]
                rings[role] = stitch_rings(members)
            if not rings["outer"]:
                continue
            converted = [
                convert([{"lat": a, "lon": b} for a, b in ring])
                for ring in rings["outer"] + rings["inner"]
            ]
            if any(inside(r) for r in converted):
                polygons[cls].append([flat(r) for r in converted])
    return {"polygons": polygons, "lines": lines}
