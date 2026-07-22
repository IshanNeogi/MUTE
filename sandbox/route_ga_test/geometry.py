"""
Local-tangent-plane projection and arc-length helpers for the route GA sandbox.

Mirrors the lat/lon <-> local XY (meters) convention v1's OMPLPathState uses
(a transverse-mercator plane centered on a reference point), but keeps units
in meters instead of km since nothing here needs to match v1's exact scale.
"""
from __future__ import annotations

import numpy as np
from pyproj import Geod, Proj

GEODESIC = Geod(ellps="WGS84")


def project_geom_to_xy(geom, projector: "LocalProjector"):
    """Reproject a shapely geometry from lon/lat degrees into the projector's
    local XY (meters) plane. shapely's coordinate order for geographic data
    is (lon, lat), which matches LocalProjector.proj's own (lon, lat) input
    order, so the raw pyproj callable can be used directly as the transform."""
    from shapely.ops import transform
    return transform(projector.proj, geom)


class LocalProjector:
    """lat/lon <-> local XY (meters) around a fixed reference point."""

    def __init__(self, ref_lat: float, ref_lon: float):
        self.ref_lat = ref_lat
        self.ref_lon = ref_lon
        self.proj = Proj(
            f"+proj=tmerc +lat_0={ref_lat} +lon_0={ref_lon} +k=1 +x_0=0 +y_0=0 +datum=WGS84"
        )

    def to_xy(self, lat, lon):
        x, y = self.proj(lon, lat)
        return np.asarray(x), np.asarray(y)

    def to_latlon(self, x, y):
        lon, lat = self.proj(x, y, inverse=True)
        return np.asarray(lat), np.asarray(lon)


def downsample_indices(n_rows: int, n_target: int) -> list:
    """Evenly-spaced row indices spanning the full route, always keeping the
    first and last row. Same logic as v2's path_planning/speed_optimization."""
    if n_target <= 1 or n_rows <= n_target:
        return list(range(n_rows))
    step = (n_rows - 1) / (n_target - 1)
    return sorted({round(i * step) for i in range(n_target)})


def cumulative_arc_length_m(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Cumulative geodesic distance (meters) along a lat/lon polyline, arr[0] == 0."""
    dist = np.zeros(len(lats))
    if len(lats) > 1:
        _, _, seg = GEODESIC.inv(lons[:-1], lats[:-1], lons[1:], lats[1:])
        dist[1:] = np.cumsum(seg)
    return dist


class BaselineCurve:
    """
    Arc-length parameterized baseline route: s in [0, 1] maps to a position
    and tangent/normal direction in local XY. Using arc length (not row index
    or waypoint index) means slow/stationary stretches in the source CSV
    (duplicate consecutive positions) don't distort the parameterization —
    they just collapse to a single s value instead of eating several indices.
    """

    def __init__(self, lats: np.ndarray, lons: np.ndarray, projector: LocalProjector):
        self.projector = projector
        self.lats = lats
        self.lons = lons
        self.x, self.y = projector.to_xy(lats, lons)
        arc_m = cumulative_arc_length_m(lats, lons)
        self.total_length_m = arc_m[-1]
        self.s = arc_m / self.total_length_m if self.total_length_m > 0 else np.linspace(0, 1, len(lats))

    def xy_at_s(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
        x = np.interp(s, self.s, self.x)
        y = np.interp(s, self.s, self.y)
        return x, y

    def tangent_at_s(self, s: np.ndarray, ds: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
        """Unit tangent (tx, ty) at arc-length fraction(s) s, via central difference."""
        s = np.asarray(s, dtype=float)
        s0 = np.clip(s - ds, 0.0, 1.0)
        s1 = np.clip(s + ds, 0.0, 1.0)
        x0, y0 = self.xy_at_s(s0)
        x1, y1 = self.xy_at_s(s1)
        dx, dy = x1 - x0, y1 - y0
        mag = np.hypot(dx, dy)
        mag = np.where(mag == 0, 1.0, mag)
        return dx / mag, dy / mag

    def normal_at_s(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unit left-hand normal (rotate tangent +90 deg)."""
        tx, ty = self.tangent_at_s(s)
        return -ty, tx

    def arrival_time_min(self, s: np.ndarray, speed_mps: float) -> np.ndarray:
        """Nominal arrival time (minutes) at arc-length fraction s, assuming
        constant nominal speed along the (unperturbed) baseline distance."""
        return (np.asarray(s, dtype=float) * self.total_length_m) / max(speed_mps, 1e-3) / 60.0
