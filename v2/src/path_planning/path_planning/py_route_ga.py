"""
Lateral-offset route optimization: arc-length parameterization of the
baseline route, corridor half-width scanning against the shipping lane, and
the pymoo GA problem itself. Ported from sandbox/route_ga_test (geometry.py +
corridor.py + route_problem.py), validated there before being brought in
here — see that sandbox for the design history (why control points are
decoupled from published waypoint count, why lane adherence is a soft
penalty rather than a hard constraint, why the objective is a sequential
soft-maximin across mammals rather than a plain mean/sum/max).

The one behavioural difference from the sandbox: route.num_control_points
defaults to the same value as route.num_waypoints in voyage_config.yaml, so
by default every published waypoint *is* its own control point (no
decoupling) — a smaller num_control_points can still be set to fall back to
the decoupled-search behaviour validated in the sandbox.
"""
from __future__ import annotations

import numpy as np
import shapely
from pymoo.core.problem import Problem
from pyproj import Geod, Proj
from scipy.interpolate import CubicSpline
from shapely.geometry import Point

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
    first and last row. Same logic as NavigateSystem._downsample_indices."""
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
    and tangent/normal direction in local XY. Built from a finer resampling
    of the baseline CSV than the published waypoint count, purely so
    xy_at_s/normal_at_s interpolate smoothly between waypoints instead of
    linearly connecting only num_waypoints points (see load_baseline_curve).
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


def load_baseline_curve(csv_path: str, n_curve_points: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Re-read the baseline CSV at a finer resolution than route.num_waypoints
    purely for BaselineCurve's arc-length parameterization — independent of
    NavigateSystem's own num_waypoints_target downsample. Returns
    (lats, lons, speeds_kn) at n_curve_points (or fewer if the source has
    fewer rows).
    """
    raw = np.loadtxt(csv_path, delimiter=",")
    idx = downsample_indices(len(raw), n_curve_points)
    rows = raw[idx]
    return rows[:, 3], rows[:, 2], rows[:, 1]


def local_halfwidths_m(anchor_xy, normal_xy, lane_union, max_search_m=3000.0, step_m=20.0):
    """
    Scan outward from `anchor_xy` along +/- `normal_xy` in local XY (meters),
    returning (limit_neg, limit_pos): the furthest distance in each direction
    that stays inside `lane_union`. If the anchor itself isn't inside the
    lane (shouldn't happen for points taken from the real baseline route),
    returns (0.0, 0.0) as a conservative fallback.
    """
    ax, ay = anchor_xy
    nx, ny = normal_xy
    if not lane_union.covers(Point(ax, ay)):
        return 0.0, 0.0

    steps = np.arange(step_m, max_search_m + step_m, step_m)

    limit_pos = 0.0
    for d in steps:
        if lane_union.covers(Point(ax + nx * d, ay + ny * d)):
            limit_pos = d
        else:
            break

    limit_neg = 0.0
    for d in steps:
        if lane_union.covers(Point(ax - nx * d, ay - ny * d)):
            limit_neg = d
        else:
            break

    return limit_neg, limit_pos


class RouteOffsetProblem(Problem):
    """
    See sandbox/route_ga_test/route_problem.py's module docstring for the
    full design rationale. Objective: sequential soft-maximin across
    mammals — every mammal_switch_interval generations (managed by the
    caller, not this class) the objective refocuses on whichever mammal has
    the worst best-ever-found transmission loss (active_mammal_idx), while
    every other mammal gets a soft hinge penalty if it would regress below
    its own running best-ever (mammal_running_best). Lane adherence is a
    soft per-meter penalty, not a hard pymoo constraint (a hard constraint
    that the baseline route itself can't satisfy — real shipping-lane data
    has gaps — made pymoo's feasibility-first ranking dominate the whole
    search instead of the actual noise objective; validated in the sandbox).
    """

    def __init__(
        self,
        baseline: BaselineCurve,
        projector: LocalProjector,
        control_s_free: np.ndarray,
        halfwidths_neg: np.ndarray,
        halfwidths_pos: np.ndarray,
        output_s: np.ndarray,
        nominal_speed_mps: float,
        mammal_paths: list[tuple[np.ndarray, np.ndarray]],
        tl_model,
        lane_union,
        offset_margin: float = 0.85,
        lane_penalty_weight: float = 0.02,
        mammal_regression_penalty_weight: float = 0.1,
    ):
        self.baseline = baseline
        self.projector = projector
        self.control_s_full = np.concatenate([[0.0], control_s_free, [1.0]])
        self.output_s = output_s
        self.nominal_speed_mps = nominal_speed_mps
        self.mammal_paths = mammal_paths
        self.tl_model = tl_model
        self.lane_union = lane_union
        self.lane_penalty_weight = lane_penalty_weight
        self.mammal_regression_penalty_weight = mammal_regression_penalty_weight

        xl = -halfwidths_neg * offset_margin
        xu = halfwidths_pos * offset_margin
        super().__init__(n_var=len(control_s_free), n_obj=1, n_constr=0, xl=xl, xu=xu)

        self.out_x, self.out_y = baseline.xy_at_s(output_s)
        self.out_nx, self.out_ny = baseline.normal_at_s(output_s)
        arrival_min = baseline.arrival_time_min(output_s, nominal_speed_mps)
        self.mammal_lat_at_wp = []
        self.mammal_lon_at_wp = []
        for lats, lons in mammal_paths:
            minutes = np.arange(len(lats))
            self.mammal_lat_at_wp.append(np.interp(arrival_min, minutes, lats))
            self.mammal_lon_at_wp.append(np.interp(arrival_min, minutes, lons))

        n_mammals = len(mammal_paths)
        self.active_mammal_idx = 0
        self.mammal_running_best = np.full(n_mammals, -np.inf)

    def _decode_batch(self, X: np.ndarray):
        n_pop = X.shape[0]
        offsets_full = np.zeros((len(self.control_s_full), n_pop))
        offsets_full[1:-1, :] = X.T
        spline = CubicSpline(self.control_s_full, offsets_full, axis=0)
        offset_out = spline(self.output_s)

        x = self.out_x[:, np.newaxis] + offset_out * self.out_nx[:, np.newaxis]
        y = self.out_y[:, np.newaxis] + offset_out * self.out_ny[:, np.newaxis]
        lat, lon = self.projector.to_latlon(x, y)
        return lat, lon, x, y

    def decode(self, offsets_free: np.ndarray):
        lat, lon, x, y = self._decode_batch(offsets_free[np.newaxis, :])
        return lat[:, 0], lon[:, 0], x[:, 0], y[:, 0]

    def _tl_per_mammal_per_waypoint(self, X: np.ndarray):
        n_pop, n_wp = X.shape[0], len(self.output_s)
        lat, lon, x, y = self._decode_batch(X)

        n_mammals = len(self.mammal_lat_at_wp)
        tl = np.empty((n_wp, n_pop, n_mammals))
        for j, (m_lat_wp, m_lon_wp) in enumerate(zip(self.mammal_lat_at_wp, self.mammal_lon_at_wp)):
            m_lat_b = np.broadcast_to(m_lat_wp[:, np.newaxis], (n_wp, n_pop))
            m_lon_b = np.broadcast_to(m_lon_wp[:, np.newaxis], (n_wp, n_pop))
            model_input = np.column_stack([lat.ravel(), lon.ravel(),
                                            m_lat_b.ravel(), m_lon_b.ravel()])
            out = self.tl_model(model_input)
            tl[:, :, j] = out.reshape(n_wp, n_pop, -1).mean(axis=2)
        return tl, x, y

    def evaluate_components(self, X: np.ndarray):
        tl, x, y = self._tl_per_mammal_per_waypoint(X)
        mammal_tl = tl.min(axis=0)

        points = shapely.points(x.T.ravel(), y.T.ravel())
        dist = shapely.distance(self.lane_union, points).reshape(X.shape[0], len(self.output_s))
        violation_m = dist.max(axis=1)

        return mammal_tl, violation_m

    def total_cost(self, mammal_tl: np.ndarray, violation_m: np.ndarray, active_idx: int | None = None):
        if active_idx is None:
            active_idx = self.active_mammal_idx
        n_pop, n_mammals = mammal_tl.shape
        active_cost = -mammal_tl[:, active_idx]

        regression_per_mammal = np.zeros((n_pop, n_mammals))
        for j in range(n_mammals):
            if j == active_idx:
                continue
            shortfall = np.clip(self.mammal_running_best[j] - mammal_tl[:, j], 0, None)
            regression_per_mammal[:, j] = self.mammal_regression_penalty_weight * shortfall

        total = active_cost + self.lane_penalty_weight * violation_m + regression_per_mammal.sum(axis=1)
        return total, regression_per_mammal

    def _evaluate(self, X, out, *args, **kwargs):
        mammal_tl, violation_m = self.evaluate_components(X)
        self.mammal_running_best = np.maximum(self.mammal_running_best, mammal_tl.max(axis=0))
        total, _ = self.total_cost(mammal_tl, violation_m)
        out["F"] = total.reshape(-1, 1)
