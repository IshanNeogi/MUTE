"""
pymoo GA problem: search a small number of lateral-offset control points
along the baseline route, spline-interpolate between them, and resample to a
fixed number of output waypoints — decoupling the GA's search dimensionality
from the published waypoint count. See geometry.BaselineCurve for the
arc-length parameterization this rests on.

Objective — sequential soft-maximin across mammals:
Instead of one blended scalar (mean TL across all mammals, which dilutes any
one mammal's local improvement across every other waypoint/mammal pair, or a
hard per-mammal floor, which reintroduces the same feasibility-desert failure
mode the lane constraint hit — see below), the objective focuses entirely on
whichever mammal is currently worst off, and re-targets periodically:

  - Every `mammal_switch_interval` generations (driven by the run_test.py
    callback, which has the authoritative generation count), the "active"
    mammal is re-picked as whichever mammal has the lowest running-best TL
    ever found — i.e. the real bottleneck, not just the worst individual in
    the current population.
  - The GA objective for that block of generations is -TL of the active
    mammal only (maximize its worst-case transmission loss).
  - Every other mammal gets a soft hinge penalty
    (mammal_regression_penalty_weight * max(0, running_best - current)) if a
    candidate would make it worse than its own best-ever-found value. This is
    a floor in spirit but not in mechanism: it costs a candidate something to
    regress a resolved mammal, but never makes it infeasible, so the
    population never collapses into an all-infeasible desert the way a hard
    per-mammal constraint would (this sandbox already hit that exact failure
    mode once, with the lane constraint — see the lane-penalty section below).

Each mammal's "TL" for this purpose is its worst (minimum) transmission loss
over the whole route — the peak noise moment for that mammal — not a mean
over waypoints, since a single bad closest-approach point is the physically
relevant quantity, not diluted by however many waypoints are irrelevant to it.

_evaluate is fully vectorized across the population: one CubicSpline built
over all candidates at once (shared control-point locations, per-candidate
offsets as columns), one TL-model call per mammal per generation (not per
candidate), and one vectorized shapely distance query for the lane penalty.

Lane adherence is a soft penalty added to the objective, not a hard pymoo
constraint. It started out as a hard constraint (n_constr=1), but real
shipping-lane shapefiles have gaps — one showed up right where this route
threads between islands — and a hard constraint that the *baseline* route
itself can't satisfy makes every candidate "infeasible," so pymoo's
feasibility-first ranking spends the whole GA run chasing that one unfixable
violation instead of the actual noise objective. A weighted penalty lets the
two costs trade off smoothly instead of one totally dominating the other.
"""
from __future__ import annotations

import numpy as np
import shapely
from pymoo.core.problem import Problem
from scipy.interpolate import CubicSpline

from geometry import BaselineCurve, LocalProjector


class RouteOffsetProblem(Problem):
    def __init__(
        self,
        baseline: BaselineCurve,
        projector: LocalProjector,
        control_s_free: np.ndarray,   # interior control-point arc-length fractions
        halfwidths_neg: np.ndarray,   # per free control point, from corridor.local_halfwidths_m
        halfwidths_pos: np.ndarray,
        output_s: np.ndarray,         # fixed arc-length fractions to resample at (published waypoints)
        nominal_speed_mps: float,
        mammal_paths: list[tuple[np.ndarray, np.ndarray]],  # per-mammal (lats, lons) stepped per-minute
        tl_model,
        lane_union,
        offset_margin: float = 0.85,  # safety shrink on the scanned corridor bounds
        lane_penalty_weight: float = 0.02,  # cost per meter of lane violation
        mammal_regression_penalty_weight: float = 0.1,  # cost per unit a locked mammal's TL dips below its best-ever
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

        # Precompute geometry that doesn't depend on the candidate: baseline
        # position/normal at every output waypoint, and mammal position at
        # each output waypoint's nominal arrival time.
        self.out_x, self.out_y = baseline.xy_at_s(output_s)
        self.out_nx, self.out_ny = baseline.normal_at_s(output_s)
        arrival_min = baseline.arrival_time_min(output_s, nominal_speed_mps)
        self.mammal_lat_at_wp = []  # one (n_waypoints,) array per mammal
        self.mammal_lon_at_wp = []
        for lats, lons in mammal_paths:
            minutes = np.arange(len(lats))
            self.mammal_lat_at_wp.append(np.interp(arrival_min, minutes, lats))
            self.mammal_lon_at_wp.append(np.interp(arrival_min, minutes, lons))

        # Sequential soft-maximin state. `active_mammal_idx` is read here but
        # owned/updated by run_test.py's callback, which has the authoritative
        # generation count; `mammal_running_best` is updated every _evaluate
        # call below (safe regardless of exact call cadence, since it's a
        # simple monotonic max).
        n_mammals = len(mammal_paths)
        self.active_mammal_idx = 0
        self.mammal_running_best = np.full(n_mammals, -np.inf)

    def _decode_batch(self, X: np.ndarray):
        """X: (n_pop, n_var) -> lat, lon, x, y each shaped (n_waypoints, n_pop).

        One CubicSpline call handles the whole population at once because
        every candidate shares the same control-point arc-length locations
        (control_s_full) — only the offset *values* differ, so they can ride
        along as extra columns (axis=0 -> spline is fit per-column).
        """
        n_pop = X.shape[0]
        offsets_full = np.zeros((len(self.control_s_full), n_pop))
        offsets_full[1:-1, :] = X.T
        spline = CubicSpline(self.control_s_full, offsets_full, axis=0)
        offset_out = spline(self.output_s)  # (n_waypoints, n_pop)

        x = self.out_x[:, np.newaxis] + offset_out * self.out_nx[:, np.newaxis]
        y = self.out_y[:, np.newaxis] + offset_out * self.out_ny[:, np.newaxis]
        lat, lon = self.projector.to_latlon(x, y)
        return lat, lon, x, y

    def decode(self, offsets_free: np.ndarray):
        """Single-candidate convenience wrapper around _decode_batch."""
        lat, lon, x, y = self._decode_batch(offsets_free[np.newaxis, :])
        return lat[:, 0], lon[:, 0], x[:, 0], y[:, 0]

    def _tl_per_mammal_per_waypoint(self, X: np.ndarray):
        """
        X: (n_pop, n_var) -> (tl, x, y).
        tl: (n_waypoints, n_pop, n_mammals) — TL to each mammal at each
        waypoint (mean over frequency components, if the model has more than
        one), for every candidate. One batched TL-model call per mammal
        (covers every candidate at once), not one call per candidate.
        """
        n_pop, n_wp = X.shape[0], len(self.output_s)
        lat, lon, x, y = self._decode_batch(X)

        n_mammals = len(self.mammal_lat_at_wp)
        tl = np.empty((n_wp, n_pop, n_mammals))
        for j, (m_lat_wp, m_lon_wp) in enumerate(zip(self.mammal_lat_at_wp, self.mammal_lon_at_wp)):
            m_lat_b = np.broadcast_to(m_lat_wp[:, np.newaxis], (n_wp, n_pop))
            m_lon_b = np.broadcast_to(m_lon_wp[:, np.newaxis], (n_wp, n_pop))
            model_input = np.column_stack([lat.ravel(), lon.ravel(),
                                            m_lat_b.ravel(), m_lon_b.ravel()])
            out = self.tl_model(model_input)  # (n_wp*n_pop, n_components)
            tl[:, :, j] = out.reshape(n_wp, n_pop, -1).mean(axis=2)
        return tl, x, y

    def evaluate_components(self, X: np.ndarray):
        """
        X: (n_pop, n_var) -> (mammal_tl, violation_m).
        mammal_tl: (n_pop, n_mammals) — each mammal's worst (minimum) TL over
        the whole route, i.e. its peak-noise moment; the physically relevant
        per-mammal quantity, not diluted by waypoints that mammal is nowhere
        near. violation_m: (n_pop,) — the single worst waypoint's distance
        outside the lane union for that candidate (0 if every waypoint is
        inside).
        """
        tl, x, y = self._tl_per_mammal_per_waypoint(X)
        mammal_tl = tl.min(axis=0)  # (n_pop, n_mammals)

        points = shapely.points(x.T.ravel(), y.T.ravel())
        dist = shapely.distance(self.lane_union, points).reshape(X.shape[0], len(self.output_s))
        violation_m = dist.max(axis=1)

        return mammal_tl, violation_m

    def noise_and_violation(self, X: np.ndarray):
        """
        Aggregate mean-TL view used only for baseline/summary reporting (not
        by _evaluate). X: (n_pop, n_var) -> (noise_cost, violation_m).
        """
        tl, x, y = self._tl_per_mammal_per_waypoint(X)
        noise_cost = -tl.mean(axis=(0, 2))

        points = shapely.points(x.T.ravel(), y.T.ravel())
        dist = shapely.distance(self.lane_union, points).reshape(X.shape[0], len(self.output_s))
        violation_m = dist.max(axis=1)

        return noise_cost, violation_m

    def total_cost(self, mammal_tl: np.ndarray, violation_m: np.ndarray, active_idx: int | None = None):
        """
        Combine per-mammal worst-case TL + lane violation into the scalar
        objective currently in effect: -TL of the active mammal, plus the
        lane penalty, plus a soft hinge penalty for every other mammal that
        would regress below its own running best-ever.

        Single source of truth for the fitness formula, shared by _evaluate
        and by run_test.py's callback, which also uses it to overwrite
        already-evaluated population members' cached F with a value
        consistent with the *current* active mammal / running best. That
        matters because pymoo's survival step (FitnessSurvival, called from
        GeneticAlgorithm._advance) compares cached F directly across
        generations without re-evaluating survivors — a correct assumption
        for a stationary objective, but ours isn't: mammal_running_best
        ratchets every generation, so an individual's F computed against an
        earlier, looser threshold would otherwise look artificially better
        than a freshly-evaluated one judged against the current, tighter
        threshold. Without the external refresh, elitism would keep stale
        individuals around for the wrong reason.

        Returns (total, regression_per_mammal): total shape (n_pop,),
        regression_per_mammal shape (n_pop, n_mammals) (zero column for the
        active mammal) so callers can log/report each mammal's penalty
        separately, not just the summed total.
        """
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

        # Monotonic running best-ever per mammal, regardless of which mammal
        # is currently "active" — so gains made while focusing on one mammal
        # are still banked as the regression floor for the others.
        self.mammal_running_best = np.maximum(self.mammal_running_best, mammal_tl.max(axis=0))

        total, _ = self.total_cost(mammal_tl, violation_m)
        out["F"] = total.reshape(-1, 1)
