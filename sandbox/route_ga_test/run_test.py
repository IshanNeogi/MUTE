"""
Isolated GA route-optimization test, fully outside the v1/v2 ROS pipelines.

Reads the real baseline case (simulator/baselinePath.csv), generates real
mammal paths via v2's actual sighting-driven pipeline (mammalMotion/
generate_mammal_state.py: Layer 1 O-U cloud simulation + Layer 2
most-probable-path projection, from sighting.yaml in this directory), and
runs a small pymoo GA that searches a handful of lateral-offset control
points along the route (spline-interpolated and resampled to a fixed number
of output waypoints).

The GA objective is a sequential soft-maximin across mammals: every
--mammal-switch-interval generations it refocuses on whichever mammal has the
worst best-ever-found transmission loss, while every other mammal gets a soft
penalty if it would regress below its own best-ever value. See
route_problem.py's module docstring for why (plain mean/sum dilutes a single
mammal's local improvement, plain max stalls the GA, and a hard per-mammal
floor reintroduces the same feasibility-desert failure the lane constraint
hit).

Nothing here touches v1/v2 source or ROS — run directly with:
    python3 sandbox/route_ga_test/run_test.py
Outputs two PNGs to sandbox/route_ga_test/output/.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize

from adaptive_operators import AdaptiveCrossover, AdaptiveMutation
from corridor import load_shiplane_union, local_halfwidths_m
from geometry import BaselineCurve, GEODESIC, LocalProjector, downsample_indices, project_geom_to_xy
from mammal_csv_paths import generate_mammal_csv_paths, load_generated_mammals, sample_csv_path
from mammal_motion import load_shoreline_polygons
from route_problem import RouteOffsetProblem

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
MAMMAL_PATHS_DIR = Path(__file__).resolve().parent / "mammal_paths"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-csv", default=str(REPO_ROOT / "simulator" / "baselinePath.csv"))
    p.add_argument("--sighting-yaml", default=str(Path(__file__).resolve().parent / "sighting.yaml"),
                    help="sighting config used to generate real Layer 1 + Layer 2 mammal paths "
                         "(local copy of config/sighting.yaml)")
    p.add_argument("--sighting-time-hours", type=float, default=2.0,
                    help="hours-ago used for every sighting's Layer 1 march — overrides each "
                         "sighting's real elapsed time from its fixed sighted_at timestamp, "
                         "which would otherwise keep growing every day this is run")
    p.add_argument("--sighting-n", type=int, default=1000,
                    help="number of O-U trajectories simulated per sighting (Layer 1 + Layer 2)")
    p.add_argument("--mammal-paths-dir", default=str(MAMMAL_PATHS_DIR),
                    help="where generated layer2_path_<i>.csv + mammals_config.yaml are written")
    p.add_argument("--n-control", type=int, default=8, help="total control points, incl. fixed endpoints")
    p.add_argument("--n-waypoints", type=int, default=30, help="published output waypoint count")
    p.add_argument("--pop-size", type=int, default=24)
    p.add_argument("--n-gen", type=int, default=60)
    p.add_argument("--bbox-buffer-deg", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tl-model", choices=["light", "full"], default="light",
                    help="light = model_single_freq (~180MB, fast — default); "
                         "full = the 29-band + PCA model path_planning uses "
                         "in production (~1.3GB, much slower to load/query)")
    p.add_argument("--lane-penalty-weight", type=float, default=0.02,
                    help="cost added per meter a waypoint sits outside the shipping "
                         "lane, folded into the objective (soft constraint — see "
                         "route_problem.py docstring for why it isn't a hard one)")
    p.add_argument("--mammal-switch-interval", type=int, default=10,
                    help="generations between re-picking which mammal the GA is "
                         "actively optimizing for (the one with the worst "
                         "best-ever-found TL)")
    p.add_argument("--mammal-regression-penalty", type=float, default=0.1,
                    help="cost per unit a non-active mammal's TL dips below its own "
                         "best-ever-found value (soft floor — doesn't have to be "
                         "harsh, just enough to discourage backsliding)")
    p.add_argument("--early-stop-window", type=int, default=5,
                    help="number of consecutive mammal-switch-interval cycles' "
                         "best-total-fitness values to compare for early stopping")
    p.add_argument("--early-stop-tol", type=float, default=0.01,
                    help="max spread (max-min) allowed across the early-stop window "
                         "before the run is considered converged and stopped early")
    p.add_argument("--early-stop-min-gen", type=int, default=50,
                    help="earliest generation at which early stopping can trigger")
    return p.parse_args()


def load_baseline(csv_path: str, n_target: int):
    raw = np.loadtxt(csv_path, delimiter=",")
    idx = downsample_indices(len(raw), n_target)
    rows = raw[idx]
    speeds_kn = rows[:, 1]
    lons = rows[:, 2]
    lats = rows[:, 3]
    return lats, lons, speeds_kn


def main():
    args = parse_args()
    np.random.seed(args.seed)
    OUTPUT_DIR.mkdir(exist_ok=True)

    # --- Baseline route ---------------------------------------------------
    lats, lons, speeds_kn = load_baseline(args.baseline_csv, n_target=200)
    nominal_speed_mps = max(speeds_kn.mean() * 0.514444, 0.001)
    print(f"Baseline: {len(lats)} points, nominal speed {nominal_speed_mps:.2f} m/s "
          f"({speeds_kn.mean():.1f} kn)")

    projector = LocalProjector(ref_lat=lats[0], ref_lon=lons[0])
    baseline = BaselineCurve(lats, lons, projector)
    print(f"Baseline length: {baseline.total_length_m / 1852.0:.1f} NM")

    bb_min_lat = min(lats[0], lats[-1]) - args.bbox_buffer_deg
    bb_max_lat = max(lats[0], lats[-1]) + args.bbox_buffer_deg
    bb_min_lon = min(lons[0], lons[-1]) - args.bbox_buffer_deg
    bb_max_lon = max(lons[0], lons[-1]) + args.bbox_buffer_deg

    # --- Shipping lane + shoreline ------------------------------------------
    lane_union = load_shiplane_union(bb_min_lat, bb_max_lat, bb_min_lon, bb_max_lon)
    shoreline_polygons = load_shoreline_polygons(bb_min_lat, bb_max_lat, bb_min_lon, bb_max_lon)

    # --- Mammals: real sighting-driven Layer 1 + Layer 2 paths -------------
    # v2's mammal node supports 'linear' (simple geodesic stepping) and
    # 'csv' (position interpolated from a pre-generated path) motion modes.
    # This sandbox used to replicate only 'linear' — but 'csv', generated
    # from real sighting reports via mammalMotion's Layer 1/2 pipeline, is
    # the realistic model production is actually built around. Run that
    # same generator here instead of re-deriving a simplified motion model.
    nominal_time_min = int(np.ceil(baseline.total_length_m / nominal_speed_mps / 60.0))
    mammals_config_path = generate_mammal_csv_paths(
        sighting_yaml=Path(args.sighting_yaml), output_dir=Path(args.mammal_paths_dir),
        time_hours=args.sighting_time_hours, n_steps=nominal_time_min + 10,
        n_samples=args.sighting_n,
    )
    generated = load_generated_mammals(mammals_config_path)
    mammals = [state for state, _ in generated]
    mammal_names = [m.name for m in mammals]
    print(f"Generated {len(mammals)} mammal path(s) from {args.sighting_yaml}")

    mammal_paths = []
    for m, csv_path in generated:
        path_lats, path_lons = sample_csv_path(csv_path, nominal_time_min)
        mammal_paths.append((path_lats, path_lons))
        print(f"  {m.name}: start=({m.lat:.4f},{m.lon:.4f}) -> "
              f"end=({path_lats[-1]:.4f},{path_lons[-1]:.4f})  [{csv_path.name}]")

    # Lane polygons are in raw lon/lat degrees; every geometric check below
    # (corridor scanning, in-lane constraint) works in local XY meters, so
    # project the lane union once, up front, rather than per-check.
    lane_union_xy = project_geom_to_xy(lane_union, projector)

    # --- Control points + per-point corridor half-widths --------------------
    control_s_full = np.linspace(0.0, 1.0, args.n_control)
    control_s_free = control_s_full[1:-1]

    hw_neg, hw_pos = [], []
    for s in control_s_free:
        anchor = baseline.xy_at_s(np.array([s]))
        anchor = (anchor[0][0], anchor[1][0])
        normal = baseline.normal_at_s(np.array([s]))
        normal = (normal[0][0], normal[1][0])
        neg, pos = local_halfwidths_m(anchor, normal, lane_union_xy)
        hw_neg.append(neg)
        hw_pos.append(pos)
    hw_neg, hw_pos = np.array(hw_neg), np.array(hw_pos)
    print("Control point corridor half-widths (m):")
    for s, n, p_ in zip(control_s_free, hw_neg, hw_pos):
        print(f"  s={s:.2f}: [-{n:.0f}, +{p_:.0f}]")

    # --- TL model ------------------------------------------------------------
    # "light" (model_single_freq, ~180MB) is what speed_optimization uses and is
    # fast enough to query every GA generation. "full" is path_planning's 29-band
    # + PCA model (~1.3GB) — much slower to load and to query per candidate.
    sys.path.insert(0, str(REPO_ROOT / "v2" / "src" / "noise_propagation_model"))
    rbf_dir = REPO_ROOT / "v2" / "src" / "noise_propagation_model" / "noise_propagation_model" / "models" / "RBF"
    if args.tl_model == "light":
        from noise_propagation_model.models.RBF.utils2 import RBFInterpolatorCustom
        tl_model = RBFInterpolatorCustom.import_model(str(rbf_dir / "model_single_freq"))
    else:
        from noise_propagation_model.models.RBF.utils_rbf import RBFInterpolatorCustom
        tl_model = RBFInterpolatorCustom.import_model(str(rbf_dir / "model"))

    # --- GA problem ------------------------------------------------------------
    output_s = np.linspace(0.0, 1.0, args.n_waypoints)
    problem = RouteOffsetProblem(
        baseline=baseline, projector=projector,
        control_s_free=control_s_free, halfwidths_neg=hw_neg, halfwidths_pos=hw_pos,
        output_s=output_s, nominal_speed_mps=nominal_speed_mps,
        mammal_paths=mammal_paths, tl_model=tl_model, lane_union=lane_union_xy,
        lane_penalty_weight=args.lane_penalty_weight,
        mammal_regression_penalty_weight=args.mammal_regression_penalty,
    )

    zero_row = np.zeros((1, len(control_s_free)))
    base_mammal_tl, base_violation = problem.evaluate_components(zero_row)
    base_mammal_tl = base_mammal_tl[0]
    # Start focused on whichever mammal the baseline route already treats worst.
    problem.active_mammal_idx = int(np.argmin(base_mammal_tl))

    base_noise, _ = problem.noise_and_violation(zero_row)
    print(f"\nBaseline (zero-offset): mean_noise_cost={base_noise[0]:.4f}  "
          f"lane_violation={base_violation[0]:.1f} m")
    for name, tl in zip(mammal_names, base_mammal_tl):
        print(f"  {name}: worst-case TL={tl:.2f}")
    print(f"  -> initial focus: {mammal_names[problem.active_mammal_idx]}")

    pop_size = args.pop_size
    jitter = np.random.uniform(-0.3, 0.3, size=(pop_size - 1, len(control_s_free)))
    jitter = jitter * np.minimum(hw_neg, hw_pos)[np.newaxis, :]
    sampling = np.vstack([zero_row, np.clip(jitter, problem.xl, problem.xu)])

    # Plain pymoo defaults (SBX crossover, PM mutation with prob~1/n_var, no
    # annealing) let the population collapse to near-zero diversity within
    # ~100 generations once search dimensionality went from 6 to 22 free
    # control points. v1/v2's speed_optimization pymoo GA hit the same
    # failure mode and fixed it with an annealed mutation/crossover
    # schedule — same rates reused here (see adaptive_operators.py).
    algorithm = GA(
        pop_size=pop_size, eliminate_duplicates=True, sampling=sampling,
        mutation=AdaptiveMutation(initial_rate=0.3, final_rate=0.01, n_gen=args.n_gen),
        crossover=AdaptiveCrossover(initial_rate=0.95, final_rate=0.7, n_gen=args.n_gen),
    )

    history_gen = []
    history_active = []
    history_mammal_tl = []  # list of (n_mammals,) arrays, best individual per gen
    history_violation = []

    # Early stopping: at the end of every mammal-switch-interval cycle (the
    # same 10-gen cadence the focus-switch already uses), record the best
    # total fitness found this cycle. Once we have a full window of cycle-end
    # bests (and we're past early_stop_min_gen), stop as soon as that window
    # is nearly flat — further generations aren't buying anything.
    convergence_window = deque(maxlen=args.early_stop_window)

    # Per-population-member, per-generation diagnostic log. One row per
    # individual per generation (n_gen * pop_size rows) — every mammal's
    # worst-case TL, its regression penalty against its own running best,
    # lane violation, total fitness, and the raw control-point offsets, so
    # any future oddity in convergence (like the stale-F issue this fixes)
    # can be diagnosed from the log directly instead of re-running.
    log_path = OUTPUT_DIR / "population_log.csv"
    log_file = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    n_control_free = len(control_s_free)
    log_writer.writerow(
        ["gen", "individual", "active_mammal"]
        + [f"{n}_tl" for n in mammal_names]
        + [f"{n}_running_best" for n in mammal_names]
        + [f"{n}_regression_penalty" for n in mammal_names]
        + ["lane_violation_m", "total_F"]
        + [f"offset_{k}" for k in range(n_control_free)]
    )

    def callback(alg):
        X = alg.pop.get("X")
        mammal_tl, violation = problem.evaluate_components(X)

        # Fitness as it actually stood for this just-completed generation
        # (before any focus switch below) — this is what drove this
        # generation's survival selection, so it's what gets logged/printed.
        active = problem.active_mammal_idx
        total, regression_per_mammal = problem.total_cost(mammal_tl, violation, active_idx=active)
        best = int(np.argmin(total))

        history_gen.append(alg.n_gen)
        history_active.append(active)
        history_mammal_tl.append(mammal_tl[best].copy())
        history_violation.append(violation[best])

        if alg.n_gen % 10 == 0 or alg.n_gen == 1:
            mammal_str = "  ".join(f"{n}={t:.2f}" for n, t in zip(mammal_names, mammal_tl[best]))
            print(f"  gen {alg.n_gen:4d}  active={mammal_names[active]:>8s}  "
                  f"{mammal_str}  violation={violation[best]:.1f} m")

        running_best_snapshot = problem.mammal_running_best.copy()
        for i in range(X.shape[0]):
            log_writer.writerow(
                [alg.n_gen, i, mammal_names[active]]
                + [f"{mammal_tl[i, j]:.4f}" for j in range(len(mammal_names))]
                + [f"{running_best_snapshot[j]:.4f}" for j in range(len(mammal_names))]
                + [f"{regression_per_mammal[i, j]:.4f}" for j in range(len(mammal_names))]
                + [f"{violation[i]:.2f}", f"{total[i]:.4f}"]
                + [f"{X[i, k]:.2f}" for k in range(X.shape[1])]
            )

        # Re-focus on the current bottleneck mammal every switch interval,
        # using the running best-ever (not this generation's population), so
        # it reflects the true best achieved so far, not a transient dip.
        if alg.n_gen == 1 or alg.n_gen % args.mammal_switch_interval == 0:
            problem.active_mammal_idx = int(np.argmin(problem.mammal_running_best))

        # Early stopping: one entry per completed cycle, oldest dropped once
        # the window is full. Once we have a full window past the minimum
        # generation, a nearly-flat window means further generations aren't
        # buying anything.
        if alg.n_gen % args.mammal_switch_interval == 0:
            convergence_window.append(total[best])
            if (alg.n_gen >= args.early_stop_min_gen
                    and len(convergence_window) == convergence_window.maxlen):
                spread = max(convergence_window) - min(convergence_window)
                if spread < args.early_stop_tol:
                    print(f"  Early stop at gen {alg.n_gen}: best total fitness spread "
                          f"{spread:.5f} < {args.early_stop_tol} over last "
                          f"{convergence_window.maxlen} cycles")
                    alg.termination.force_termination = True

        # Refresh every surviving individual's cached F under whatever the
        # objective (active mammal / running-best thresholds) is heading
        # into the next generation. Without this, pymoo's survival step
        # would keep comparing some individuals' stale F (computed against
        # an earlier, looser regression threshold) directly against freshly
        # evaluated ones judged against the current, tighter threshold — see
        # RouteOffsetProblem.total_cost's docstring for why that's wrong.
        fresh_total, _ = problem.total_cost(mammal_tl, violation)
        alg.pop.set("F", fresh_total.reshape(-1, 1))

    res = minimize(problem, algorithm, termination=("n_gen", args.n_gen),
                    callback=callback, seed=args.seed, verbose=False)
    log_file.close()
    print(f"Wrote per-individual diagnostic log to {log_path} "
          f"({args.n_gen * pop_size} rows)")

    best_x = res.X
    best_mammal_tl, best_violation = problem.evaluate_components(best_x[np.newaxis, :])
    best_mammal_tl, best_violation = best_mammal_tl[0], best_violation[0]
    print(f"\nOptimized (lane_violation={best_violation:.1f} m):")
    for name, base_tl, opt_tl in zip(mammal_names, base_mammal_tl, best_mammal_tl):
        print(f"  {name}: {base_tl:.2f} -> {opt_tl:.2f}  (delta {opt_tl - base_tl:+.2f})")
    best_lat, best_lon, _, _ = problem.decode(best_x)

    # --- Plots -----------------------------------------------------------
    plot_route(lats, lons, best_lat, best_lon, lane_union, shoreline_polygons,
               mammals, mammal_paths, OUTPUT_DIR / "route_comparison.png")
    plot_convergence(history_gen, history_active, history_mammal_tl, history_violation,
                      mammal_names, base_mammal_tl, args.mammal_switch_interval,
                      OUTPUT_DIR / "convergence.png")
    print(f"\nSaved plots to {OUTPUT_DIR}")


def plot_route(base_lat, base_lon, opt_lat, opt_lon, lane_union, shoreline_polygons,
               mammals, mammal_paths, out_path):
    fig, ax = plt.subplots(figsize=(9, 9))

    geoms = lane_union.geoms if hasattr(lane_union, "geoms") else [lane_union]
    for geom in geoms:
        x, y = geom.exterior.xy
        ax.fill(x, y, color="#cfe8ff", alpha=0.5, zorder=0)
        ax.plot(x, y, color="#7fb3e8", linewidth=0.8, zorder=1)

    if shoreline_polygons is not None:
        shoreline_polygons.plot(ax=ax, color="#c9c9c9", edgecolor="#888888", zorder=1)

    ax.plot(base_lon, base_lat, "b--", linewidth=1.5, label="Baseline route", zorder=3)
    ax.plot(opt_lon, opt_lat, "r-", linewidth=2.0, label="GA-optimized route", zorder=4)

    for m, (plat, plon) in zip(mammals, mammal_paths):
        ax.scatter([m.lon], [m.lat], c="darkorange", edgecolors="black", s=60, zorder=5)
        ax.plot(plon, plat, "-", color="darkorange", linewidth=0.8, alpha=0.8, zorder=2)
        ax.annotate(m.name, (m.lon, m.lat), fontsize=8, xytext=(4, 4), textcoords="offset points")

    ax.scatter([base_lon[0]], [base_lat[0]], c="green", edgecolors="black", s=80,
               label="Start", zorder=6)
    ax.scatter([base_lon[-1]], [base_lat[-1]], c="purple", edgecolors="black", s=80,
               label="End", zorder=6)

    all_lon = np.concatenate([base_lon, opt_lon])
    all_lat = np.concatenate([base_lat, opt_lat])
    pad_lon = (all_lon.max() - all_lon.min()) * 0.15 + 0.02
    pad_lat = (all_lat.max() - all_lat.min()) * 0.15 + 0.02
    ax.set_xlim(all_lon.min() - pad_lon, all_lon.max() + pad_lon)
    ax.set_ylim(all_lat.min() - pad_lat, all_lat.max() + pad_lat)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Baseline vs. GA lateral-offset optimized route\n"
                  "(orange dotted = mammal path over the nominal transit)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_convergence(history_gen, history_active, history_mammal_tl, history_violation,
                      mammal_names, base_mammal_tl, switch_interval, out_path):
    mammal_tl_arr = np.array(history_mammal_tl)  # (n_gen, n_mammals)
    n_mammals = mammal_tl_arr.shape[1]
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_mammals, 3)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True)

    for j in range(n_mammals):
        ax1.plot(history_gen, mammal_tl_arr[:, j], marker=".", markersize=3,
                  color=colors[j], label=f"{mammal_names[j]} TL (best individual)")
        ax1.axhline(base_mammal_tl[j], color=colors[j], linestyle=":", linewidth=1, alpha=0.6)

    # Shade which mammal was "active" (the current optimization focus) in each block.
    switch_points = [g for g in history_gen if g == 1 or g % switch_interval == 0]
    for g in switch_points:
        ax1.axvline(g, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)

    ax1.set_ylabel("Transmission loss (higher = quieter)")
    ax1.set_title("Per-mammal TL — solid = best individual per generation, "
                  "dotted = baseline\n(vertical lines = mammal-focus switch points)")
    ax1.legend(fontsize=7, loc="best")

    ax2.plot(history_gen, history_violation, marker=".", markersize=3, color="tab:red")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Lane violation (m)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
