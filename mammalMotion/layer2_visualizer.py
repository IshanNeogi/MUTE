#!/usr/bin/env python3
"""
Layer 2 forward projection for MUTE-DSS.

Reads layer2_input.yaml (produced by layer1_visualizer.py), runs N O-U
trajectories for a configurable window (default 15 min) from P_init, and outputs:
  - layer2_path.csv          : most probable path (minute-by-minute waypoints)
  - layer2_density.npz       : endpoint density grid for later visualisation
  - layer2_cloud_<ts>.png    : density colour field + most probable path line

Most probable path definition:
    At each time step, compute the centroid of all N trajectories.
    The path that minimises total squared distance from that running centroid
    is selected — the most central real O-U trajectory.

If layer2_input.yaml carries stale: true, the Watson prior peak is used as
P_init with zero initial velocity rather than refusing to run.

Usage:
    python layer2_visualizer.py
    python layer2_visualizer.py --time 30 --N 1000
    python layer2_visualizer.py --input layer2_input.yaml --time 15
    python layer2_visualizer.py --rebuild-mask
"""

import argparse
import csv
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from layer1_visualizer import (
    build_land_mask, on_land_vec, km_to_ll,
    draw_coastline, circular_blend,
    ALPHA, SIGMA,
    LAT_MIN, LAT_MAX, LON_MIN, LON_MAX,
)

HERE = Path(__file__).resolve().parent

DT_L2         = 1.0 / 60.0   # 1-minute timestep [hours]
N_STEPS_DEFAULT = 15          # default projection window [minutes]
STALENESS_THRESHOLD = 5.0

# Watson prior fallback — peak of species_0 KDE (watson_prior.py)
WATSON_PEAK_LAT =  48.500
WATSON_PEAK_LON = -123.153


# ─────────────────────────────────────────────────────────────────────
#  Simulation
# ─────────────────────────────────────────────────────────────────────
def simulate_paths(lat0, lon0, vx0, vy0, N, land_mask, rng, n_steps):
    """
    Run N O-U trajectories for n_steps minutes from (lat0, lon0).

    Uses the same Lin (2023) Euler-Maruyama update and §3.3 coastal
    avoidance as layer1_visualizer, with DT = 1 min.

    Returns
    -------
    paths : (N, n_steps+1, 2) float array  — axis 2 is (lat, lon) in degrees
    """
    phi = 1.0 - ALPHA * DT_L2
    eta = SIGMA * np.sqrt(DT_L2)

    x_km = np.zeros(N)
    y_km = np.zeros(N)
    vx   = np.full(N, vx0, dtype=float)
    vy   = np.full(N, vy0, dtype=float)

    if vx0 == 0.0 and vy0 == 0.0:
        vx = rng.standard_normal(N) * 0.1
        vy = rng.standard_normal(N) * 0.1

    theta_mem = np.arctan2(vy, vx)

    paths = np.zeros((N, n_steps + 1, 2))
    init_lat, init_lon = km_to_ll(x_km, y_km, lat0, lon0)
    paths[:, 0, 0] = init_lat
    paths[:, 0, 1] = init_lon

    for step in range(n_steps):
        # O-U velocity update (Lin 2023 Eq. 3.4)
        noise  = rng.standard_normal((N, 2)) * eta
        vx     = phi * vx + noise[:, 0]
        vy     = phi * vy + noise[:, 1]

        # Direction blending (Lin 2023 §3.2.4 Eq. 3.11 case 2)
        theta_ou  = np.arctan2(vy, vx)
        speed     = np.hypot(vx, vy)
        theta_new = circular_blend(theta_mem, theta_ou)
        vx        = speed * np.cos(theta_new)
        vy        = speed * np.sin(theta_new)
        theta_mem = theta_new

        new_x = x_km + vx * DT_L2
        new_y = y_km + vy * DT_L2

        # Coastal avoidance (Lin 2023 §3.3)
        if land_mask is not None:
            new_lat, new_lon = km_to_ll(new_x, new_y, lat0, lon0)
            blocked = on_land_vec(new_lat, new_lon, land_mask)
            for i in np.where(blocked)[0]:
                r = np.hypot(vx[i], vy[i]) * DT_L2
                if r < 1e-6:
                    continue
                cand_theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
                cx = x_km[i] + r * np.cos(cand_theta)
                cy = y_km[i] + r * np.sin(cand_theta)
                clat, clon = km_to_ll(cx, cy, lat0, lon0)
                in_water = ~on_land_vec(clat, clon, land_mask)
                if in_water.any():
                    water_theta = cand_theta[in_water]
                    best        = np.argmax(np.cos(water_theta - theta_mem[i]))
                    chosen      = water_theta[best]
                    spd         = np.hypot(vx[i], vy[i])
                    new_x[i]     = x_km[i] + spd * DT_L2 * np.cos(chosen)
                    new_y[i]     = y_km[i] + spd * DT_L2 * np.sin(chosen)
                    vx[i]        = spd * np.cos(chosen)
                    vy[i]        = spd * np.sin(chosen)
                    theta_mem[i] = chosen
                else:
                    new_x[i] = x_km[i]
                    new_y[i] = y_km[i]

        x_km, y_km = new_x, new_y
        step_lat, step_lon = km_to_ll(x_km, y_km, lat0, lon0)
        paths[:, step + 1, 0] = step_lat
        paths[:, step + 1, 1] = step_lon

    return paths


# ─────────────────────────────────────────────────────────────────────
#  Most probable path
# ─────────────────────────────────────────────────────────────────────
def find_most_probable_path(paths):
    """
    Return the trajectory closest to the running mean across all steps.

    paths : (N, T+1, 2)
    Returns (k, path_array) where path_array is (T+1, 2).
    """
    centroid = paths.mean(axis=0)                      # (T+1, 2)
    diff     = paths - centroid[np.newaxis, :, :]      # (N, T+1, 2)
    total_sq = (diff ** 2).sum(axis=(1, 2))            # (N,)
    k        = int(np.argmin(total_sq))
    return k, paths[k]


# ─────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='MUTE Layer-2 forward projection')
    parser.add_argument('--input', default=str(HERE / 'layer2_input.yaml'),
                        help='layer2_input.yaml from Layer 1 (default: layer2_input.yaml)')
    parser.add_argument('--time', type=int, default=N_STEPS_DEFAULT,
                        help='Projection window in minutes (default 15)')
    parser.add_argument('--N', type=int, default=1000,
                        help='Number of trajectory realisations (default 1000)')
    parser.add_argument('--rebuild-mask', action='store_true',
                        help='Force rebuild of cached land mask')
    args = parser.parse_args()

    # ── Load Layer 1 output ──────────────────────────────────────
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input not found: {in_path}")
        print("Run layer1_visualizer.py first.")
        sys.exit(1)
    with open(in_path) as f:
        cfg = yaml.safe_load(f)

    meta   = cfg.get('layer1_meta', {})
    p_init = cfg.get('p_init', {})
    stale  = bool(meta.get('stale', False))

    if stale:
        print(f"  [warn] Staleness {meta.get('staleness_hours', '?')} h "
              f"> {STALENESS_THRESHOLD} h — falling back to Watson prior peak.")
        lat0, lon0 = WATSON_PEAK_LAT, WATSON_PEAK_LON
        vx0,  vy0  = 0.0, 0.0
        source_str = 'Watson prior (stale sighting)'
    else:
        lat0 = float(p_init['lat'])
        lon0 = float(p_init['lon'])
        vx0  = float(p_init.get('vx_kmh', 0.0))
        vy0  = float(p_init.get('vy_kmh', 0.0))
        source_str = f"Layer 1 P_init  ({meta.get('staleness_hours', '?')} h stale)"

    N      = max(10, int(args.N))
    n_steps = max(1, int(args.time))

    print(f"\n  P_init   : {lat0:.4f}°N  {abs(lon0):.4f}°W")
    print(f"  Velocity : vx = {vx0:.2f}  vy = {vy0:.2f} km/h")
    print(f"  Window   : {n_steps} min  |  N = {N}  |  DT = 1 min")
    print(f"  Source   : {source_str}")

    # ── Land mask ─────────────────────────────────────────────────
    print("\n  Loading land mask …", end='', flush=True)
    land_mask, _, _ = build_land_mask(force_rebuild=args.rebuild_mask)
    print(" done.")

    # ── Simulate ──────────────────────────────────────────────────
    print(f"  Running {N} × {n_steps}-min trajectories …", end='', flush=True)
    t0  = datetime.now()
    rng = np.random.default_rng(seed=42)
    paths = simulate_paths(lat0, lon0, vx0, vy0, N, land_mask, rng, n_steps)
    print(f" done ({(datetime.now() - t0).total_seconds():.1f} s).")

    # ── Most probable path ─────────────────────────────────────────
    k, best_path = find_most_probable_path(paths)
    ep = best_path[-1]
    print(f"  Most probable path : trajectory {k}  "
          f"→ endpoint {ep[0]:.4f}°N  {abs(ep[1]):.4f}°W")

    # ── Save CSV ───────────────────────────────────────────────────
    csv_path = HERE / 'layer2_path.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['minute', 'lat', 'lon'])
        for t, (lat, lon) in enumerate(best_path):
            writer.writerow([t, round(float(lat), 6), round(float(lon), 6)])
    print(f"  Saved → {csv_path}")

    # ── Endpoint KDE ──────────────────────────────────────────────
    endpoints = paths[:, -1, :]
    all_lats  = endpoints[:, 0]
    all_lons  = endpoints[:, 1]

    lat_pad = max(0.08, (all_lats.max() - all_lats.min()) * 0.25)
    lon_pad = max(0.08, (all_lons.max() - all_lons.min()) * 0.25)
    pLmin = max(LAT_MIN, min(all_lats.min() - lat_pad, lat0 - 0.15))
    pLmax = min(LAT_MAX, max(all_lats.max() + lat_pad, lat0 + 0.15))
    pOmin = max(LON_MIN, min(all_lons.min() - lon_pad, lon0 - 0.15))
    pOmax = min(LON_MAX, max(all_lons.max() + lon_pad, lon0 + 0.15))

    grid_res = 250
    lats = np.linspace(pLmin, pLmax, grid_res)
    lons = np.linspace(pOmin, pOmax, grid_res)
    GLON, GLAT = np.meshgrid(lons, lats)

    print("  Fitting endpoint KDE …", end='', flush=True)
    kde = gaussian_kde(np.vstack([all_lats, all_lons]))
    Z   = kde(np.vstack([GLAT.ravel(), GLON.ravel()])).reshape(grid_res, grid_res)
    blocked = on_land_vec(GLAT.ravel(), GLON.ravel(), land_mask)
    Z.ravel()[blocked] = 0.0
    print(" done.")

    # ── Save density .npz ──────────────────────────────────────────
    # Load in any numpy environment:
    #   d = np.load('layer2_density.npz')
    #   Z, lats, lons = d['Z'], d['lat_grid'], d['lon_grid']
    #   plt.contourf(np.meshgrid(lons, lats)[0], np.meshgrid(lons, lats)[1], Z)
    npz_path = HERE / 'layer2_density.npz'
    np.savez(
        npz_path,
        Z=Z,                                    # (grid_res, grid_res) density
        lat_grid=lats,                          # (grid_res,) lat values
        lon_grid=lons,                          # (grid_res,) lon values
        p_init=np.array([lat0, lon0]),          # starting position
        best_path=best_path,                    # (N_STEPS+1, 2) most probable path
        bounds=np.array([pLmin, pLmax,
                         pOmin, pOmax]),        # [lat_min, lat_max, lon_min, lon_max]
    )
    print(f"  Saved → {npz_path}")
    print(f"    Keys: Z ({grid_res}×{grid_res}), lat_grid, lon_grid, "
          f"p_init, best_path ({n_steps+1}×2), bounds")

    # ── Plot — colour field + most probable path, no endpoint scatter ──
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_facecolor('#c8dff0')

    cf = ax.contourf(GLON, GLAT, Z, levels=20,
                     cmap='YlOrRd', alpha=0.75, zorder=1)
    plt.colorbar(cf, ax=ax, label='Endpoint density (KDE)', pad=0.01)

    draw_coastline(ax, pLmin, pLmax, pOmin, pOmax)

    ax.plot(best_path[:, 1], best_path[:, 0],
            color='navy', linewidth=2.0, zorder=5, label='Most probable path')
    ax.scatter(best_path[0, 1], best_path[0, 0],
               s=70, marker='o', c='white', edgecolors='navy',
               linewidths=1.3, zorder=6, label=f'P_init  ({lat0:.3f}°N)')

    ax.set_xlim(pOmin, pOmax)
    ax.set_ylim(pLmin, pLmax)
    ax.set_xlabel('Longitude (°W)', fontsize=11)
    ax.set_ylabel('Latitude (°N)', fontsize=11)
    ax.legend(loc='upper right', fontsize=9, framealpha=0.85)
    ax.grid(True, linestyle='--', alpha=0.25, zorder=0)
    ax.set_title(
        f'Layer 2 — SRKW 15-min forward projection\n'
        f'P_init: {lat0:.3f}°N  {abs(lon0):.3f}°W  |  '
        f'N = {N}  |  window = {n_steps} min  |  source: {source_str}',
        fontsize=10)

    out = HERE / f'layer2_cloud_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {out}")


if __name__ == '__main__':
    main()
