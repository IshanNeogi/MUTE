#!/usr/bin/env python3
"""
visualize_mammals.py

Reads config/sighting.yaml, runs Layer 1 and Layer 2 for each valid
sighting, and saves two combined PNG images to archive/visualizer_output/:

  layer1_all_clouds.png  — endpoint clouds (stochastic spread) for all mammals
  layer2_all_paths.png   — optimal trajectories forward from P_init

Map covers the full MUTE study area: lat 47.408–50.318, lon -125.36–-122.15.

Usage:
    python3 visualize_mammals.py
    python3 visualize_mammals.py --N 600 --n-steps 800
"""

import argparse
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
MAMMAL_MOTION_DIR = HERE.parent          # mammalMotion/ — where layer1/2_visualizer.py live
REPO = HERE.parent.parent                # repo root

sys.path.insert(0, str(MAMMAL_MOTION_DIR))
from layer1_visualizer import (
    build_land_mask, simulate_cloud, find_kde_mode, cardinal_to_rad,
    draw_coastline,
    LAT_MIN, LAT_MAX, LON_MIN, LON_MAX,
)
from layer2_visualizer import simulate_paths, find_most_probable_path

PDT              = timezone(timedelta(hours=-7))
DEFAULT_SPEED    = 2.5   # km/h
COLORS           = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3',
                    '#ff7f00', '#a65628', '#f781bf', '#17becf']


def direction_to_velocity(direction, speed_kmh):
    if not direction:
        return 0.0, 0.0
    theta = cardinal_to_rad(str(direction))
    return float(speed_kmh * np.cos(theta)), float(speed_kmh * np.sin(theta))


def resolve_current_time():
    """Return current_sim_time as naive PDT datetime, respecting export_type."""
    try:
        with open(REPO / 'config' / 'voyage_config.yaml') as f:
            vcfg = yaml.safe_load(f)
        export_type = vcfg.get('voyage', {}).get('export_type', 'test')
    except Exception:
        export_type = 'test'

    if export_type == 'test':
        return datetime.now(tz=PDT).replace(tzinfo=None), 'test'

    # Simulator mode — read ship_state
    try:
        with open(REPO / 'simulator' / 'ship_state.yaml') as f:
            doc = yaml.safe_load(f)
        ship = doc.get('ship_state') or {}
        if ship:
            sim_time_str = ship.get('time', {}).get('current_sim_time')
            if sim_time_str:
                t = datetime.strptime(
                    str(sim_time_str).replace(' PDT', '').replace(' PST', '').strip(),
                    '%Y-%m-%d %H:%M:%S'
                )
                return t, 'simulator'
    except Exception:
        pass
    return datetime.now(tz=PDT).replace(tzinfo=None), 'simulator-fallback'


def load_ship_route():
    """Load baseline ship route for map context. Returns (lats, lons) or (None, None)."""
    try:
        import pandas as pd
        df = pd.read_csv(REPO / 'simulator' / 'baselinePath.csv')
        return df['latitude'].values, df['longitude'].values
    except Exception:
        return None, None


def process_sightings(sightings, current_sim_time, land_mask, N, n_steps):
    """Run Layer 1 + Layer 2 for each valid sighting. Returns list of result dicts."""
    results = []
    for idx, s in enumerate(sightings):
        sighted_at_str = s.get('sighted_at')
        if not sighted_at_str:
            print(f"  [{idx+1}] Skipping — no sighted_at timestamp")
            continue

        sighted_at = datetime.strptime(
            str(sighted_at_str).replace(' PDT', '').replace(' PST', '').strip(),
            '%Y-%m-%d %H:%M'
        )
        if sighted_at > current_sim_time:
            print(f"  [{idx+1}] Skipping — future sighting ({sighted_at})")
            continue

        time_h   = (current_sim_time - sighted_at).total_seconds() / 3600.0
        lat0     = float(s['lat'])
        lon0     = float(s['lon'])
        speed    = float(s['speed_kmh']) if s.get('speed_kmh') else DEFAULT_SPEED
        vx0, vy0 = direction_to_velocity(s.get('direction'), speed)
        desc     = s.get('description', f'{lat0:.3f}°N {abs(lon0):.3f}°W')
        color    = COLORS[idx % len(COLORS)]

        print(f"\n  [{idx+1}] {desc}")
        print(f"        {time_h:.2f}h ago  dir={s.get('direction')}  speed={speed:.1f} km/h")

        rng = np.random.default_rng(42 + idx)

        try:
            print(f"        Layer 1: marching {time_h:.2f}h  N={N} ...", end='', flush=True)
            cloud, end_vx, end_vy = simulate_cloud(
                lat0, lon0, time_h, N,
                vx0=vx0, vy0=vy0, land_mask=land_mask, rng=rng,
            )
            buf = 0.5
            mode_lat, mode_lon, _, _, _ = find_kde_mode(
                cloud,
                plot_lat_min=max(LAT_MIN, cloud[:, 0].min() - buf),
                plot_lat_max=min(LAT_MAX, cloud[:, 0].max() + buf),
                plot_lon_min=max(LON_MIN, cloud[:, 1].min() - buf),
                plot_lon_max=min(LON_MAX, cloud[:, 1].max() + buf),
                land_mask=land_mask,
            )
            mean_vx = float(np.mean(end_vx))
            mean_vy = float(np.mean(end_vy))
            print(f" done  P_init=({mode_lat:.4f}, {mode_lon:.4f})")
        except Exception as e:
            print(f" FAILED ({type(e).__name__}: {e}) — skipping")
            continue

        try:
            print(f"        Layer 2: projecting {n_steps} min ...", end='', flush=True)
            paths = simulate_paths(mode_lat, mode_lon, mean_vx, mean_vy,
                                   N, land_mask, rng, n_steps)
            _, best_path = find_most_probable_path(paths)
            print(" done")
        except Exception as e:
            print(f" FAILED ({type(e).__name__}: {e}) — skipping")
            continue

        results.append({
            'label':     f'M{idx+1}',
            'desc':      desc,
            'lat0':      lat0,
            'lon0':      lon0,
            'time_h':    time_h,
            'color':     color,
            'cloud':     cloud,
            'mode_lat':  mode_lat,
            'mode_lon':  mode_lon,
            'best_path': best_path,
        })

    return results


def plot_layer1(results, current_sim_time, N, route_lats, route_lons, out_path):
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_facecolor('#c8dff0')
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)

    if route_lons is not None:
        ax.plot(route_lons, route_lats, '-', color='white', lw=1.0,
                alpha=0.55, zorder=2, label='Ship route')

    draw_coastline(ax, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)

    rng_show = np.random.default_rng(0)
    for r in results:
        cloud = r['cloud']
        c     = r['color']
        n_show = min(300, len(cloud))
        show   = rng_show.choice(len(cloud), n_show, replace=False)
        ax.scatter(cloud[show, 1], cloud[show, 0],
                   s=5, color=c, alpha=0.25, zorder=3)
        # Sighting origin
        ax.scatter(r['lon0'], r['lat0'], s=180, marker='*', color=c,
                   edgecolors='black', linewidths=0.7, zorder=6)
        # P_init (KDE mode)
        ax.scatter(r['mode_lon'], r['mode_lat'], s=100, marker='D', color=c,
                   edgecolors='black', linewidths=0.7, zorder=6,
                   label=(f"{r['label']}: {r['desc'][:35]}\n"
                          f"         sighted {r['time_h']:.1f}h ago  "
                          f"→ P_init ({r['mode_lat']:.3f}, {r['mode_lon']:.3f})"))

    ax.set_xlabel('Longitude (°)', fontsize=11)
    ax.set_ylabel('Latitude (°)', fontsize=11)
    ax.set_title(
        f"Layer 1 — Endpoint Clouds for all Mammals\n"
        f"Reference time: {current_sim_time.strftime('%Y-%m-%d %H:%M')} PDT  |  "
        f"N={N} particles  |  ★ = sighting  ◆ = P_init",
        fontsize=11,
    )
    ax.legend(loc='lower right', fontsize=8, framealpha=0.88)
    ax.grid(True, linestyle='--', alpha=0.18, zorder=0)

    fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Saved: {out_path}")


def plot_layer2(results, current_sim_time, n_steps, route_lats, route_lons, out_path):
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_facecolor('#c8dff0')
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)

    if route_lons is not None:
        ax.plot(route_lons, route_lats, '-', color='white', lw=1.0,
                alpha=0.55, zorder=2, label='Ship route')

    draw_coastline(ax, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)

    for r in results:
        c    = r['color']
        path = r['best_path']
        ax.plot(path[:, 1], path[:, 0], '-', color=c, lw=2.0, alpha=0.85, zorder=4)
        # Start of Layer 2 trajectory (= P_init)
        ax.scatter(path[0, 1], path[0, 0], s=90, marker='o', color=c,
                   edgecolors='black', linewidths=0.7, zorder=5)
        # End of projection
        ax.scatter(path[-1, 1], path[-1, 0], s=90, marker='s', color=c,
                   edgecolors='black', linewidths=0.7, zorder=5)
        # Original sighting
        ax.scatter(r['lon0'], r['lat0'], s=180, marker='*', color=c,
                   edgecolors='black', linewidths=0.7, zorder=6,
                   label=(f"{r['label']}: {r['desc'][:35]}\n"
                          f"         sighted {r['time_h']:.1f}h ago"))

    ax.set_xlabel('Longitude (°)', fontsize=11)
    ax.set_ylabel('Latitude (°)', fontsize=11)
    ax.set_title(
        f"Layer 2 — Optimal Trajectories for all Mammals\n"
        f"Reference time: {current_sim_time.strftime('%Y-%m-%d %H:%M')} PDT  |  "
        f"{n_steps}-minute projection  |  ★ = sighting  ● = start  ■ = end",
        fontsize=11,
    )
    ax.legend(loc='lower right', fontsize=8, framealpha=0.88)
    ax.grid(True, linestyle='--', alpha=0.18, zorder=0)

    fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize all mammal trajectories from sightings.')
    parser.add_argument('--N',       type=int, default=400,
                        help='Particles per sighting (default 400; use 1000 for full fidelity)')
    parser.add_argument('--n-steps', type=int, default=800,
                        help='Layer 2 projection window in minutes (default 800)')
    parser.add_argument('--rebuild-mask', action='store_true')
    args = parser.parse_args()

    output_dir = MAMMAL_MOTION_DIR / 'archive' / 'visualizer_output'
    output_dir.mkdir(exist_ok=True)

    # ── Reference time ───────────────────────────────────────────────
    current_sim_time, mode = resolve_current_time()
    print(f"Mode: {mode}")
    print(f"Reference time: {current_sim_time.strftime('%Y-%m-%d %H:%M:%S')} PDT")

    # ── Load sightings ───────────────────────────────────────────────
    sighting_path = REPO / 'config' / 'sighting.yaml'
    with open(sighting_path) as f:
        data = yaml.safe_load(f)
    sightings = data['sightings']
    print(f"Loaded {len(sightings)} sighting(s) from {sighting_path}")

    # ── Land mask ────────────────────────────────────────────────────
    print("\nBuilding land mask ...")
    land_mask, _, _ = build_land_mask(force_rebuild=args.rebuild_mask)

    # ── Ship route ───────────────────────────────────────────────────
    route_lats, route_lons = load_ship_route()

    # ── Process ──────────────────────────────────────────────────────
    print(f"\nProcessing sightings (N={args.N}, n_steps={args.n_steps}) ...")
    results = process_sightings(sightings, current_sim_time, land_mask,
                                args.N, args.n_steps)

    if not results:
        print("\nNo valid sightings — nothing to plot.")
        sys.exit(0)

    print(f"\n{len(results)} mammal(s) processed. Generating images ...")

    plot_layer1(results, current_sim_time, args.N,
                route_lats, route_lons,
                output_dir / 'layer1_all_clouds.png')

    plot_layer2(results, current_sim_time, args.n_steps,
                route_lats, route_lons,
                output_dir / 'layer2_all_paths.png')

    print("\nDone.")


if __name__ == '__main__':
    main()
