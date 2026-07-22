#!/usr/bin/env python3
"""
generate_mammal_state.py

Reads config/sighting.yaml (a list of sightings), runs Layer 1
then Layer 2 for each, writes layer2_path_<i>.csv to config/mammal_configs/,
and replaces config/mammal_configs/mammals_config.yaml with one CSV entry per sighting.

Usage:
    python3 generate_mammal_state.py
    python3 generate_mammal_state.py --N 1000 --n-steps 800
"""
import argparse
import csv
import sys
from datetime import datetime, timezone, timedelta

PDT = timezone(timedelta(hours=-7))
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from layer1_visualizer import (
    build_land_mask, simulate_cloud, find_kde_mode, cardinal_to_rad,
    LAT_MIN, LAT_MAX, LON_MIN, LON_MAX,
)
from layer2_visualizer import simulate_paths, find_most_probable_path

DEFAULT_SPEED_KMH = 2.5


def direction_to_velocity(direction, speed_kmh):
    """Convert cardinal direction + speed to (vx, vy) in km/h (east, north)."""
    if not direction:
        return 0.0, 0.0
    theta = cardinal_to_rad(str(direction))
    return float(speed_kmh * np.cos(theta)), float(speed_kmh * np.sin(theta))


def write_csv(path, best_path, stagnant_minutes=0, stagnant_lat=None, stagnant_lon=None):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['minute', 'lat', 'lon'])
        for i in range(stagnant_minutes):
            writer.writerow([i, f'{stagnant_lat:.6f}', f'{stagnant_lon:.6f}'])
        for j, (lat, lon) in enumerate(best_path):
            writer.writerow([stagnant_minutes + j, f'{lat:.6f}', f'{lon:.6f}'])


def resolve_sighting(time_hours_ago, elapsed_minutes, current_waypoint):
    """
    Derive Layer 1 march duration and sighting_waypoint from ship state.

    Waypoint 0 (full route optimization):
        Elapsed time is irrelevant. Layer 1 marches the full time_hours_ago.
        No stagnation; CSV starts at t=0.

    Case 1 — waypoint > 0, sighted before ship departed (sighting_min > elapsed_min):
        Layer 1 marches (sighting_min - elapsed_min) to reach ship departure.
        No stagnation; CSV starts at t=0.

    Case 2 — waypoint > 0, sighted during the voyage (sighting_min <= elapsed_min):
        Layer 1 marches the full time_hours_ago to reach current ship time.
        CSV prepended with current_waypoint stagnant minutes.

    Returns (layer1_hours, sighting_waypoint, case)
    """
    if current_waypoint == 0:
        return time_hours_ago, 0, 0

    sighting_min = time_hours_ago * 60.0
    if sighting_min > elapsed_minutes:
        layer1_h          = (sighting_min - elapsed_minutes) / 60.0
        sighting_waypoint = 0
        case              = 1
    else:
        layer1_h          = time_hours_ago
        sighting_waypoint = current_waypoint
        case              = 2
    return layer1_h, sighting_waypoint, case


def process_sighting(s, idx, args, land_mask, output_dir, elapsed_minutes, current_waypoint,
                     time_hours_ago=None):
    """Run L1 + L2 for one sighting entry. Returns a mammals_config entry dict."""
    lat0      = float(s['lat'])
    lon0      = float(s['lon'])
    time_h    = args.time_hours if args.time_hours is not None else (
                time_hours_ago if time_hours_ago is not None else float(s['time_hours_ago']))
    direction = s.get('direction')
    speed_kmh = float(s['speed_kmh']) if s.get('speed_kmh') else DEFAULT_SPEED_KMH
    species   = int(s.get('species', 0))

    layer1_h, sighting_waypoint, case = resolve_sighting(time_h, elapsed_minutes, current_waypoint)

    case_label = {0: 'full-route', 1: 'pre-departure', 2: 'mid-voyage'}.get(case, str(case))
    print(f"\n[{idx+1}] ({lat0:.4f}, {lon0:.4f})  {time_h:.2f}h ago  "
          f"dir={direction}  speed={speed_kmh:.1f} km/h  "
          f"→ {case_label}, L1={layer1_h:.3f}h, waypoint={sighting_waypoint}")

    rng = np.random.default_rng(42 + idx)

    # Layer 1
    vx0, vy0 = direction_to_velocity(direction, speed_kmh)
    if layer1_h == 0.0:
        print(f"     Layer 1: skipped (layer1_h=0, using sighting position directly)")
        mode_lat, mode_lon = lat0, lon0
        mean_vx, mean_vy   = vx0, vy0
    else:
        print(f"     Layer 1: marching {layer1_h:.3f}h with N={args.N} ...")
        cloud, end_vx, end_vy = simulate_cloud(
            lat0, lon0, layer1_h, args.N,
            vx0=vx0, vy0=vy0,
            land_mask=land_mask, rng=rng,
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
        print(f"     Layer 1 done.  Mode: ({mode_lat:.5f}, {mode_lon:.5f})  "
              f"v=({mean_vx:.2f}, {mean_vy:.2f}) km/h")

    # Layer 2
    print(f"     Layer 2: projecting {args.n_steps} min with N={args.N} ...")
    paths = simulate_paths(mode_lat, mode_lon, mean_vx, mean_vy,
                           args.N, land_mask, rng, args.n_steps)
    _, best_path = find_most_probable_path(paths)
    print(f"     Layer 2 done.  t=0→({best_path[0,0]:.5f}, {best_path[0,1]:.5f})  "
          f"t={args.n_steps}→({best_path[-1,0]:.5f}, {best_path[-1,1]:.5f})")

    # Save CSV
    csv_path = output_dir / f'layer2_path_{idx}.csv'
    write_csv(csv_path, best_path,
              stagnant_minutes=sighting_waypoint,
              stagnant_lat=lat0, stagnant_lon=lon0)
    total_rows = sighting_waypoint + len(best_path)
    print(f"     Saved: {csv_path}  ({sighting_waypoint} stagnant + {len(best_path)} O-U = {total_rows} rows)")

    return {
        'species':           species,
        'latitude':          round(float(best_path[0, 0]), 6),
        'longitude':         round(float(best_path[0, 1]), 6),
        'depth':             12.0,
        'heading':           0.0,
        'speed':             2.2,
        'start_clock':       0,
        'motion':            'csv',
        'csv_path':          str(csv_path.resolve()),
        'sighting_waypoint': sighting_waypoint,
    }


def main():
    here = Path(__file__).parent

    parser = argparse.ArgumentParser(description='Generate mammal CSV paths from sightings.')
    parser.add_argument('--sighting',     default=str(here.parent / 'config' / 'sighting.yaml'))
    parser.add_argument('--ship-state',   default=str(here.parent / 'simulator' / 'ship_state.yaml'))
    parser.add_argument('--output-dir',   default=str(here.parent / 'config' / 'mammal_configs'))
    parser.add_argument('--config',       default=str(here.parent / 'config' / 'mammal_configs' / 'mammals_config.yaml'))
    parser.add_argument('--N',            type=int,   default=1000)
    parser.add_argument('--n-steps',      type=int,   default=800)
    parser.add_argument('--time-hours',   type=float, default=None,
                        help='Override time_hours_ago for all sightings')
    parser.add_argument('--rebuild-mask', action='store_true')
    parser.add_argument('--export-type',  default='test',
                        help="'test' (wall-clock reference time, default) or "
                             "'simulator' (read simulator/ship_state.yaml for current "
                             "waypoint/sim-clock). Callers (mammals_launch_new.py, "
                             "sim.py) always pass this explicitly.")
    args = parser.parse_args()

    export_type = args.export_type

    # In test mode skip ship_state entirely — always full-route from waypoint 0,
    # reference time is current PDT wall clock (simulator never runs in test mode)
    if export_type == 'test':
        current_waypoint = 0
        elapsed_minutes  = 0.0
        current_sim_time = datetime.now(tz=PDT).replace(tzinfo=None)
        print(f"Test mode — using current PDT time as reference.")
    else:
        # Simulator mode: read ship_state.yaml for waypoint and sim clock
        with open(args.ship_state) as f:
            doc = yaml.safe_load(f)
        ship = doc.get('ship_state') or {}
        if ship:
            pos  = ship.get('position', {})
            t    = ship.get('time', {})
            current_waypoint = int(pos.get('nearest_waypoint_index', 0))
            elapsed_minutes  = float(t.get('elapsed_min', 0.0))
            sim_time_str = t.get('current_sim_time')
            if sim_time_str:
                current_sim_time = datetime.strptime(
                    str(sim_time_str).replace(' PDT', '').replace(' PST', '').strip(),
                    '%Y-%m-%d %H:%M:%S'
                )
            else:
                current_sim_time = datetime.now(tz=PDT).replace(tzinfo=None)
        else:
            current_waypoint = 0
            elapsed_minutes  = 0.0
            current_sim_time = datetime.now(tz=PDT).replace(tzinfo=None)
            print("Voyage not started — using current PDT time as reference.")
    print(f"Ship state: waypoint={current_waypoint}, elapsed={elapsed_minutes:.0f} min, "
          f"ref_time={current_sim_time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Load sightings list
    with open(args.sighting) as f:
        data = yaml.safe_load(f)
    sightings = data['sightings']
    print(f"Loaded {len(sightings)} sighting(s) from {args.sighting}")

    # Build land mask once — shared across all sightings
    land_mask, _, _ = build_land_mask(force_rebuild=args.rebuild_mask)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # Remove stale CSVs from any previous run with more sightings
    for old in output_dir.glob('layer2_path_*.csv'):
        old.unlink()

    # Process each sighting
    entries = []
    csv_idx = 0
    for idx, s in enumerate(sightings):
        # Resolve time_hours_ago from sighted_at timestamp if available
        time_hours_ago = None
        sighted_at_str = s.get('sighted_at')
        if sighted_at_str and current_sim_time is not None:
            sighted_at = datetime.strptime(
                str(sighted_at_str).replace(' PDT', '').replace(' PST', '').strip(),
                '%Y-%m-%d %H:%M'
            )
            if sighted_at > current_sim_time:
                print(f"[{idx+1}] Skipping — sighting at {sighted_at} is after "
                      f"current sim time {current_sim_time}")
                continue
            time_hours_ago = (current_sim_time - sighted_at).total_seconds() / 3600.0

        try:
            entry = process_sighting(s, csv_idx, args, land_mask, output_dir,
                                     elapsed_minutes, current_waypoint,
                                     time_hours_ago=time_hours_ago)
            entries.append(entry)
            csv_idx += 1
        except Exception as e:
            print(f"[{idx+1}] Skipping — unreliable sighting ({type(e).__name__}: {e})")

    # Write mammals_config.yaml — exactly one entry per sighting
    config_path = Path(args.config)
    with open(config_path, 'w') as f:
        yaml.safe_dump({'mammals': entries}, f, sort_keys=False)
    print(f"\nWrote {len(entries)} mammal(s) to {config_path}")


if __name__ == '__main__':
    main()
