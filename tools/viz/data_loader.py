"""Load and validate data from a MUTE run directory."""
from pathlib import Path
import pandas as pd
import yaml
import glob
import math

REQUIRED_FILES = [
    'ship_track.csv',
    'info.yaml',
    'simulation_results.txt',
]

OPTIONAL_FILES = [
    'source_noise_spl.csv',
]


def validate_run(run_dir: Path):
    """Return list of missing required files/dirs. Empty list = OK."""
    missing = []
    for f in REQUIRED_FILES:
        if not (run_dir / f).exists():
            missing.append(f)
    mammal_dir = run_dir / 'mammal_data'
    mammal_csvs = list(mammal_dir.glob('*_received_level.csv')) if mammal_dir.exists() else []
    if not mammal_csvs:
        missing.append('mammal_data/*_received_level.csv')
    return missing


def parse_simulation_results(path: Path) -> dict:
    results = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if ':' in line:
                k, _, v = line.partition(':')
                results[k.strip()] = v.strip()
    return results


def load_run(run_dir: Path) -> dict:
    """Load all data from a run directory. Returns a dict with validated DataFrames."""
    data = {}

    with open(run_dir / 'info.yaml') as f:
        data['info'] = yaml.safe_load(f)

    ship_track = pd.read_csv(run_dir / 'ship_track.csv')
    ship_track = ship_track.dropna(subset=['latitude', 'longitude'])
    data['ship_track'] = ship_track

    spl_path = run_dir / 'source_noise_spl.csv'
    data['source_spl'] = pd.read_csv(spl_path) if spl_path.exists() else None

    orig_path = run_dir / 'original_speeds.csv'
    data['original_speeds'] = pd.read_csv(orig_path) if orig_path.exists() else None

    opt_path = run_dir / 'optimized_speeds.csv'
    data['optimized_speeds'] = pd.read_csv(opt_path) if opt_path.exists() else None

    orig_wp = run_dir / 'original_waypoints.csv'
    opt_wp = run_dir / 'optimized_waypoints.csv'
    if orig_wp.exists() or opt_wp.exists():
        data['original_waypoints'] = pd.read_csv(orig_wp) if orig_wp.exists() else None
        data['optimized_waypoints'] = pd.read_csv(opt_wp) if opt_wp.exists() else None
    else:
        # v2: baseline_waypoints.csv is a run-start snapshot of the original
        # source route (saved by tools/plot_route_maps.py, before any
        # optimization) — waypoints.csv is route_optimization's actual
        # (upsampled, full-resolution) result. Both full baseline resolution,
        # so _is_path_optimized() can compare them directly.
        orig_wp_path = run_dir / 'baseline_waypoints.csv'
        opt_wp_path = run_dir / 'waypoints.csv'
        data['original_waypoints'] = pd.read_csv(orig_wp_path) if orig_wp_path.exists() else None
        data['optimized_waypoints'] = pd.read_csv(opt_wp_path) if opt_wp_path.exists() else None

    data['sim_results'] = parse_simulation_results(run_dir / 'simulation_results.txt')

    mammal_files = sorted((run_dir / 'mammal_data').glob('*_received_level.csv'))
    mammals = {}
    for mf in mammal_files:
        name = mf.stem.replace('_received_level', '')
        df = pd.read_csv(mf)
        # Drop rows with no position data (time_min=0 before clock started, or all NaN)
        if 'latitude' in df.columns:
            df = df.dropna(subset=['latitude', 'longitude'])
        mammals[name] = df
    data['mammals'] = mammals

    return data


def compute_broadband_spl(row, freq_prefix='freq_') -> float:
    """Sum per-frequency SPL values to broadband dB (10*log10(sum(10^(spl/10))))."""
    cols = [c for c in row.index if c.startswith(freq_prefix)]
    vals = row[cols].values.astype(float)
    vals = vals[vals > 0]
    if len(vals) == 0:
        return 0.0
    return 10.0 * math.log10(sum(10.0 ** (v / 10.0) for v in vals))


def build_broadband_series(df: pd.DataFrame, freq_prefix='freq_') -> pd.Series:
    """Return a Series of broadband dB values for each row in df."""
    freq_cols = [c for c in df.columns if c.startswith(freq_prefix)]
    if not freq_cols:
        return pd.Series(dtype=float)
    vals = df[freq_cols].values.astype(float)
    vals = vals.clip(min=0)
    # Avoid log(0): replace 0 with small value before summing
    power = 10.0 ** (vals / 10.0)
    power[vals == 0] = 0
    total = power.sum(axis=1)
    total = total.clip(min=1e-30)
    import numpy as np
    bb = 10.0 * np.log10(total)
    bb[total < 1e-20] = 0.0
    return pd.Series(bb, index=df.index)
