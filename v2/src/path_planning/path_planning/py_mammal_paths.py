"""
Real, sighting-driven mammal paths for route optimization — runs the same
generator mammalMotion/generate_mammal_state.py uses (Layer 1 Ornstein-
Uhlenbeck cloud simulation + Layer 2 most-probable-path projection, per Lin
2023) directly from path_planning, rather than a simplified motion model.

v2's mammal node (mammals/py_mammal.py) supports two motion modes: 'linear'
(simple geodesic stepping) and 'csv' (position interpolated from a
pre-generated path). 'csv', generated from real sighting reports, is the
realistic model production actually simulates mammal motion with — so
route optimization uses the exact same generated paths, not a re-derived
approximation, for consistency between what the route was optimized against
and what mammals actually do during the voyage.

Writes to config/mammal_configs/ (the generator's own default output
location) — the same place mammals_launch_new.py's own optional generation
step writes to. Both consumers reading/writing that shared location is a
known coupling point: if mammals_launch_new.py separately regenerates after
path_planning has already optimized against an earlier generation, the two
would diverge. Not resolved here — see the discussion this was ported from.

No --time-hours override: each sighting's real elapsed time (now minus its
sighted_at timestamp) drives how far Layer 1 diffuses it, so a stale
sighting correctly shows more positional uncertainty than a fresh one.

Fully ROS-free — generate_mammal_state.py and the Layer 1/2 modules it calls
only depend on numpy/scipy/matplotlib/pyshp/yaml/pandas, so this runs as a
plain subprocess, no ROS involved.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def find_repo_root(start_path: Path) -> Path:
    current = start_path.resolve()
    while current != current.parent:
        if (current / "mammalMotion").is_dir() and (current / "config").is_dir():
            return current
        current = current.parent
    raise FileNotFoundError("Could not locate repo root (expected mammalMotion/ and config/).")


REPO_ROOT = find_repo_root(Path(__file__))
GENERATOR = REPO_ROOT / "mammalMotion" / "generate_mammal_state.py"
DEFAULT_SIGHTING_YAML = REPO_ROOT / "config" / "sighting.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "config" / "mammal_configs"


def generate_mammal_csv_paths(sighting_yaml: Path, output_dir: Path, n_steps: int,
                               n_samples: int = 1000, logger=None) -> Path:
    """
    Run the real Layer 1 + Layer 2 sighting-driven path generator against
    `sighting_yaml`, writing layer2_path_<i>.csv (one per sighting) plus a
    mammals_config.yaml into output_dir. Returns the mammals_config.yaml
    path. --export-type test uses the current wall-clock time as each
    sighting's reference point (the "full route from waypoint 0" case) —
    there's no live ship voyage clock to sync against at planning time.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "mammals_config.yaml"
    cmd = [
        sys.executable, str(GENERATOR),
        "--sighting", str(sighting_yaml),
        "--output-dir", str(output_dir),
        "--config", str(config_path),
        "--export-type", "test",
        "--n-steps", str(n_steps),
        "--N", str(n_samples),
    ]
    msg = (f"Running sighting-driven mammal path generator ({n_samples} samples, "
           f"{n_steps} min Layer 2 projection) ...")
    logger.info(msg) if logger else print(msg)
    subprocess.run(cmd, check=True)
    return config_path


def load_generated_mammal_paths(mammals_config_path: Path, n_minutes: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """
    Read the generator's mammals_config.yaml and interpolate each mammal's
    csv_path at every integer minute 0..n_minutes, mirroring v2's
    Mammal._update_state_csv (np.interp holds position constant beyond the
    CSV's last entry, matching production behaviour there too).

    Returns [(name, lats, lons), ...], one entry per sighting/mammal.
    """
    with open(mammals_config_path) as f:
        entries = yaml.safe_load(f)["mammals"]

    minutes = np.arange(n_minutes + 1)
    result = []
    for i, e in enumerate(entries):
        name = f"m{e['species']}_{i + 1}"
        df = pd.read_csv(e["csv_path"])
        lats = np.interp(minutes, df["minute"].to_numpy(), df["lat"].to_numpy())
        lons = np.interp(minutes, df["minute"].to_numpy(), df["lon"].to_numpy())
        result.append((name, lats, lons))
    return result
