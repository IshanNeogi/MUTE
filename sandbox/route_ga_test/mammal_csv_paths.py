"""
Realistic mammal motion via v2's actual sighting-driven pipeline
(mammalMotion/generate_mammal_state.py: Layer 1 Ornstein-Uhlenbeck
velocity-process cloud simulation + Layer 2 most-probable-path projection,
per Lin 2023), instead of this sandbox's earlier straight-line "linear"
motion replication.

v2's mammal node (py_mammal.py) supports two motion modes: 'linear' (simple
geodesic stepping with a shoreline bounce) and 'csv' (position interpolated
from a pre-generated path). This sandbox originally only replicated
'linear' — but the sighting-driven model ('csv', generated from real
sighting reports via Layer 1/2) is the realistic one production is actually
built around. This module runs that same generator against a local copy of
the sighting config and loads its output, rather than re-deriving a
simplified motion model here.

Fully ROS-free — generate_mammal_state.py and the two layer visualizers it
calls only depend on numpy/scipy/matplotlib/pyshp/yaml, so this runs as a
plain subprocess, no ROS involved, consistent with the rest of this
sandbox.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mammal_motion import MammalState

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPO_ROOT / "mammalMotion" / "generate_mammal_state.py"


def generate_mammal_csv_paths(sighting_yaml: Path, output_dir: Path,
                               time_hours: float, n_steps: int, n_samples: int = 1000) -> Path:
    """
    Run v2's actual Layer 1 + Layer 2 sighting-driven path generator against
    `sighting_yaml`, writing layer2_path_<i>.csv (one per sighting) plus a
    mammals_config.yaml into output_dir. Returns the mammals_config.yaml path.

    --export-type test uses the current wall-clock time as the sighting
    reference (the "full route from waypoint 0" case in resolve_sighting) —
    there's no live ship voyage clock in this sandbox to sync against.
    --time-hours overrides every sighting's elapsed time uniformly rather
    than using the real gap to each sighting's fixed sighted_at timestamp:
    sighting.yaml's timestamps are static, so without this override the
    "hours ago" would keep growing every single day this script is run,
    silently drifting results and making them non-reproducible.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "mammals_config.yaml"
    cmd = [
        sys.executable, str(GENERATOR),
        "--sighting", str(sighting_yaml),
        "--output-dir", str(output_dir),
        "--config", str(config_path),
        "--export-type", "test",
        "--time-hours", str(time_hours),
        "--n-steps", str(n_steps),
        "--N", str(n_samples),
    ]
    print(f"Running sighting-driven mammal path generator ({n_samples} samples, "
          f"{time_hours:.1f}h Layer 1, {n_steps} min Layer 2 projection) ...")
    subprocess.run(cmd, check=True)
    return config_path


def load_generated_mammals(mammals_config_path: Path) -> list[tuple[MammalState, Path]]:
    """Read the generator's mammals_config.yaml. Returns [(MammalState, csv_path), ...]."""
    with open(mammals_config_path) as f:
        entries = yaml.safe_load(f)["mammals"]

    result = []
    for i, e in enumerate(entries):
        name = f"m{e['species']}_{i + 1}"
        state = MammalState(
            name=name, lat=float(e["latitude"]), lon=float(e["longitude"]),
            depth=float(e["depth"]), heading=float(e["heading"]), speed_mps=float(e["speed"]),
        )
        result.append((state, Path(e["csv_path"])))
    return result


def sample_csv_path(csv_path: Path, n_minutes: int):
    """
    Interpolate a generated layer2_path_<i>.csv (columns: minute, lat, lon)
    at every integer minute 0..n_minutes, mirroring v2's
    Mammal._update_state_csv. np.interp holds the position constant beyond
    the CSV's last entry, matching production's behaviour there too.
    """
    df = pd.read_csv(csv_path)
    minutes = np.arange(n_minutes + 1)
    lats = np.interp(minutes, df["minute"].to_numpy(), df["lat"].to_numpy())
    lons = np.interp(minutes, df["minute"].to_numpy(), df["lon"].to_numpy())
    return lats, lons
