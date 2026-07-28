#!/usr/bin/env python3
"""Plot MUTE v2 route maps from on-disk input/output files only — no
route-optimizer internals imported.

Usage:
    python3 tools/plot_route_maps.py baseline <out_png> <out_csv>
        Plots route.waypoints_csv from config/voyage_config.yaml — the
        baseline route path planning starts from — and also snapshots it as
        <out_csv> ('latitude'/'longitude' columns, same format as
        waypoints.csv). The snapshot is what the viz dashboard's "original
        route" trace reads for v2 runs, so it stays correct even if
        voyage_config.yaml's route.waypoints_csv later changes — the run
        folder stays self-contained. No pipeline run needed for this step.

    python3 tools/plot_route_maps.py optimized <waypoints_csv> <out_png>
        Plots a waypoints CSV with 'latitude'/'longitude' columns — e.g. a
        run folder's waypoints.csv (the speed optimizer's input).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_baseline() -> tuple[np.ndarray, np.ndarray]:
    with open(REPO_ROOT / "config" / "voyage_config.yaml") as f:
        vcfg = yaml.safe_load(f)
    csv_path = REPO_ROOT / vcfg["route"]["waypoints_csv"]
    raw = np.loadtxt(csv_path, delimiter=",")
    return raw[:, 2], raw[:, 3]


def load_optimized(waypoints_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(waypoints_csv)
    return df["longitude"].to_numpy(), df["latitude"].to_numpy()


def plot_route(lon: np.ndarray, lat: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.plot(lon, lat, "-", color="#3d7aa8", linewidth=1.2, zorder=1)
    ax.scatter(lon, lat, s=90, color="#e8543e", edgecolor="black", linewidth=0.6, zorder=2)
    ax.set_title(f"{title} ({len(lon)} waypoints)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1 / np.cos(np.radians(np.mean(lat))))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    mode = sys.argv[1]

    if mode == "baseline":
        if len(sys.argv) != 4:
            print("Usage: python3 tools/plot_route_maps.py baseline <out_png> <out_csv>")
            sys.exit(1)
        lon, lat = load_baseline()
        out_path = Path(sys.argv[2])
        plot_route(lon, lat, "Baseline route", out_path)
        print(f"  Saved {out_path}")

        out_csv = Path(sys.argv[3])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"latitude": lat, "longitude": lon}).to_csv(out_csv, index=False)
        print(f"  Saved {out_csv}")

    elif mode == "optimized":
        if len(sys.argv) != 4:
            print("Usage: python3 tools/plot_route_maps.py optimized <waypoints_csv> <out_png>")
            sys.exit(1)
        waypoints_csv = Path(sys.argv[2])
        out_path = Path(sys.argv[3])
        if not waypoints_csv.exists():
            print(f"  Skipping — {waypoints_csv} not found.")
            return
        lon, lat = load_optimized(waypoints_csv)
        plot_route(lon, lat, "Route-optimized waypoints (speed optimizer input)", out_path)
        print(f"  Saved {out_path}")

    else:
        print(f"Unknown mode '{mode}' — expected 'baseline' or 'optimized'.")
        sys.exit(1)


if __name__ == "__main__":
    main()
