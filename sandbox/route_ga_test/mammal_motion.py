"""
Pure-Python replication of v2's mammal linear-motion model
(v2/src/mammals/mammals/py_mammal.py: update_state(), motion='linear'), with
no ROS involved. Loads real mammal initial states from a saved case-study run
and steps them forward minute-by-minute exactly like the live mammal node
does, including the shoreline "bounce" (flip heading 180 deg if the step
would land on land).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_SRC = REPO_ROOT / "v2" / "src"
sys.path.insert(0, str(V2_SRC / "environment"))
from environment.py_polyshp import Polyshp  # noqa: E402

from geometry import GEODESIC  # noqa: E402


class MammalState(NamedTuple):
    name: str
    lat: float
    lon: float
    depth: float
    heading: float
    speed_mps: float


def load_mammal_params(case_dir: Path) -> list[MammalState]:
    """Load every m*_params.yaml in a saved case-study run directory."""
    mammals = []
    for yaml_path in sorted(case_dir.glob("m*_params.yaml")):
        with open(yaml_path) as f:
            data = yaml.safe_load(f)
        node_name = next(k for k in data if k != "sim_parameters")
        p = data[node_name]["ros__parameters"]
        mammals.append(MammalState(
            name=node_name,
            lat=float(p["latitude"]),
            lon=float(p["longitude"]),
            depth=float(p["depth"]),
            heading=float(p["heading"]),
            speed_mps=float(p["speed"]),
        ))
    return mammals


def load_shoreline_polygons(lat_min, lat_max, lon_min, lon_max):
    shoreline = Polyshp(str(V2_SRC / "environment" / "shoreline_data"))
    return shoreline.get_polygons(lat_min, lat_max, lon_min, lon_max)


def prepare_shoreline(shoreline_polygons):
    """
    Union + prepare the shoreline polygons once so each on-land check is a
    single fast predicate against one prepared geometry, instead of looping
    shapely .contains() over every one of the ~500 individual coastline
    features at every simulation step (the naive version of this took over a
    minute for a few mammals across a multi-hour transit).
    """
    if shoreline_polygons is None or len(shoreline_polygons) == 0:
        return None
    return prep(unary_union(shoreline_polygons.geometry.values))


def _on_land(lat: float, lon: float, prepared_shoreline) -> bool:
    if prepared_shoreline is None:
        return False
    return prepared_shoreline.contains(Point(lon, lat))


def simulate_linear_path(mammal: MammalState, n_minutes: int, shoreline_polygons=None):
    """
    Step the mammal forward minute-by-minute exactly like py_mammal.py's
    clock_callback -> update_state('linear') does: at each 1-minute tick,
    move `speed_mps * 60` meters along the current heading, then flip heading
    180 deg (for the *next* step) if that landed on land.

    `shoreline_polygons` may be the raw GeoDataFrame from load_shoreline_polygons
    (prepared internally) or an already-prepared geometry from
    prepare_shoreline() (pass that in when simulating multiple mammals, so the
    union/prepare cost is paid once, not once per mammal).

    Returns (lats, lons) arrays of length n_minutes + 1 (index 0 = t=0).
    """
    prepared = (prepare_shoreline(shoreline_polygons)
                if shoreline_polygons is None or hasattr(shoreline_polygons, "geometry")
                else shoreline_polygons)

    lats = np.empty(n_minutes + 1)
    lons = np.empty(n_minutes + 1)
    lats[0], lons[0] = mammal.lat, mammal.lon
    heading = mammal.heading

    for t in range(1, n_minutes + 1):
        distance_m = mammal.speed_mps * 60.0
        lon2, lat2, _ = GEODESIC.fwd(lons[t - 1], lats[t - 1], heading, distance_m)
        lats[t], lons[t] = lat2, lon2
        if _on_land(lat2, lon2, prepared):
            heading = (heading + 180.0) % 360.0

    return lats, lons


def position_at_time(lats: np.ndarray, lons: np.ndarray, t_min: np.ndarray):
    """Interpolate a stepped per-minute path at arbitrary (fractional) query times."""
    minutes = np.arange(len(lats))
    lat_q = np.interp(t_min, minutes, lats)
    lon_q = np.interp(t_min, minutes, lons)
    return lat_q, lon_q
