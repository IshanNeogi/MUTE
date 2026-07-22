"""
Shipping-lane loading and local corridor half-width computation.

The core idea being tested: bound each GA control point's lateral-offset
range by how much room the shipping lane actually has at that point (scanned
geometrically ahead of time), rather than a single global bound — so the GA
doesn't waste search budget on offsets that would just leave the lane.
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_SRC = REPO_ROOT / "v2" / "src"
sys.path.insert(0, str(V2_SRC / "environment"))
from environment.py_polyshp import Polyshp  # noqa: E402


def load_shiplane_union(lat_min, lat_max, lon_min, lon_max):
    lanes = Polyshp(str(V2_SRC / "environment" / "ship_lanes_data"))
    polygons = lanes.get_polygons(lat_min, lat_max, lon_min, lon_max)
    return unary_union(polygons.geometry.values)


def local_halfwidths_m(anchor_xy, normal_xy, lane_union, max_search_m=3000.0, step_m=20.0):
    """
    Scan outward from `anchor_xy` along +/- `normal_xy` in local XY (meters),
    returning (limit_neg, limit_pos): the furthest distance in each direction
    that stays inside `lane_union`. If the anchor itself isn't inside the
    lane (shouldn't happen for points taken from the real baseline route),
    returns (0.0, 0.0) as a conservative fallback.
    """
    ax, ay = anchor_xy
    nx, ny = normal_xy
    if not lane_union.covers(Point(ax, ay)):
        return 0.0, 0.0

    steps = np.arange(step_m, max_search_m + step_m, step_m)

    limit_pos = 0.0
    for d in steps:
        if lane_union.covers(Point(ax + nx * d, ay + ny * d)):
            limit_pos = d
        else:
            break

    limit_neg = 0.0
    for d in steps:
        if lane_union.covers(Point(ax - nx * d, ay - ny * d)):
            limit_neg = d
        else:
            break

    return limit_neg, limit_pos
