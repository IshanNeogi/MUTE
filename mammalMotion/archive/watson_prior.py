#!/usr/bin/env python3
"""
Watson prior visualiser for MUTE-DSS.

Loads and plots the pre-fitted sklearn KDE representing the spatio-temporal
prior distribution of Southern Resident Killer Whale (SRKW) locations in
the Salish Sea.  This is the 'Watson prior' referenced in the MUTE paper
(Royal Society Interface submission): a log-Gaussian Cox process / KDE
fitted to historical sighting records, giving a monthly prior on where
pods are likely to be before any real-time sighting data is incorporated.

The KDE model file must already exist at:
    v1/src/mammals/kde_models/population_data/kde_model_species_0.pickle

If it does not exist, run:
    python v1/src/archive/mammals_kde_training/create_population_kde.py

Usage:
    python watson_prior.py
    python watson_prior.py --species 0
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

try:
    import shapefile
    _HAVE_SHP = True
except ImportError:
    _HAVE_SHP = False
    print("[warn] pyshp not installed — coastline will not be drawn.")

HERE      = Path(__file__).resolve().parent
MUTE_ROOT = HERE.parent.parent   # mammalMotion/archive/ -> mammalMotion/ -> repo root
SHP_PATH  = MUTE_ROOT / 'v1/src/environment/shoreline_data/north_america_shorlines.shp'
KDE_DIR   = MUTE_ROOT / 'v1/src/mammals/kde_models/population_data'
DATA_DIR  = MUTE_ROOT / 'v1/src/mammals/data/population_data'

# Slightly expanded study area to capture full training data extent
LAT_MIN, LAT_MAX = 47.408, 50.318   # Case 3 route extent ± 1° buffer
LON_MIN, LON_MAX = -125.360, -122.151
MASK_RES = 350


def _build_water_mask():
    """
    Build a MASK_RES×MASK_RES boolean array where True = water.
    Cached to .watson_mask_cache.npy in mammalMotion/.
    """
    cache = HERE / '.watson_mask_cache.npy'
    if cache.exists():
        return np.load(cache)

    lats = np.linspace(LAT_MIN, LAT_MAX, MASK_RES)
    lons = np.linspace(LON_MIN, LON_MAX, MASK_RES)
    glat, glon = np.meshgrid(lats, lons, indexing='ij')
    water = np.ones((MASK_RES, MASK_RES), dtype=bool)

    if not _HAVE_SHP or not SHP_PATH.exists():
        print("  [warn] Shoreline not found — KDE not masked to water.")
        np.save(cache, water)
        return water

    pts_xy = np.column_stack([glon.ravel(), glat.ravel()])
    land   = np.zeros(len(pts_xy), dtype=bool)
    print(f"  Building {MASK_RES}×{MASK_RES} water mask …", end='', flush=True)
    sf, n = shapefile.Reader(str(SHP_PATH)), 0
    for shp in sf.shapes():
        if len(shp.points) < 3:
            continue
        arr  = np.array(shp.points)
        xmin, ymin = arr.min(axis=0)
        xmax, ymax = arr.max(axis=0)
        if xmax < LON_MIN or xmin > LON_MAX or ymax < LAT_MIN or ymin > LAT_MAX:
            continue
        parts = list(shp.parts) + [len(shp.points)]
        for k in range(len(shp.parts)):
            ring = np.array(shp.points[parts[k]:parts[k + 1]])
            if len(ring) < 3:
                continue
            land |= MplPath(ring).contains_points(pts_xy)
            n    += 1
    water = ~land.reshape(MASK_RES, MASK_RES)
    np.save(cache, water)
    print(f" done ({n} rings).")
    return water


def _draw_coastline(ax):
    """Draw land polygons from MUTE shoreline shapefile."""
    if not _HAVE_SHP or not SHP_PATH.exists():
        return
    sf, patches = shapefile.Reader(str(SHP_PATH)), []
    for shp in sf.shapes():
        if len(shp.points) < 3:
            continue
        arr  = np.array(shp.points)
        xmin, ymin = arr.min(axis=0)
        xmax, ymax = arr.max(axis=0)
        if xmax < LON_MIN or xmin > LON_MAX or ymax < LAT_MIN or ymin > LAT_MAX:
            continue
        end  = shp.parts[1] if len(shp.parts) > 1 else len(shp.points)
        ring = np.array(shp.points[:end])
        patches.append(MplPolygon(ring, closed=True))
    if patches:
        ax.add_collection(PatchCollection(
            patches, facecolor='#d4c9a8', edgecolor='#7a6a4f',
            linewidth=0.4, zorder=2))


def main():
    parser = argparse.ArgumentParser(
        description='MUTE Watson prior SRKW distribution visualiser')
    parser.add_argument('--species', type=int, default=0,
                        help='Species index (default 0 = SRKW)')
    args = parser.parse_args()

    # ── Load KDE ─────────────────────────────────────────────────
    kde_path = KDE_DIR / f'kde_model_species_{args.species}.pickle'
    if not kde_path.exists():
        print(f"KDE model not found: {kde_path}")
        print("Run:  python v1/src/mammals/data/create_population_kde.py")
        sys.exit(1)
    with open(kde_path, 'rb') as f:
        kde = pickle.load(f)
    print(f"Loaded: {kde_path.name}")

    # ── Load training sightings for scatter overlay ───────────────
    data_files = sorted(DATA_DIR.glob('species_*.csv'))
    train_lat = train_lon = None
    if args.species < len(data_files):
        raw       = np.genfromtxt(data_files[args.species],
                                  delimiter=',', skip_header=1)
        train_lat = raw[:, 0]
        train_lon = raw[:, 1]
        print(f"Training sightings: {len(train_lat)} records")

    # ── Build evaluation grid and water mask ──────────────────────
    print("Building water mask …")
    water = _build_water_mask()

    lats = np.linspace(LAT_MIN, LAT_MAX, MASK_RES)
    lons = np.linspace(LON_MIN, LON_MAX, MASK_RES)
    GLAT, GLON = np.meshgrid(lats, lons, indexing='ij')

    # KDE was fitted with (lat_rad, lon_rad) using haversine metric
    X_eval  = np.column_stack([np.radians(GLAT.ravel()),
                               np.radians(GLON.ravel())])
    print("Evaluating KDE on grid …", end='', flush=True)
    log_den = kde.score_samples(X_eval)
    Z       = np.exp(log_den).reshape(MASK_RES, MASK_RES)
    Z       = np.where(water, Z, 0.0)          # mask land to zero
    Z       = Z / Z.max() if Z.max() > 0 else Z  # normalise for display
    print(" done.")

    # ── Plot ─────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_facecolor('#c8dff0')

    cf = ax.contourf(GLON, GLAT, Z, levels=20,
                     cmap='Blues', alpha=0.85, zorder=1)
    plt.colorbar(cf, ax=ax, label='Normalised prior density', pad=0.01)

    _draw_coastline(ax)

    if train_lat is not None:
        ax.scatter(train_lon, train_lat, s=3, c='navy', alpha=0.3,
                   zorder=4, label=f'Training sightings  (n = {len(train_lat)})')
        ax.legend(loc='upper right', fontsize=9, framealpha=0.85)

    # Mark density peak
    idx      = np.unravel_index(np.argmax(Z), Z.shape)
    peak_lat = float(GLAT[idx])
    peak_lon = float(GLON[idx])
    ax.scatter(peak_lon, peak_lat, s=120, marker='*', c='gold',
               edgecolors='darkorange', linewidths=0.8, zorder=5,
               label=f'Prior peak  ({peak_lat:.3f}°N  {abs(peak_lon):.3f}°W)')
    ax.legend(loc='upper right', fontsize=9, framealpha=0.85)

    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xlabel('Longitude (°W)', fontsize=11)
    ax.set_ylabel('Latitude (°N)', fontsize=11)
    ax.set_title(
        f'Watson Prior — SRKW population distribution (species {args.species})\n'
        f'sklearn KDE · haversine metric · bandwidth = 0.002 rad',
        fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.25, zorder=0)

    out = HERE / 'watson_prior.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved → {out}")


if __name__ == '__main__':
    main()
