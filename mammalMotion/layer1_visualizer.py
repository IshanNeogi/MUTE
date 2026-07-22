#!/usr/bin/env python3
"""
Layer 1 trajectory cloud visualiser for MUTE-DSS.

Runs the Lin (2023) Ornstein-Uhlenbeck velocity process N times from a
reported SRKW sighting position and plots the endpoint probability
distribution — showing where the whale could plausibly be after a given
time gap.

Reference:
    T.W. Lin, "Forecasting Southern Resident Killer Whale Movement",
    SFU MSc Thesis, December 2023.
    https://www.sfu.ca/~rjoy/TengWeiMScThesisDec2023.pdf

Usage:
    python layer1_visualizer.py                          # interactive prompts
    python layer1_visualizer.py --time 1.5 --N 1000
    python layer1_visualizer.py --config sighting_config.yaml --time 3.0
    python layer1_visualizer.py --rebuild-mask           # force new land mask
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from scipy.stats import gaussian_kde

try:
    import shapefile
    _HAVE_SHP = True
except ImportError:
    _HAVE_SHP = False
    print("[warn] pyshp not installed — install with: pip install pyshp")

# ─────────────────────────────────────────────────────────────────────
#  Lin (2023) O-U parameters  —  Table 4.1 (fitted to Orca Master data)
# ─────────────────────────────────────────────────────────────────────
ALPHA = 2.48      # mean-reversion rate  [h⁻¹]          (Lin 2023 Table 4.1)
SIGMA = 26.77     # diffusion coefficient [km h⁻³/²]    (Lin 2023 Table 4.1)
MU    = 0.0       # mean velocity [km/h]; zero assumed  (Lin 2023 §3.1.1)
DT    = 0.05      # simulation timestep [h] = 3 min     (Lin 2023 §3.4)

# Stationary-state speed SD: sqrt(σ²/(2α)) ≈ 12 km/h — used when
# no speed is given in the sighting config.
_SPEED_DEFAULT = float(np.sqrt(SIGMA**2 / (2.0 * ALPHA)))

# ─────────────────────────────────────────────────────────────────────
#  Flat-earth helpers  (centred on Salish Sea reference latitude)
# ─────────────────────────────────────────────────────────────────────
LAT_REF        = 48.5          # degrees N
KM_PER_DEG_LAT = 111.32
KM_PER_DEG_LON = 111.32 * np.cos(np.radians(LAT_REF))


def ll_to_km(lat, lon, lat0, lon0):
    """Lat/lon (°) → (x_km, y_km) offset from reference point."""
    return (lon - lon0) * KM_PER_DEG_LON, (lat - lat0) * KM_PER_DEG_LAT


def km_to_ll(x_km, y_km, lat0, lon0):
    """(x_km, y_km) offset → (lat, lon) in degrees."""
    return lat0 + y_km / KM_PER_DEG_LAT, lon0 + x_km / KM_PER_DEG_LON


# ─────────────────────────────────────────────────────────────────────
#  Paths and study area
# ─────────────────────────────────────────────────────────────────────
HERE      = Path(__file__).resolve().parent
MUTE_ROOT = HERE.parent   # mammalMotion/ -> repo root
SHP_PATH  = MUTE_ROOT / 'v1/src/environment/shoreline_data/north_america_shorlines.shp'
MASK_CACHE = HERE / '.land_mask_cache.npy'

LAT_MIN, LAT_MAX = 47.408, 50.318   # Case 3 route extent ± 1° buffer
LON_MIN, LON_MAX = -125.360, -122.151
MASK_RES = 400    # land-mask grid resolution (rows=lat, cols=lon)


# ─────────────────────────────────────────────────────────────────────
#  Land mask
# ─────────────────────────────────────────────────────────────────────
def build_land_mask(force_rebuild=False):
    """
    Build (or load cached) a MASK_RES×MASK_RES boolean array over the
    study area where True = land.

    Uses matplotlib.path.Path.contains_points for vectorised
    point-in-polygon testing against the MUTE shoreline shapefile.
    Result is cached to .land_mask_cache.npy.
    """
    if MASK_CACHE.exists() and not force_rebuild:
        return np.load(MASK_CACHE), None, None

    lats = np.linspace(LAT_MIN, LAT_MAX, MASK_RES)
    lons = np.linspace(LON_MIN, LON_MAX, MASK_RES)
    glat, glon = np.meshgrid(lats, lons, indexing='ij')  # mask[i,j] = (lats[i], lons[j])
    mask = np.zeros((MASK_RES, MASK_RES), dtype=bool)

    if not _HAVE_SHP or not SHP_PATH.exists():
        print("  [warn] Shoreline shapefile not found — coastal avoidance disabled.")
        np.save(MASK_CACHE, mask)
        return mask, glat, glon

    # pts_xy is (lon, lat) as required by MplPath (x=lon, y=lat)
    pts_xy = np.column_stack([glon.ravel(), glat.ravel()])
    flat   = np.zeros(len(pts_xy), dtype=bool)

    print(f"  Building {MASK_RES}×{MASK_RES} land mask from shapefile …", end='', flush=True)
    sf      = shapefile.Reader(str(SHP_PATH))
    n_rings = 0
    for shp in sf.shapes():
        if len(shp.points) < 3:
            continue
        arr  = np.array(shp.points)
        xmin, ymin = arr.min(axis=0)
        xmax, ymax = arr.max(axis=0)
        # Bounding-box pre-filter
        if xmax < LON_MIN or xmin > LON_MAX or ymax < LAT_MIN or ymin > LAT_MAX:
            continue
        parts = list(shp.parts) + [len(shp.points)]
        for k in range(len(shp.parts)):
            ring = np.array(shp.points[parts[k]:parts[k + 1]])
            if len(ring) < 3:
                continue
            flat   |= MplPath(ring).contains_points(pts_xy)
            n_rings += 1

    mask = flat.reshape(MASK_RES, MASK_RES)
    np.save(MASK_CACHE, mask)
    print(f" done ({n_rings} rings used, cached to {MASK_CACHE.name}).")
    return mask, glat, glon


def on_land_vec(lats, lons, mask):
    """
    Vectorised land check.  lats/lons are 1-D arrays shape (N,).
    Returns bool array of the same shape.  Positions outside the
    study area are treated as water.
    """
    if mask is None:
        return np.zeros(len(lats), dtype=bool)
    i = np.clip(
        ((lats - LAT_MIN) / (LAT_MAX - LAT_MIN) * (MASK_RES - 1)).astype(int),
        0, MASK_RES - 1)
    j = np.clip(
        ((lons - LON_MIN) / (LON_MAX - LON_MIN) * (MASK_RES - 1)).astype(int),
        0, MASK_RES - 1)
    return mask[i, j]


# ─────────────────────────────────────────────────────────────────────
#  Cardinal direction → radians
# ─────────────────────────────────────────────────────────────────────
_CARDINAL = {
    'N':  np.pi / 2,        'NE': np.pi / 4,
    'E':  0.0,              'SE': -np.pi / 4,
    'S': -np.pi / 2,        'SW': -3 * np.pi / 4,
    'W':  np.pi,            'NW':  3 * np.pi / 4,
    'NNE': 3*np.pi/8,  'ENE': np.pi/8,
    'ESE':-np.pi/8,    'SSE':-3*np.pi/8,
    'SSW':-5*np.pi/8,  'WSW':-7*np.pi/8,
    'WNW': 7*np.pi/8,  'NNW': 5*np.pi/8,
}


def cardinal_to_rad(s):
    return _CARDINAL.get(s.upper().strip(), 0.0)


def circular_blend(a, b):
    """Element-wise circular mean of two angle arrays (radians)."""
    return np.arctan2(np.sin(a) + np.sin(b), np.cos(a) + np.cos(b))


# ─────────────────────────────────────────────────────────────────────
#  O-U trajectory simulation
# ─────────────────────────────────────────────────────────────────────
def simulate_cloud(lat0, lon0, time_hours, N,
                   vx0=0.0, vy0=0.0,
                   land_mask=None, rng=None):
    """
    Simulate N O-U velocity-process trajectories from (lat0, lon0).

    Implements Lin (2023) §3.1 Euler-Maruyama discretisation (Eq. 3.4)
    with fallback direction blending per §3.2.4 (Eq. 3.11 case 2:
    θ' = circular_mean(θ_mem, θ_OU) when no historical data available).

    Coastal avoidance: Lin (2023) §3.3 — generate 40 candidate destinations
    at radius r around the blocked position, discard those on land, pick the
    water candidate whose direction is closest to the directional memory.

    Parameters
    ----------
    lat0, lon0   : sighting position (°)
    time_hours   : propagation duration (h)
    N            : number of trajectory realisations
    vx0, vy0     : initial velocity components (km/h); 0 = unknown heading
    land_mask    : bool array from build_land_mask(), or None
    rng          : numpy Generator

    Returns
    -------
    endpoints : (N, 2) array of (lat, lon) in degrees
    vx, vy    : (N,) arrays of final velocity components (km/h, east/north positive)
    """
    if rng is None:
        rng = np.random.default_rng()

    n_steps = max(1, round(time_hours / DT))
    phi = 1.0 - ALPHA * DT       # AR(1) autoregression coeff  (Lin 2023 Eq. 3.4)
    eta = SIGMA * np.sqrt(DT)    # noise SD [km/h]              (Lin 2023 Eq. 3.5)

    x_km = np.zeros(N)
    y_km = np.zeros(N)
    vx   = np.full(N, vx0, dtype=float)
    vy   = np.full(N, vy0, dtype=float)

    # Seed a small random kick if initial velocity is zero so arctan2 is stable
    if vx0 == 0.0 and vy0 == 0.0:
        vx = rng.standard_normal(N) * 0.1
        vy = rng.standard_normal(N) * 0.1

    # Directional memory — Lin §3.2.2 (3-step persistence; here approximated
    # as the blended direction from the previous step, updated each step)
    theta_mem = np.arctan2(vy, vx)

    for _ in range(n_steps):
        # ── O-U velocity update  (Lin 2023 Eq. 3.4, µ = 0) ─────────
        noise = rng.standard_normal((N, 2)) * eta
        vx    = phi * vx + noise[:, 0]
        vy    = phi * vy + noise[:, 1]

        # ── Fallback direction blending  (Lin 2023 Eq. 3.11 case 2) ─
        # TODO: replace with spatial Von Mises lookup once Orca Master
        #       direction field is loaded (Lin 2023 Eq. 3.11 case 1).
        theta_ou  = np.arctan2(vy, vx)
        speed     = np.hypot(vx, vy)
        theta_new = circular_blend(theta_mem, theta_ou)
        vx        = speed * np.cos(theta_new)
        vy        = speed * np.sin(theta_new)
        theta_mem = theta_new    # update memory

        # ── Coastal avoidance + position update  (Lin 2023 §3.3) ────────
        new_x = x_km + vx * DT
        new_y = y_km + vy * DT

        if land_mask is not None:
            new_lat, new_lon = km_to_ll(new_x, new_y, lat0, lon0)
            blocked = on_land_vec(new_lat, new_lon, land_mask)

            for i in np.where(blocked)[0]:
                r = np.hypot(vx[i], vy[i]) * DT
                if r < 1e-6:
                    continue

                # Step 1: 40 candidate destinations at radius r (Lin §3.3)
                cand_theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
                cx = x_km[i] + r * np.cos(cand_theta)
                cy = y_km[i] + r * np.sin(cand_theta)
                clat, clon = km_to_ll(cx, cy, lat0, lon0)
                in_water = ~on_land_vec(clat, clon, land_mask)

                # Steps 2-3: pick water candidate closest to directional memory
                if in_water.any():
                    water_theta = cand_theta[in_water]
                    best = np.argmax(np.cos(water_theta - theta_mem[i]))
                    chosen = water_theta[best]
                    spd = np.hypot(vx[i], vy[i])
                    new_x[i] = x_km[i] + spd * DT * np.cos(chosen)
                    new_y[i] = y_km[i] + spd * DT * np.sin(chosen)
                    vx[i]       = spd * np.cos(chosen)
                    vy[i]       = spd * np.sin(chosen)
                    theta_mem[i] = chosen
                else:
                    new_x[i] = x_km[i]   # fully enclosed — stay put
                    new_y[i] = y_km[i]

        x_km, y_km = new_x, new_y

    end_lat, end_lon = km_to_ll(x_km, y_km, lat0, lon0)
    return np.column_stack([end_lat, end_lon]), vx.copy(), vy.copy()


# ─────────────────────────────────────────────────────────────────────
#  KDE mode (P_init)
# ─────────────────────────────────────────────────────────────────────
def find_kde_mode(cloud, plot_lat_min, plot_lat_max,
                  plot_lon_min, plot_lon_max,
                  land_mask=None, grid_res=250):
    """
    Fit scipy gaussian_kde to the endpoint cloud in lat/lon space,
    evaluate on a grid, mask land cells to zero, and return the
    density peak (P_init) along with the full density grid.
    """
    lats = np.linspace(plot_lat_min, plot_lat_max, grid_res)
    lons = np.linspace(plot_lon_min, plot_lon_max, grid_res)
    GLON, GLAT = np.meshgrid(lons, lats)

    kde = gaussian_kde(np.vstack([cloud[:, 0], cloud[:, 1]]))
    Z = kde(np.vstack([GLAT.ravel(), GLON.ravel()])).reshape(grid_res, grid_res)

    if land_mask is not None:
        blocked = on_land_vec(GLAT.ravel(), GLON.ravel(), land_mask)
        Z.ravel()[blocked] = 0.0

    idx      = np.unravel_index(np.argmax(Z), Z.shape)
    mode_lat = float(GLAT[idx])
    mode_lon = float(GLON[idx])
    return mode_lat, mode_lon, Z, GLON, GLAT


# ─────────────────────────────────────────────────────────────────────
#  Coastline drawing
# ─────────────────────────────────────────────────────────────────────
def draw_coastline(ax, lat_min, lat_max, lon_min, lon_max):
    """Overlay land polygons on ax from the MUTE shoreline shapefile."""
    if not _HAVE_SHP or not SHP_PATH.exists():
        return
    sf      = shapefile.Reader(str(SHP_PATH))
    patches = []
    for shp in sf.shapes():
        if len(shp.points) < 3:
            continue
        arr  = np.array(shp.points)
        xmin, ymin = arr.min(axis=0)
        xmax, ymax = arr.max(axis=0)
        if xmax < lon_min or xmin > lon_max or ymax < lat_min or ymin > lat_max:
            continue
        # Outer ring only (first part)
        end  = shp.parts[1] if len(shp.parts) > 1 else len(shp.points)
        ring = np.array(shp.points[:end])
        patches.append(MplPolygon(ring, closed=True))
    if patches:
        col = PatchCollection(patches,
                              facecolor='#d4c9a8', edgecolor='#7a6a4f',
                              linewidth=0.4, zorder=2)
        ax.add_collection(col)


# ─────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='MUTE Layer-1 SRKW trajectory cloud visualiser')
    parser.add_argument('--config', default=str(HERE / 'sighting_config.yaml'),
                        help='YAML sighting config (default: sighting_config.yaml)')
    parser.add_argument('--time',   type=float, default=None,
                        help='Time gap since sighting [hours]')
    parser.add_argument('--N',      type=int,   default=1000,
                        help='Number of trajectory realisations (default 1000)')
    parser.add_argument('--rebuild-mask', action='store_true',
                        help='Force rebuild of cached land mask')
    args = parser.parse_args()

    # ── Load sighting ────────────────────────────────────────────
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"Config not found: {cfg_path}")
        sys.exit(1)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    s    = cfg.get('sighting', cfg)
    lat0 = float(s['lat'])
    lon0 = float(s['lon'])
    desc = s.get('description', f'{lat0:.3f}°N  {abs(lon0):.3f}°W')

    # ── Time input ───────────────────────────────────────────────
    if args.time is not None:
        time_h = args.time
    else:
        raw = input("  Time gap since sighting [hours, e.g. 1.5]: ").strip()
        try:
            time_h = float(raw)
        except ValueError:
            print("  Invalid input — defaulting to 1.5 h.")
            time_h = 1.5
    time_h = max(DT, float(time_h))
    N      = max(10, int(args.N))

    print(f"\n  Sighting : {desc}")
    print(f"  Position : {lat0:.4f}°N  {abs(lon0):.4f}°W")
    print(f"  Time gap : {time_h:.2f} h  ({round(time_h/DT)} steps × {DT*60:.0f} min)")
    print(f"  Runs     : {N}")

    # ── Initial velocity from sighting direction ─────────────────
    direction = s.get('direction')
    speed_kmh = s.get('speed_kmh')
    if direction and str(direction).strip().upper() not in ('NULL', 'NONE', ''):
        theta0    = cardinal_to_rad(str(direction))
        v0        = float(speed_kmh) if speed_kmh else _SPEED_DEFAULT
        vx0, vy0  = v0 * np.cos(theta0), v0 * np.sin(theta0)
        print(f"  Direction: {direction}  speed: {v0:.1f} km/h")
    else:
        vx0, vy0 = 0.0, 0.0
        print(f"  Direction: unknown — using random initial kicks")

    # ── Land mask ────────────────────────────────────────────────
    print("\n  Preparing land mask …")
    land_mask, _, _ = build_land_mask(force_rebuild=args.rebuild_mask)

    # ── Simulate ─────────────────────────────────────────────────
    print(f"  Running {N} trajectory realisations …", end='', flush=True)
    t0    = datetime.now()
    rng   = np.random.default_rng(seed=42)
    cloud, end_vx, end_vy = simulate_cloud(lat0, lon0, time_h, N,
                                           vx0=vx0, vy0=vy0,
                                           land_mask=land_mask, rng=rng)
    elapsed = (datetime.now() - t0).total_seconds()
    print(f" done ({elapsed:.1f} s).")

    # ── KDE and mode ─────────────────────────────────────────────
    all_lats = np.append(cloud[:, 0], lat0)
    all_lons = np.append(cloud[:, 1], lon0)
    lat_pad  = max(0.15, (all_lats.max() - all_lats.min()) * 0.15)
    lon_pad  = max(0.15, (all_lons.max() - all_lons.min()) * 0.15)
    pLmin = max(LAT_MIN, all_lats.min() - lat_pad)
    pLmax = min(LAT_MAX, all_lats.max() + lat_pad)
    pOmin = max(LON_MIN, all_lons.min() - lon_pad)
    pOmax = min(LON_MAX, all_lons.max() + lon_pad)

    print("  Fitting 2-D KDE …", end='', flush=True)
    mode_lat, mode_lon, Z, GLON, GLAT = find_kde_mode(
        cloud, pLmin, pLmax, pOmin, pOmax, land_mask=land_mask)
    print(f" done.  P_init = {mode_lat:.4f}°N  {abs(mode_lon):.4f}°W")

    # ── Plot ─────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_facecolor('#c8dff0')

    # Density heatmap
    cf = ax.contourf(GLON, GLAT, Z, levels=20,
                     cmap='YlOrRd', alpha=0.72, zorder=1)
    plt.colorbar(cf, ax=ax, label='Endpoint density (KDE)', pad=0.01)

    # Coastline
    draw_coastline(ax, pLmin, pLmax, pOmin, pOmax)

    # Endpoint scatter (subsample for readability)
    n_show = min(300, N)
    idx_show = rng.choice(N, n_show, replace=False)
    ax.scatter(cloud[idx_show, 1], cloud[idx_show, 0],
               s=5, c='steelblue', alpha=0.35, zorder=3,
               label=f'Endpoints (N={N}, {n_show} shown)')

    # Sighting origin
    ax.scatter(lon0, lat0, s=180, marker='*', c='red',
               edgecolors='darkred', linewidths=0.8, zorder=6,
               label='Sighting position')

    # P_init
    ax.scatter(mode_lon, mode_lat, s=130, marker='D', c='gold',
               edgecolors='darkorange', linewidths=1.0, zorder=6,
               label=f'P_init  ({mode_lat:.3f}°N  {abs(mode_lon):.3f}°W)')

    ax.set_xlim(pOmin, pOmax)
    ax.set_ylim(pLmin, pLmax)
    ax.set_xlabel('Longitude (°W)', fontsize=11)
    ax.set_ylabel('Latitude (°N)', fontsize=11)
    ax.legend(loc='upper right', fontsize=9, framealpha=0.85)
    ax.grid(True, linestyle='--', alpha=0.25, zorder=0)

    spread_ns = cloud[:, 0].std() * KM_PER_DEG_LAT
    spread_ew = cloud[:, 1].std() * KM_PER_DEG_LON
    ax.set_title(
        f'Layer 1 — SRKW endpoint cloud\n'
        f'{desc}  |  Δt = {time_h:.1f} h  |  N = {N}  '
        f'|  α = {ALPHA} h⁻¹   σ = {SIGMA} km h⁻³/²  (Lin 2023)',
        fontsize=10)
    ax.annotate(
        f'Cloud spread:  ±{spread_ns:.1f} km N–S   ±{spread_ew:.1f} km E–W',
        xy=(0.02, 0.03), xycoords='axes fraction', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.75))

    out = HERE / f'layer1_cloud_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Saved → {out}")

    # ── Layer 2 config output ─────────────────────────────────────
    mean_vx = float(np.mean(end_vx))
    mean_vy = float(np.mean(end_vy))
    speed   = float(np.hypot(mean_vx, mean_vy))
    heading = float(np.degrees(np.arctan2(mean_vx, mean_vy)) % 360)
    stale   = time_h > 5.0

    layer2_cfg = {
        'layer1_meta': {
            'generated_at': datetime.now().isoformat(timespec='seconds'),
            'sighting_lat': lat0,
            'sighting_lon': lon0,
            'sighting_direction': str(s.get('direction') or 'unknown'),
            'staleness_hours': round(time_h, 3),
            'n_trajectories': N,
            'stale': stale,
        },
        'p_init': {
            'lat': round(mode_lat, 6),
            'lon': round(mode_lon, 6),
            'vx_kmh': round(mean_vx, 4),   # east positive
            'vy_kmh': round(mean_vy, 4),   # north positive
            'speed_kmh': round(speed, 4),
            'heading_deg': round(heading, 2),  # clockwise from north
        },
    }

    l2_path = HERE / 'layer2_input.yaml'
    with open(l2_path, 'w') as f:
        f.write('# Layer 2 input — generated by layer1_visualizer.py\n')
        f.write(f'# Created: {layer2_cfg["layer1_meta"]["generated_at"]}\n')
        if stale:
            f.write('# WARNING: staleness > 5 h — consider falling back to Watson prior\n')
        f.write('\n')
        yaml.dump(layer2_cfg, f, default_flow_style=False, sort_keys=False)
    print(f"  Saved → {l2_path}")


if __name__ == '__main__':
    main()
