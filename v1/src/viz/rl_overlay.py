"""Compute RBF-based received-level grids for the map overlay."""
import numpy as np

GRID_N = 32        # grid dimension before circular mask; ~800 points survive
GRID_RADIUS = 0.15 # degrees (~16.7 km in latitude)


def load_rbf_model(src_dir):
    """Load the single-frequency RBF model. Returns model callable or None."""
    model_path = (src_dir / 'noise_propagation_model' / 'noise_propagation_model'
                  / 'models' / 'RBF' / 'model_single_freq')
    try:
        from noise_propagation_model.models.RBF.utils2 import RBFInterpolatorCustom
        model = RBFInterpolatorCustom.import_model(str(model_path))
        return model
    except Exception as e:
        print(f"[rl_overlay] RBF model unavailable ({e}). RL overlay disabled.")
        return None


def compute_rl_grid(ship_lat, ship_lon, broadband_spl_db, model,
                    grid_n=GRID_N, radius=GRID_RADIUS):
    """
    Return (lats, lons, rl_values) flat arrays for a grid centred on the ship.
    rl_values are clipped to [0, broadband_spl_db].
    """
    lat_range = np.linspace(ship_lat - radius, ship_lat + radius, grid_n)
    lon_range = np.linspace(ship_lon - radius, ship_lon + radius, grid_n)
    grid_lat, grid_lon = np.meshgrid(lat_range, lon_range)
    grid_lat = grid_lat.flatten()
    grid_lon = grid_lon.flatten()

    # Circular mask — account for lon compression at this latitude
    lon_scale = np.cos(np.radians(ship_lat))
    dist = np.sqrt((grid_lat - ship_lat) ** 2 + ((grid_lon - ship_lon) * lon_scale) ** 2)
    mask = dist <= radius
    grid_lat = grid_lat[mask]
    grid_lon = grid_lon[mask]

    n = len(grid_lat)
    model_input = np.column_stack([
        np.full(n, ship_lat),
        np.full(n, ship_lon),
        grid_lat,
        grid_lon,
    ])
    tl = model(model_input).flatten()
    rl = broadband_spl_db - tl
    rl = np.clip(rl, 0, broadband_spl_db)
    return grid_lat.tolist(), grid_lon.tolist(), rl.tolist()


def compute_tl_grid(ship_lat, ship_lon, model, grid_n=GRID_N, radius=GRID_RADIUS):
    """Return (lats, lons, tl_values) without source SPL — raw transmission loss."""
    lat_range = np.linspace(ship_lat - radius, ship_lat + radius, grid_n)
    lon_range = np.linspace(ship_lon - radius, ship_lon + radius, grid_n)
    grid_lat, grid_lon = np.meshgrid(lat_range, lon_range)
    grid_lat = grid_lat.flatten()
    grid_lon = grid_lon.flatten()

    lon_scale = np.cos(np.radians(ship_lat))
    dist = np.sqrt((grid_lat - ship_lat) ** 2 + ((grid_lon - ship_lon) * lon_scale) ** 2)
    mask = dist <= radius
    grid_lat = grid_lat[mask]
    grid_lon = grid_lon[mask]

    n = len(grid_lat)
    model_input = np.column_stack([
        np.full(n, ship_lat),
        np.full(n, ship_lon),
        grid_lat,
        grid_lon,
    ])
    tl = model(model_input).flatten()
    return grid_lat.tolist(), grid_lon.tolist(), tl.tolist()


def compute_all_tl_frames(ship_track, model, frame_times):
    """Pre-compute TL-only grids for every frame (no source SPL required)."""
    frames = []
    ship_track = ship_track.copy().set_index('time_min')
    for t in frame_times:
        avail = ship_track[ship_track.index <= t]
        if avail.empty:
            frames.append(None)
            continue
        row = avail.iloc[-1]
        try:
            lats, lons, vals = compute_tl_grid(row['latitude'], row['longitude'], model)
            frames.append((lats, lons, vals))
        except Exception as e:
            print(f"[rl_overlay] TL frame t={t} failed: {e}")
            frames.append(None)
    return frames


def compute_all_frames(ship_track, source_spl_bb, model, frame_times):
    """
    Pre-compute RL grids for every frame time.
    Returns list of (lats, lons, values) or None per frame.
    """
    frames = []
    ship_track = ship_track.copy().set_index('time_min')

    for t in frame_times:
        # Find nearest ship position at or before t
        avail = ship_track[ship_track.index <= t]
        if avail.empty:
            frames.append(None)
            continue
        row = avail.iloc[-1]
        # Find source SPL at this time
        spl = source_spl_bb.get(t, source_spl_bb.get(int(t), 0.0))
        if spl <= 0:
            frames.append(None)
            continue
        try:
            lats, lons, vals = compute_rl_grid(
                row['latitude'], row['longitude'], spl, model)
            frames.append((lats, lons, vals))
        except Exception as e:
            print(f"[rl_overlay] Frame t={t} failed: {e}")
            frames.append(None)
    return frames
