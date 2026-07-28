#!/usr/bin/env python3
"""
MUTE Post-Run Visualiser
Generates a self-contained interactive HTML dashboard from a Runs/ directory.

Usage:
    python3 generate_viz.py <run_directory> [output_html]
"""
import sys
import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
import yaml

# ---------------------------------------------------------------------------
# Local modules
# ---------------------------------------------------------------------------
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))
from data_loader import load_run, validate_run, build_broadband_series
from rl_overlay import load_rbf_model, compute_all_frames, compute_all_tl_frames

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ANIM_STEP = 5           # minutes between animation frames

def _load_pilotage_rates():
    try:
        vcfg_path = script_dir.parent.parent / 'config' / 'voyage_config.yaml'
        with open(vcfg_path) as f:
            vcfg = yaml.safe_load(f)
        p = vcfg.get('pilotage', {})
        return float(p.get('time_rate_per_day', 10000.0)), float(p.get('distance_rate_per_nm', 50.0))
    except Exception:
        return 10000.0, 50.0

PILOTAGE_TIME_RATE, PILOTAGE_DIST_RATE = _load_pilotage_rates()

MAMMAL_COLORS = [
    '#2ECC71',  # green
    '#E67E22',  # orange
    '#9B59B6',  # purple
    '#E74C3C',  # red
    '#1ABC9C',  # teal
    '#F39C12',  # amber
]
SHIP_COLOR = '#4CC9F0'

SPECIES_DISPLAY = {
    0: ('SRKW', 'Southern Resident Killer Whale'),
}


def display_name(mammal_key: str) -> str:
    """Convert internal key 'm0_1' → 'SRKW_1'."""
    import re
    m = re.match(r'm(\d+)_(\d+)', mammal_key)
    if m:
        species_id, idx = int(m.group(1)), m.group(2)
        prefix = SPECIES_DISPLAY.get(species_id, (f'sp{species_id}',))[0]
        return f'{prefix}_{idx}'
    return mammal_key


def species_label(mammal_key: str) -> str:
    """Return full species name for a mammal key, e.g. 'Southern Resident Killer Whale'."""
    import re
    m = re.match(r'm(\d+)_', mammal_key)
    if m:
        species_id = int(m.group(1))
        return SPECIES_DISPLAY.get(species_id, (mammal_key, mammal_key))[1]
    return mammal_key


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_src_dir():
    """RBF/noise_propagation_model imports always resolve against v1's tree —
    the model files are symlinked identically between v1/src/ and v2/src/, so
    it doesn't matter which pipeline (v1 or v2) produced the run being
    visualised (see exec/Start_viz.sh's sourcing comment)."""
    repo_root = script_dir.parent.parent
    src_dir = repo_root / 'v1' / 'src'
    if not src_dir.exists():
        raise FileNotFoundError(f'{src_dir} not found')
    return src_dir


def safe_val(v, ndigits=6):
    """Return rounded float or None (JSON null) for NaN/missing values."""
    try:
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else round(f, ndigits)
    except (TypeError, ValueError):
        return None


def build_frame_times(ship_track: pd.DataFrame) -> list:
    """Cover the whole recorded voyage — ship_track.csv is the ground truth of what
    actually happened (it's written until the ship really reaches its destination),
    so there's no reason to clip animation frames to the *planned* ETA."""
    t_max = int(ship_track['time_min'].max())
    return list(range(0, t_max + 1, ANIM_STEP))


def interpolate_at(df: pd.DataFrame, t: float, time_col='time_min'):
    """
    Return a row of df at time t, linearly interpolating numeric columns between
    the two bracketing real samples (so animation stays smooth even though frames
    are spaced further apart than the underlying per-minute data). Boolean columns
    (e.g. 'present') use step behaviour — a flag can't be "half true".
    """
    times = df[time_col].values
    idx_after = np.searchsorted(times, t, side='right')
    if idx_after == 0:
        return df.iloc[0]
    if idx_after >= len(df):
        return df.iloc[-1]

    row_before = df.iloc[idx_after - 1]
    row_after = df.iloc[idx_after]
    t0, t1 = row_before[time_col], row_after[time_col]
    frac = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)

    result = row_before.copy()
    for col in df.columns:
        if col == time_col or df[col].dtype == bool:
            continue
        v0, v1 = row_before[col], row_after[col]
        if pd.api.types.is_numeric_dtype(df[col]) and pd.notna(v0) and pd.notna(v1):
            result[col] = v0 + frac * (v1 - v0)
    return result


def cumulative_distance_nm(ship_track: pd.DataFrame) -> pd.Series:
    """Return cumulative distance in NM at each row in ship_track."""
    from pyproj import Geod
    geo = Geod(ellps='WGS84')
    lats = ship_track['latitude'].values
    lons = ship_track['longitude'].values
    cum = [0.0]
    for i in range(1, len(lats)):
        _, _, d = geo.inv(lons[i-1], lats[i-1], lons[i], lats[i])
        cum.append(cum[-1] + d * 0.000539957)
    return pd.Series(cum, index=ship_track.index)


def pilotage_cost_at(dist_nm: float, elapsed_min: float) -> float:
    return PILOTAGE_DIST_RATE * dist_nm + PILOTAGE_TIME_RATE * (elapsed_min / (60.0 * 24.0))


# ---------------------------------------------------------------------------
# Build animation data
# ---------------------------------------------------------------------------

def build_animation_data(data, rl_frames, frame_times):
    """
    Returns a dict with all per-frame data needed by the HTML:
      ship_lat, ship_lon, ship_speed, pilotage_cost
      mammals: {name: {lat, lon, bb_rl}}
      rl_grids: [{lats, lons, vals}] or null per frame
    """
    ship_track = data['ship_track'].copy()
    cum_dist = cumulative_distance_nm(ship_track)
    ship_track['cum_dist_nm'] = cum_dist.values

    ship_lats, ship_lons, ship_speeds, costs = [], [], [], []
    for t in frame_times:
        row = interpolate_at(ship_track, t)
        ship_lats.append(round(float(row['latitude']), 6))
        ship_lons.append(round(float(row['longitude']), 6))
        ship_speeds.append(round(float(row.get('speed_knots', 0)), 2))
        costs.append(round(pilotage_cost_at(float(row['cum_dist_nm']), t), 2))

    mammal_data = {}
    for name, df in data['mammals'].items():
        bb_rl = build_broadband_series(df)
        df = df.copy()
        df['bb_rl'] = bb_rl.values
        has_pos = bool('latitude' in df.columns and df['latitude'].notna().any())
        has_present = 'present' in df.columns
        m_lats, m_lons, m_rls, m_present = [], [], [], []
        for t in frame_times:
            row = interpolate_at(df, t)
            visible = bool(row.get('present', True)) if has_present else True
            m_lats.append(safe_val(row.get('latitude'), 6) if (has_pos and visible) else None)
            m_lons.append(safe_val(row.get('longitude'), 6) if (has_pos and visible) else None)
            m_rls.append(round(float(row.get('bb_rl', 0)), 2))
            m_present.append(visible)
        mammal_data[name] = {
            'lat': m_lats, 'lon': m_lons, 'bb_rl': m_rls,
            'has_pos': has_pos, 'present': m_present,
        }

    rl_json = []
    for fr in (rl_frames or [None] * len(frame_times)):
        if fr is None:
            rl_json.append(None)
        else:
            lats, lons, vals = fr
            rl_json.append({
                'lat': [round(v, 5) for v in lats],
                'lon': [round(v, 5) for v in lons],
                'z':   [round(v, 1) for v in vals],
            })

    return {
        'times': frame_times,
        'ship_lat': ship_lats,
        'ship_lon': ship_lons,
        'ship_speed': ship_speeds,
        'pilotage_cost': costs,
        'mammals': mammal_data,
        'rl_grids': rl_json,
    }


# ---------------------------------------------------------------------------
# Build static chart data (JSON for Plotly)
# ---------------------------------------------------------------------------

def build_spl_chart_json(source_spl: pd.DataFrame) -> str:
    bb = build_broadband_series(source_spl)
    times = source_spl['time_min'].tolist() if 'time_min' in source_spl.columns else list(range(len(bb)))
    trace = {
        'type': 'scatter',
        'x': times,
        'y': [round(v, 2) for v in bb.tolist()],
        'mode': 'lines',
        'line': {'color': SHIP_COLOR, 'width': 2},
        'name': 'Source SPL',
        'hovertemplate': 't=%{x} min<br>SPL=%{y:.1f} dB<extra></extra>',
    }
    layout = {
        'paper_bgcolor': '#16213e',
        'plot_bgcolor': '#0f3460',
        'font': {'color': '#eaeaea', 'size': 11},
        'margin': {'l': 45, 'r': 10, 't': 30, 'b': 35},
        'title': {'text': 'Source SPL (Broadband)', 'font': {'size': 12, 'color': '#4CC9F0'}},
        'xaxis': {'title': 'Time (min)', 'color': '#888', 'gridcolor': '#1a1a2e'},
        'yaxis': {'title': 'dB re 1μPa', 'color': '#888', 'gridcolor': '#1a1a2e'},
        'shapes': [{
            'type': 'line', 'x0': 0, 'x1': 0, 'y0': 0, 'y1': 1,
            'yref': 'paper', 'line': {'color': '#F39C12', 'width': 2, 'dash': 'dot'},
        }],
        'showlegend': False,
    }
    return json.dumps({'data': [trace], 'layout': layout})


def build_spl_unavailable_json() -> str:
    """Empty chart shown when source_noise_spl.csv is missing."""
    layout = {
        'paper_bgcolor': '#16213e',
        'plot_bgcolor': '#0f3460',
        'font': {'color': '#eaeaea', 'size': 11},
        'margin': {'l': 45, 'r': 10, 't': 30, 'b': 35},
        'title': {'text': 'Source SPL — not available', 'font': {'size': 12, 'color': '#888'}},
        'xaxis': {'color': '#888', 'gridcolor': '#1a1a2e'},
        'yaxis': {'color': '#888', 'gridcolor': '#1a1a2e'},
        'annotations': [{
            'text': 'source_noise_spl.csv not found',
            'xref': 'paper', 'yref': 'paper',
            'x': 0.5, 'y': 0.5,
            'showarrow': False,
            'font': {'color': '#555', 'size': 12},
        }],
        'showlegend': False,
    }
    return json.dumps({'data': [], 'layout': layout})


def build_rl_chart_json(mammals: dict) -> str:
    traces = []
    for i, (name, df) in enumerate(mammals.items()):
        bb = build_broadband_series(df)
        times = df['time_min'].tolist() if 'time_min' in df.columns else list(range(len(bb)))
        color = MAMMAL_COLORS[i % len(MAMMAL_COLORS)]
        traces.append({
            'type': 'scatter',
            'x': times,
            'y': [round(v, 2) for v in bb.tolist()],
            'mode': 'lines',
            'line': {'color': color, 'width': 1.5},
            'name': display_name(name),
            'hovertemplate': f'{display_name(name)}<br>t=%{{x}} min<br>RL=%{{y:.1f}} dB<extra></extra>',
        })
    layout = {
        'paper_bgcolor': '#16213e',
        'plot_bgcolor': '#0f3460',
        'font': {'color': '#eaeaea', 'size': 11},
        'margin': {'l': 45, 'r': 10, 't': 30, 'b': 35},
        'title': {'text': 'Received Level (Broadband)', 'font': {'size': 12, 'color': '#4CC9F0'}},
        'xaxis': {'title': 'Time (min)', 'color': '#888', 'gridcolor': '#1a1a2e'},
        'yaxis': {'title': 'dB re 1μPa', 'color': '#888', 'gridcolor': '#1a1a2e'},
        'shapes': [{
            'type': 'line', 'x0': 0, 'x1': 0, 'y0': 0, 'y1': 1,
            'yref': 'paper', 'line': {'color': '#F39C12', 'width': 2, 'dash': 'dot'},
        }],
        'legend': {'bgcolor': 'rgba(0,0,0,0)', 'font': {'size': 10}},
    }
    return json.dumps({'data': traces, 'layout': layout})


# ---------------------------------------------------------------------------
# Build map figure JSON
# ---------------------------------------------------------------------------

def _waypoint_times(waypoints: pd.DataFrame, speeds: pd.DataFrame) -> list:
    """Compute cumulative time (minutes) at each waypoint from distance / speed."""
    from pyproj import Geod
    geod = Geod(ellps='WGS84')
    lats = waypoints['latitude'].values
    lons = waypoints['longitude'].values
    spd  = speeds['speed_knots'].values
    n = min(len(lats), len(spd))
    times = [0.0]
    for i in range(1, n):
        _, _, dist_m = geod.inv(lons[i-1], lats[i-1], lons[i], lats[i])
        dt_min = (dist_m / 1852.0) / max(spd[i-1], 0.1) * 60.0
        times.append(times[-1] + dt_min)
    return times


def build_speed_chart_json(ship_track: pd.DataFrame,
                           original_speeds: pd.DataFrame = None,
                           optimized_speeds: pd.DataFrame = None,
                           original_waypoints: pd.DataFrame = None,
                           optimized_waypoints: pd.DataFrame = None,
                           eta_minutes: float = None) -> str:
    times = ship_track['time_min'].tolist()
    speeds = ship_track['speed_knots'].fillna(0).tolist()

    # Determine if this was an optimized run (profiles differ)
    is_optimized = (
        original_speeds is not None
        and optimized_speeds is not None
        and not original_speeds['speed_knots'].round(4).equals(
            optimized_speeds['speed_knots'].round(4))
    )

    actual_label = 'Optimized' if is_optimized else 'Actual'
    traces = [{
        'type': 'scatter',
        'x': times,
        'y': [round(v, 2) for v in speeds],
        'mode': 'lines',
        'line': {'color': SHIP_COLOR, 'width': 2},
        'name': actual_label,
        'hovertemplate': 't=%{x} min<br>%{y:.1f} kn<extra></extra>',
    }]

    if is_optimized:
        if original_waypoints is not None:
            orig_times = _waypoint_times(original_waypoints, original_speeds)
        else:
            orig_times = np.linspace(0, eta_minutes or 0, len(original_speeds)).tolist()

        traces.append({
            'type': 'scatter',
            'x': [round(t, 1) for t in orig_times],
            'y': original_speeds['speed_knots'].round(2).tolist(),
            'mode': 'lines',
            'line': {'color': '#888888', 'width': 1.5, 'dash': 'dot'},
            'name': 'Baseline',
            'hovertemplate': 't=%{x:.0f} min<br>%{y:.1f} kn (baseline)<extra></extra>',
        })

    layout = {
        'paper_bgcolor': '#16213e',
        'plot_bgcolor': '#0f3460',
        'font': {'color': '#eaeaea', 'size': 11},
        'margin': {'l': 45, 'r': 10, 't': 30, 'b': 35},
        'title': {'text': 'Ship Speed', 'font': {'size': 12, 'color': '#4CC9F0'}},
        'xaxis': {'title': 'Time (min)', 'color': '#888', 'gridcolor': '#1a1a2e'},
        'yaxis': {'title': 'Knots', 'color': '#888', 'gridcolor': '#1a1a2e'},
        'shapes': [{'type': 'line', 'x0': 0, 'x1': 0, 'y0': 0, 'y1': 1,
                    'yref': 'paper', 'line': {'color': '#F39C12', 'width': 2, 'dash': 'dot'}}],
        'showlegend': is_optimized,
        'legend': {'font': {'size': 10}, 'bgcolor': 'rgba(0,0,0,0)',
                   'x': 1, 'xanchor': 'right', 'y': 1},
    }
    return json.dumps({'data': traces, 'layout': layout})


def _is_path_optimized(data) -> bool:
    """Return True if OMPL produced a route that differs from the baseline."""
    orig = data.get('original_waypoints')
    opt  = data.get('optimized_waypoints')
    if orig is None or opt is None:
        return False
    if len(orig) != len(opt):
        return True
    try:
        orig_lat = orig['latitude'].values.round(4)
        orig_lon = orig['longitude'].values.round(4)
        opt_lat  = opt['latitude'].values.round(4)
        opt_lon  = opt['longitude'].values.round(4)
        return not (np.allclose(orig_lat, opt_lat, atol=1e-4) and
                    np.allclose(orig_lon, opt_lon, atol=1e-4))
    except Exception:
        return False


def build_map_figure_json(data, anim_data, has_rl, overlay_label='RL (dB)'):
    ship_track = data['ship_track']
    mammals = data['mammals']
    frame_times = anim_data['times']

    # Compute map center and zoom
    all_lats = list(ship_track['latitude'])
    all_lons = list(ship_track['longitude'])
    for df in mammals.values():
        if 'latitude' in df.columns:
            all_lats.extend(df['latitude'].dropna().tolist())
            all_lons.extend(df['longitude'].dropna().tolist())
    center_lat = (min(all_lats) + max(all_lats)) / 2
    center_lon = (min(all_lons) + max(all_lons)) / 2
    span = max(max(all_lats) - min(all_lats), max(all_lons) - min(all_lons))
    zoom = max(5, min(12, round(8.5 - math.log2(span + 0.01), 1)))

    traces = []

    # 0: Ship full route (static line)
    traces.append({
        'type': 'scattermapbox',
        'lat': ship_track['latitude'].tolist(),
        'lon': ship_track['longitude'].tolist(),
        'mode': 'lines',
        'line': {'color': SHIP_COLOR, 'width': 2.5},
        'name': 'Ship Route',
        'hoverinfo': 'skip',
    })

    # 1: Ship current position (animated) — large circle, clearly distinct from mammals
    traces.append({
        'type': 'scattermapbox',
        'lat': [anim_data['ship_lat'][0]],
        'lon': [anim_data['ship_lon'][0]],
        'mode': 'markers+text',
        'marker': {'size': 22, 'color': SHIP_COLOR, 'opacity': 1.0},
        'text': ['Ship'],
        'textposition': 'top right',
        'textfont': {'color': SHIP_COLOR, 'size': 11},
        'name': 'Ship',
        'hovertemplate': 'Ship<br>%{lat:.4f}°N %{lon:.4f}°E<extra></extra>',
    })

    # 2…2+2n−1: Mammal routes (even) + position markers (odd) — always 2 per mammal
    for i, (name, df) in enumerate(mammals.items()):
        color = MAMMAL_COLORS[i % len(MAMMAL_COLORS)]
        m_anim = anim_data['mammals'][name]
        has_pos = m_anim.get('has_pos', False)

        # Route trace — only show positions where mammal is present
        if has_pos and 'latitude' in df.columns:
            if 'present' in df.columns:
                route_df = df[df['present'].astype(bool)]
            else:
                route_df = df
            traces.append({
                'type': 'scattermapbox',
                'lat': route_df['latitude'].dropna().tolist(),
                'lon': route_df['longitude'].dropna().tolist(),
                'mode': 'lines',
                'line': {'color': color, 'width': 1.5},
                'name': f'{display_name(name)} route',
                'hoverinfo': 'skip',
            })
        else:
            traces.append({
                'type': 'scattermapbox', 'lat': [], 'lon': [],
                'mode': 'lines', 'line': {'color': color},
                'name': f'{display_name(name)} route',
                'showlegend': False,
            })

        # Position marker trace (always present; empty if no coords)
        dname = display_name(name)
        init_lat = m_anim['lat'][0] if has_pos else None
        init_lon = m_anim['lon'][0] if has_pos else None
        traces.append({
            'type': 'scattermapbox',
            'lat': [init_lat] if init_lat is not None else [],
            'lon': [init_lon] if init_lon is not None else [],
            'mode': 'markers+text',
            'marker': {'size': 14, 'color': color, 'allowoverlap': True},
            'text': [dname] if init_lat is not None else [],
            'textposition': 'top right',
            'textfont': {'color': color, 'size': 10},
            'name': dname,
            'hovertemplate': f'{dname}<br>%{{lat:.4f}}°N %{{lon:.4f}}°E<extra></extra>',
        })

    n_mammals = len(mammals)

    # 2+2n: Start / end markers (static)
    start = ship_track.iloc[0]
    end = ship_track.iloc[-1]
    traces.append({
        'type': 'scattermapbox',
        'lat': [float(start['latitude']), float(end['latitude'])],
        'lon': [float(start['longitude']), float(end['longitude'])],
        'mode': 'markers+text',
        'marker': {'size': 13, 'color': ['#27AE60', '#E74C3C']},
        'text': ['START', 'END'],
        'textposition': ['top right', 'top right'],
        'textfont': {'color': '#eaeaea', 'size': 9},
        'name': 'Start/End',
        'hovertemplate': '%{text}<br>%{lat:.4f}°N %{lon:.4f}°E<extra></extra>',
    })

    # 3+2n: RL overlay — Scattermapbox grid with per-point coloring (not Densitymapbox)
    first_rl = next((f for f in anim_data['rl_grids'] if f is not None), None)
    rl_trace_idx = None
    if has_rl and first_rl:
        rl_trace_idx = len(traces)
        traces.append({
            'type': 'scattermapbox',
            'lat': first_rl['lat'],
            'lon': first_rl['lon'],
            'mode': 'markers',
            'marker': {
                'size': 11,
                'color': first_rl['z'],
                'colorscale': [[0, '#1a9641'], [0.33, '#a6d96a'],
                               [0.66, '#fdae61'], [1, '#d7191c']],
                'cmin': 60, 'cmax': 130,
                'opacity': 0.40,
                'showscale': True,
                'colorbar': {
                    'title': {'text': overlay_label, 'font': {'color': '#eaeaea', 'size': 10}},
                    'tickfont': {'color': '#eaeaea', 'size': 9},
                    'len': 0.45, 'y': 0.5,
                    'bgcolor': 'rgba(22,33,62,0.8)',
                },
            },
            'hoverinfo': 'skip',
            'name': 'RL Overlay',
            'visible': False,
        })

    # ---- Animation frames ----
    ship_pos_idx = 1
    frames = []
    for fi, t in enumerate(frame_times):
        frame_traces = []
        frame_trace_indices = []

        # Ship position
        frame_traces.append({
            'type': 'scattermapbox',
            'lat': [anim_data['ship_lat'][fi]],
            'lon': [anim_data['ship_lon'][fi]],
        })
        frame_trace_indices.append(ship_pos_idx)

        # Mammal positions (position trace = trace at 2 + 2*mi + 1)
        for mi, name in enumerate(mammals.keys()):
            m_anim = anim_data['mammals'][name]
            pos_idx = 2 + 2 * mi + 1
            lat_v = m_anim['lat'][fi]
            lon_v = m_anim['lon'][fi]
            frame_traces.append({
                'type': 'scattermapbox',
                'lat': [lat_v] if lat_v is not None else [],
                'lon': [lon_v] if lon_v is not None else [],
            })
            frame_trace_indices.append(pos_idx)

        # RL overlay grid
        if rl_trace_idx is not None:
            rl = anim_data['rl_grids'][fi]
            if rl is not None:
                frame_traces.append({
                    'type': 'scattermapbox',
                    'lat': rl['lat'], 'lon': rl['lon'],
                    'marker': {'color': rl['z']},
                })
            else:
                frame_traces.append({
                    'type': 'scattermapbox',
                    'lat': [], 'lon': [], 'marker': {'color': []},
                })
            frame_trace_indices.append(rl_trace_idx)

        frames.append({
            'name': str(t),
            'data': frame_traces,
            'traces': frame_trace_indices,
        })

    layout = {
        'mapbox': {
            'style': 'carto-darkmatter',
            'center': {'lat': center_lat, 'lon': center_lon},
            'zoom': zoom,
        },
        'paper_bgcolor': '#16213e',
        'plot_bgcolor': '#16213e',
        'font': {'color': '#eaeaea'},
        'margin': {'l': 0, 'r': 0, 't': 0, 'b': 0},
        'showlegend': True,
        'legend': {
            'bgcolor': 'rgba(15,52,96,0.85)',
            'bordercolor': '#0f3460',
            'borderwidth': 1,
            'font': {'size': 10},
            'x': 0.01, 'y': 0.99,
            'xanchor': 'left', 'yanchor': 'top',
        },
    }

    # ------------------------------------------------------------------
    # Static waypoint path traces (appended last — no animation needed)
    # ------------------------------------------------------------------
    orig_wp = data.get('original_waypoints')
    opt_wp  = data.get('optimized_waypoints')
    has_orig = orig_wp is not None and len(orig_wp) > 1
    has_opt  = opt_wp  is not None and len(opt_wp)  > 1
    path_optimized = _is_path_optimized(data)

    if has_orig:
        traces.append({
            'type': 'scattermapbox',
            'lat': orig_wp['latitude'].tolist(),
            'lon': orig_wp['longitude'].tolist(),
            'mode': 'lines+markers',
            'line': {'color': '#888888', 'width': 1.5},
            'marker': {'size': 4, 'color': '#888888'},
            'name': 'Baseline Route',
            'hoverinfo': 'skip',
            'opacity': 0.7,
        })

    if has_opt and path_optimized:
        traces.append({
            'type': 'scattermapbox',
            'lat': opt_wp['latitude'].tolist(),
            'lon': opt_wp['longitude'].tolist(),
            'mode': 'lines+markers',
            'line': {'color': '#F39C12', 'width': 2.0},
            'marker': {'size': 5, 'color': '#F39C12'},
            'name': 'Optimized Route',
            'hoverinfo': 'skip',
            'opacity': 0.85,
        })

    figure = {'data': traces, 'layout': layout, 'frames': frames}
    return json.dumps(figure, allow_nan=False), rl_trace_idx


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

def build_html(data, run_name, map_json, spl_json, rl_json, speed_json,
               anim_json, has_rl, rl_trace_idx) -> str:
    info = data['info']
    sim = data['sim_results']
    ship_track = data['ship_track']
    mammals = data['mammals']

    ship_type = info.get('ship_type', 'Unknown')
    ship_len = info.get('ship_length_ft', '—')
    eta_min = info.get('eta_minutes', '—')
    path_opt = _is_path_optimized(data)
    speed_opt = (
        data.get('original_speeds') is not None
        and data.get('optimized_speeds') is not None
        and not data['original_speeds']['speed_knots'].round(4).equals(
            data['optimized_speeds']['speed_knots'].round(4))
    )
    start_pos = info.get('start_position', {})
    start_lat = start_pos.get('latitude', ship_track.iloc[0]['latitude'])
    start_lon = start_pos.get('longitude', ship_track.iloc[0]['longitude'])
    end_lat = ship_track.iloc[-1]['latitude']
    end_lon = ship_track.iloc[-1]['longitude']

    arrival = sim.get('Arrival Time', '—')
    dist_nm = sim.get('Distance', '—')
    total_cost = sim.get('Pilotage cost', '—')

    # Per-hour and per-NM costs
    try:
        arrival_hrs = float(arrival.replace(' minutes', '')) / 60.0
        dist_val = float(dist_nm.replace(' NM', ''))
        cost_val = float(total_cost.replace('$', ''))
        cost_per_hr = f'${cost_val / arrival_hrs:.0f}' if arrival_hrs > 0 else '—'
        cost_per_nm = f'${cost_val / dist_val:.0f}' if dist_val > 0 else '—'
    except Exception:
        cost_per_hr = '—'
        cost_per_nm = '—'

    # Mammal info cards
    mammal_cards_html = ''
    for i, (name, df) in enumerate(mammals.items()):
        color = MAMMAL_COLORS[i % len(MAMMAL_COLORS)]
        dname = display_name(name)
        slabel = species_label(name)
        init_lat = df['latitude'].iloc[0] if 'latitude' in df.columns and not df.empty else '—'
        init_lon = df['longitude'].iloc[0] if 'longitude' in df.columns and not df.empty else '—'
        bb_avg = build_broadband_series(df).mean()
        mammal_cards_html += f'''
        <div class="info-card mammal-card" id="mammal-card-{i}" style="border-left: 3px solid {color};">
          <div class="card-header" style="color:{color};">&#128011; {dname}</div>
          <div class="info-row"><span class="lbl">Species</span>
            <span class="val" style="font-size:0.72rem;">{slabel}</span></div>
          <div class="info-row"><span class="lbl">Init. position</span>
            <span class="val">{float(init_lat):.4f}°N</span></div>
          <div class="info-row"><span class="lbl"></span>
            <span class="val">{float(init_lon):.4f}°E</span></div>
          <div class="info-row"><span class="lbl">Avg. recv. level</span>
            <span class="val" style="color:{color};">{bb_avg:.1f} dB</span></div>
          <div class="info-row"><span class="lbl">Current RL</span>
            <span class="val" id="m{i}-rl">—</span></div>
          <div class="info-row"><span class="lbl">Position</span>
            <span class="val" id="m{i}-pos">—</span></div>
        </div>'''

    rl_toggle_note = '' if has_rl else 'RBF model unavailable — overlay disabled.'
    rl_btn_html = '<button id="rl-toggle-btn" class="toggle-btn">Enable RL Overlay</button>' if has_rl else ''
    rl_trace_idx_js = str(rl_trace_idx) if rl_trace_idx is not None else 'null'
    n_frames = len(data['ship_track']['time_min']) if 'time_min' in data['ship_track'].columns else 0
    anim_max_idx = max(0, len(json.loads(anim_json)['times']) - 1)

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MUTE — {run_name}</title>
<script src="https://cdn.plot.ly/plotly-2.30.0.min.js" charset="utf-8"></script>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#1a1a2e;color:#eaeaea;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;height:100vh;overflow:hidden;display:flex;flex-direction:column}}
.header{{background:#16213e;padding:8px 18px;border-bottom:1px solid #0f3460;display:flex;align-items:baseline;gap:14px;flex-shrink:0}}
.header h1{{font-size:1.05rem;font-weight:600;color:#4CC9F0}}
.header .run{{color:#888;font-size:0.78rem}}
.main{{flex:1;min-height:0;display:grid;grid-template-columns:1fr 300px;gap:10px;padding:10px;overflow:hidden}}
.left-col{{display:flex;flex-direction:column;gap:8px;min-height:0;overflow:hidden}}
.map-wrap{{flex:1;min-height:0;border-radius:8px;overflow:hidden;background:#16213e}}
.controls{{flex-shrink:0;height:42px;background:#16213e;border-radius:8px;display:flex;align-items:center;gap:10px;padding:0 12px;border:1px solid #0f3460}}
.ctrl-btn{{background:#0f3460;color:#4CC9F0;border:1px solid #4CC9F0;border-radius:5px;padding:4px 13px;cursor:pointer;font-size:0.8rem;white-space:nowrap;flex-shrink:0}}
.ctrl-btn:hover{{background:#4CC9F0;color:#0f3460}}
#time-slider{{flex:1;accent-color:#4CC9F0;cursor:pointer;min-width:0}}
.time-disp{{color:#4CC9F0;font-size:0.82rem;min-width:72px;text-align:right;flex-shrink:0}}
.charts-row{{flex-shrink:0;height:185px;display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}}
.chart-box{{background:#16213e;border-radius:8px;overflow:hidden}}
.right-col{{overflow-y:auto;display:flex;flex-direction:column;gap:8px}}
.info-card{{background:#16213e;border-radius:8px;padding:11px 13px;border:1px solid #0f3460;flex-shrink:0}}
.card-header{{font-size:0.72rem;text-transform:uppercase;letter-spacing:0.06em;color:#4CC9F0;margin-bottom:7px;font-weight:600}}
.info-row{{display:flex;justify-content:space-between;align-items:center;padding:3px 0;border-bottom:1px solid rgba(15,52,96,0.55);font-size:0.76rem}}
.info-row:last-child{{border-bottom:none}}
.lbl{{color:#888;flex-shrink:0}}
.val{{color:#eaeaea;font-weight:500;text-align:right;margin-left:6px}}
.hl{{color:#4CC9F0;font-weight:600}}
.toggle-btn{{width:100%;margin-top:7px;padding:5px;background:#0f3460;color:#eaeaea;border:1px solid #4CC9F0;border-radius:5px;cursor:pointer;font-size:0.76rem}}
.toggle-btn:hover{{background:#1a5276;}}
.toggle-btn.on{{background:#922b21;border-color:#e74c3c;color:#fff}}
.note{{color:#555;font-size:0.7rem;margin-top:4px}}
</style>
</head>
<body>
<div class="header">
  <h1>MUTE Simulation</h1>
  <span class="run">{run_name}</span>
</div>
<div class="main">
  <div class="left-col">
    <div class="map-wrap" id="map-plot"></div>
    <div class="controls">
      <button class="ctrl-btn" id="play-btn">&#9654; Play</button>
      <button class="ctrl-btn" id="pause-btn">&#9646;&#9646; Pause</button>
      <input type="range" id="time-slider" min="0" max="{anim_max_idx}" value="0" step="1">
      <span class="time-disp" id="time-disp">t = 0 min</span>
    </div>
    <div class="charts-row">
      <div class="chart-box" id="spl-chart"></div>
      <div class="chart-box" id="rl-chart"></div>
      <div class="chart-box" id="speed-chart"></div>
    </div>
  </div>
  <div class="right-col">
    <div class="info-card">
      <div class="card-header">&#128674; Ship</div>
      <div class="info-row"><span class="lbl">Type</span><span class="val">{ship_type}</span></div>
      <div class="info-row"><span class="lbl">Length</span><span class="val">{ship_len} ft</span></div>
      <div class="info-row"><span class="lbl">ETA</span><span class="val">{eta_min} min</span></div>
      <div class="info-row"><span class="lbl">Arrival</span><span class="val">{arrival}</span></div>
      <div class="info-row"><span class="lbl">Distance</span><span class="val">{dist_nm}</span></div>
      <div class="info-row"><span class="lbl">Current speed</span><span class="val hl" id="ship-speed">—</span></div>
      <div class="info-row"><span class="lbl">Start</span><span class="val">{float(start_lat):.4f}°N {float(start_lon):.4f}°E</span></div>
      <div class="info-row"><span class="lbl">End</span><span class="val">{float(end_lat):.4f}°N {float(end_lon):.4f}°E</span></div>
      <div class="info-row"><span class="lbl">Path opt.</span>
        <span class="val" style="color:{'#2ECC71' if path_opt else '#888'};">{'Yes &#x2713;' if path_opt else 'No'}</span></div>
      <div class="info-row"><span class="lbl">Speed opt.</span>
        <span class="val" style="color:{'#2ECC71' if speed_opt else '#888'};">{'Yes &#x2713;' if speed_opt else 'No'}</span></div>
    </div>
    <div class="info-card">
      <div class="card-header">&#128176; Pilotage Cost</div>
      <div class="info-row"><span class="lbl">Total</span><span class="val hl">{total_cost}</span></div>
      <div class="info-row"><span class="lbl">Per hour</span><span class="val">{cost_per_hr}</span></div>
      <div class="info-row"><span class="lbl">Per NM</span><span class="val">{cost_per_nm}</span></div>
      <div class="info-row"><span class="lbl">Current (at t)</span><span class="val hl" id="current-cost">—</span></div>
      <div class="info-row"><span class="lbl">Elapsed time</span><span class="val" id="current-time">0 min</span></div>
    </div>
    {mammal_cards_html}
    <div class="info-card">
      <div class="card-header">&#128225; RL Overlay</div>
      {rl_btn_html}
      <div class="note">{rl_toggle_note}</div>
    </div>
  </div>
</div>

<script>
const animData    = {anim_json};
const splFig      = {spl_json};
const rlFig       = {rl_json};
const speedFig    = {speed_json};
const mapFig      = {map_json};
const RL_TRACE    = {rl_trace_idx_js};

let rlOn = false;

// Render all figures
Plotly.newPlot('map-plot', mapFig.data, mapFig.layout, {{responsive:true}})
  .then(function() {{ Plotly.addFrames('map-plot', mapFig.frames); }});
Plotly.newPlot('spl-chart',   splFig.data,   splFig.layout,   {{responsive:true, displayModeBar:false}});
Plotly.newPlot('rl-chart',    rlFig.data,    rlFig.layout,    {{responsive:true, displayModeBar:false}});
Plotly.newPlot('speed-chart', speedFig.data, speedFig.layout, {{responsive:true, displayModeBar:false}});

// Update sidebar + chart cursors
function updatePanel(idx) {{
  if (idx < 0 || idx >= animData.times.length) return;
  const t = animData.times[idx];
  document.getElementById('time-disp').textContent   = 't = ' + t + ' min';
  document.getElementById('current-time').textContent = t + ' min';
  document.getElementById('ship-speed').textContent   = (animData.ship_speed[idx] || 0).toFixed(1) + ' kn';
  document.getElementById('current-cost').textContent = '$' + (animData.pilotage_cost[idx] || 0).toLocaleString(undefined, {{maximumFractionDigits:0}});
  Object.keys(animData.mammals).forEach(function(name, i) {{
    const m   = animData.mammals[name];
    const rl  = document.getElementById('m' + i + '-rl');
    const pos = document.getElementById('m' + i + '-pos');
    if (rl)  rl.textContent = (m.bb_rl[idx] || 0).toFixed(1) + ' dB';
    if (pos) pos.textContent = (m.lat[idx] !== null && m.lon[idx] !== null)
      ? m.lat[idx].toFixed(4) + '°N  ' + m.lon[idx].toFixed(4) + '°E'
      : '—';
  }});
  const cu = {{'shapes[0].x0': t, 'shapes[0].x1': t}};
  Plotly.relayout('spl-chart',   cu);
  Plotly.relayout('rl-chart',    cu);
  Plotly.relayout('speed-chart', cu);
}}

// Animation state — drive manually with setInterval so the slider always tracks
var animTimer   = null;
var animIdx     = 0;
var FRAME_MS    = 300;
const slider    = document.getElementById('time-slider');

function gotoFrame(idx) {{
  if (idx < 0) idx = 0;
  if (idx >= animData.times.length) idx = animData.times.length - 1;
  animIdx = idx;
  Plotly.animate('map-plot', [String(animData.times[idx])], {{
    frame: {{duration: 0, redraw: true}},
    transition: {{duration: 60}},
    mode: 'immediate'
  }});
  slider.value = idx;
  updatePanel(idx);
}}

function stopAnim() {{
  if (animTimer) {{ clearInterval(animTimer); animTimer = null; }}
}}

document.getElementById('play-btn').onclick = function() {{
  stopAnim();
  // restart from beginning if at last frame
  if (animIdx >= animData.times.length - 1) animIdx = 0;
  animTimer = setInterval(function() {{
    if (animIdx >= animData.times.length - 1) {{ stopAnim(); return; }}
    gotoFrame(animIdx + 1);
  }}, FRAME_MS);
}};
document.getElementById('pause-btn').onclick = stopAnim;
slider.addEventListener('input', function() {{
  stopAnim();
  gotoFrame(parseInt(this.value));
}});

// RL toggle button
var rlBtn = document.getElementById('rl-toggle-btn');
if (rlBtn && RL_TRACE !== null) {{
  rlBtn.addEventListener('click', function() {{
    rlOn = !rlOn;
    Plotly.restyle('map-plot', {{visible: rlOn}}, [RL_TRACE]);
    this.textContent = rlOn ? 'Disable RL Overlay' : 'Enable RL Overlay';
    this.classList.toggle('on', rlOn);
  }});
}}

updatePanel(0);
</script>
</body>
</html>'''
    return html


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print('Usage: generate_viz.py <run_directory> [output.html]')
        sys.exit(1)

    run_dir = Path(sys.argv[1]).resolve()
    if not run_dir.exists():
        print(f'Error: run directory not found: {run_dir}')
        sys.exit(1)

    out_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else run_dir / 'visualisation.html'

    print(f'Run: {run_dir.name}')
    missing = validate_run(run_dir)
    if missing:
        print('Error: required files missing:')
        for m in missing:
            print(f'  • {m}')
        sys.exit(2)

    print('Loading data ...')
    data = load_run(run_dir)

    has_source = data['source_spl'] is not None
    if not has_source:
        print('Note: source_noise_spl.csv not found — TL overlay will be used instead of RL.')

    src_dir = find_src_dir()
    model = load_rbf_model(src_dir)
    has_model = model is not None

    frame_times = build_frame_times(data['ship_track'])
    print(f'Animation frames: {len(frame_times)} (every {ANIM_STEP} min, t=0..{frame_times[-1]})')

    rl_frames = None
    overlay_label = 'RL (dB)'
    if has_model:
        if has_source:
            print('Computing RL grids ...')
            source_spl_bb = {}
            for _, row in data['source_spl'].iterrows():
                from data_loader import compute_broadband_spl
                t = int(row.get('time_min', 0))
                source_spl_bb[t] = compute_broadband_spl(row)
            rl_frames = compute_all_frames(data['ship_track'], source_spl_bb, model, frame_times)
        else:
            print('Computing TL grids (source unavailable) ...')
            rl_frames = compute_all_tl_frames(data['ship_track'], model, frame_times)
            overlay_label = 'TL (dB)'
        valid = sum(1 for f in rl_frames if f is not None)
        print(f'Overlay grids computed: {valid}/{len(frame_times)} frames valid')

    has_rl = has_model and rl_frames is not None

    print('Building animation data ...')
    anim_data = build_animation_data(data, rl_frames, frame_times)

    print('Building charts ...')
    spl_json   = build_spl_chart_json(data['source_spl']) if has_source else build_spl_unavailable_json()
    rl_json    = build_rl_chart_json(data['mammals'])
    speed_json = build_speed_chart_json(
        data['ship_track'],
        original_speeds=data.get('original_speeds'),
        optimized_speeds=data.get('optimized_speeds'),
        original_waypoints=data.get('original_waypoints'),
        optimized_waypoints=data.get('optimized_waypoints'),
        eta_minutes=float(data['info'].get('eta_minutes', 0)),
    )

    print('Building map figure ...')
    map_json, rl_trace_idx = build_map_figure_json(
        data, anim_data, has_rl, overlay_label=overlay_label)

    print('Assembling HTML ...')
    anim_json = json.dumps(anim_data)
    html = build_html(data, run_dir.name, map_json, spl_json, rl_json, speed_json,
                      anim_json, has_rl, rl_trace_idx)

    out_path.write_text(html, encoding='utf-8')
    size_kb = out_path.stat().st_size // 1024
    print(f'\nDone! Saved to: {out_path}  ({size_kb} KB)')
    print('Open in a browser to view the interactive dashboard.')


if __name__ == '__main__':
    main()
