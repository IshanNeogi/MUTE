#!/usr/bin/env python3
"""
MUTE Standalone Simulator
Replays a voyage with no ROS 2 dependency.

Requirements: pip install pyproj pyyaml
Usage:        python3 simulator/sim.py  →  open http://localhost:8765
Config:       config/voyage_config.yaml
"""
import csv
import io
import json
import re
import math
import subprocess
import threading
import time
import zlib
import zoneinfo
import yaml
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue

VAN_TZ = zoneinfo.ZoneInfo('America/Vancouver')


def _parse_sighted_at(s: str) -> 'datetime | None':
    """Parse a sighted_at string like '2026-06-25 18:24 PDT' into a Vancouver-aware datetime."""
    if not s:
        return None
    clean = s.strip()
    for abbr in ('PDT', 'PST', 'PT'):
        clean = clean.replace(abbr, '').strip()
    for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M'):
        try:
            return datetime.strptime(clean, fmt).replace(tzinfo=VAN_TZ)
        except ValueError:
            continue
    return None

WORKSPACE  = Path(__file__).parent.parent
STATIC_DIR = Path(__file__).parent
CONFIG_DIR = WORKSPACE / 'config'

# ── Load voyage config ─────────────────────────────────────────────────────
_cfg_path = CONFIG_DIR / 'voyage_config.yaml'
with open(_cfg_path) as _f:
    _cfg = yaml.safe_load(_f)

PORT                  = int(_cfg['simulator']['port'])
REAL_SECS_PER_SIM_MIN = float(_cfg['simulator']['real_secs_per_sim_min'])
UPDATE_HZ             = int(_cfg['simulator']['update_hz'])
PILOTAGE_TIME_RATE    = float(_cfg['pilotage']['time_rate_per_day'])
PILOTAGE_DIST_RATE    = float(_cfg['pilotage']['distance_rate_per_nm'])
CSV_PATH              = WORKSPACE / _cfg['route']['waypoints_csv']

# Which MUTE pipeline the simulator triggers when the set of visible mammals
# changes during playback (see Simulation._call_optimizer). Start_MUTE.sh takes
# the version as its first argument, skipping its interactive prompt.
PIPELINE_VERSION = str(_cfg['simulator'].get('pipeline_version', 'v1')).strip().lower()
if PIPELINE_VERSION not in ('v1', 'v2'):
    print(f"Warning: unknown simulator.pipeline_version '{PIPELINE_VERSION}' — defaulting to v1")
    PIPELINE_VERSION = 'v1'
LAUNCHER_SCRIPT = WORKSPACE / 'Start_MUTE.sh'


def compute_run_id(version: str, source: str, timestamp: str) -> str:
    """Deterministic 6-digit run ID — same formula as both py_ship.py's, so it's
    reproducible from version/source/timestamp alone, with no cross-process
    coordination required."""
    digest = zlib.crc32(f'{version}_{source}_{timestamp}'.encode())
    return f'{digest % 1_000_000:06d}'

# Shared mammal-motion generator (also used by v1/v2's mammals_launch_new.py) —
# the simulator calls it itself for its own live preview, then copies the
# resulting trajectories into its own MammalTrajectories/ folder below.
MAMMAL_GENERATOR_SCRIPT = WORKSPACE / 'mammalMotion' / 'generate_mammal_state.py'
MAMMAL_CONFIGS_DIR      = CONFIG_DIR / 'mammal_configs'
MAMMAL_TRAJ_DIR         = STATIC_DIR / 'MammalTrajectories'

print(f'Config loaded from {_cfg_path.name}')

# ── Geodesic helpers ───────────────────────────────────────────────────────
try:
    from pyproj import Geod as _Geod
    _G = _Geod(ellps='WGS84')
    def _inv(lon1, lat1, lon2, lat2):
        az, _, d = _G.inv(lon1, lat1, lon2, lat2)
        return (float(az) + 360) % 360, float(d)
    def _fwd(lon, lat, az, dist_m):
        lo, la, _ = _G.fwd(float(lon), float(lat), float(az), float(dist_m))
        return float(lo), float(la)
except ImportError:
    def _inv(lon1, lat1, lon2, lat2):
        clat = math.cos(math.radians((lat1 + lat2) / 2))
        dx = math.radians(lon2 - lon1) * clat * 6_371_000
        dy = math.radians(lat2 - lat1) * 6_371_000
        return (math.degrees(math.atan2(dx, dy)) + 360) % 360, math.hypot(dx, dy)
    def _fwd(lon, lat, az, dist_m):
        R, ar = 6_371_000, math.radians(az)
        dlat = dist_m * math.cos(ar) / R
        clat = math.cos(math.radians(lat + math.degrees(dlat) / 2))
        dlon = dist_m * math.sin(ar) / (R * max(clat, 1e-9))
        return lon + math.degrees(dlon), lat + math.degrees(dlat)


# ── Route ──────────────────────────────────────────────────────────────────
class Route:
    """
    Loads Case_3 CSV (col: idx, speed_kn, lon, lat) + ship YAML.
    Builds a timeline for O(log n) interpolation at any sim minute.
    """

    def __init__(self):
        ship = _cfg['ship']
        self.ship_name   = ship.get('name',         'Unknown')
        self.ship_type   = ship.get('type',         'Unknown')
        self.ship_length = float(ship.get('length_ft',     0))
        self.min_v       = float(ship.get('min_speed_kn', 8.0))
        self.max_v       = float(ship.get('max_speed_kn', 14.5))
        self.acc_limit   = float(ship.get('acceleration_limit_kn_per_hr', 1.5))

        raw: list[tuple[float, float, float]] = []
        with open(CSV_PATH) as f:
            for row in csv.reader(f):
                if len(row) >= 4:
                    try:
                        raw.append((float(row[3]), float(row[2]), float(row[1])))
                    except ValueError:
                        pass

        if len(raw) < 2:
            raise ValueError(f'Need ≥ 2 waypoints, got {len(raw)}')

        self._pts: list[dict] = []
        cum_t = cum_d = 0.0

        for i, (lat, lon, spd) in enumerate(raw):
            if i == 0:
                az0, _ = _inv(raw[0][1], raw[0][0], raw[1][1], raw[1][0])
                self._pts.append(dict(
                    time_min=0.0, lat=lat, lon=lon,
                    speed_kn=spd, heading=az0, cum_dist_nm=0.0,
                ))
                continue
            prev_lat, prev_lon, _ = raw[i - 1]
            az, dist_m = _inv(prev_lon, prev_lat, lon, lat)
            dist_nm    = dist_m * 0.000_539_957
            dt_min     = dist_m / max(spd * 0.514_444, 1e-6) / 60.0
            cum_t += dt_min
            cum_d += dist_nm
            self._pts.append(dict(
                time_min=cum_t, lat=lat, lon=lon,
                speed_kn=spd, heading=az, cum_dist_nm=cum_d,
            ))

        self.total_time    = self._pts[-1]['time_min']
        self.total_dist_nm = self._pts[-1]['cum_dist_nm']
        print(f'Route  {len(self._pts)} waypoints  '
              f'ETA {self.total_time:.0f} min  '
              f'{self.total_dist_nm:.1f} NM')

    def to_json(self) -> dict:
        return dict(
            voyage_name    = _cfg['voyage']['name'],
            waypoints      = [{'lat': p['lat'], 'lon': p['lon']} for p in self._pts],
            ship_name      = self.ship_name,
            ship_type      = self.ship_type,
            ship_length    = self.ship_length,
            min_v          = self.min_v,
            max_v          = self.max_v,
            total_time     = round(self.total_time,    1),
            total_dist_nm  = round(self.total_dist_nm, 2),
            pilotage_time_rate = PILOTAGE_TIME_RATE,
            pilotage_dist_rate = PILOTAGE_DIST_RATE,
            start = {'lat': self._pts[0]['lat'],  'lon': self._pts[0]['lon']},
            end   = {'lat': self._pts[-1]['lat'], 'lon': self._pts[-1]['lon']},
        )


# ── Mammals ────────────────────────────────────────────────────────────────
MAMMAL_COLORS = ['#2ECC71', '#E67E22', '#9B59B6', '#E74C3C',
                 '#1ABC9C', '#F39C12', '#3498DB', '#E91E8C']
SPECIES_NAMES = {0: ('SRKW', 'Southern Resident Killer Whale')}


class Mammal:
    """Trajectory-backed mammal. Polls its CSV file; goes active/inactive as file appears/disappears."""

    def __init__(self, mid: int, csv_path: Path, species: int = 0,
                 sighted_at: str = '', description: str = ''):
        self.id          = mid
        self.csv_path    = csv_path
        self.species     = species
        self.sighted_at     = sighted_at
        self.description    = description
        self._sighted_at_dt = _parse_sighted_at(sighted_at)
        self._lock    = threading.Lock()
        self._data    = None   # None = no trajectory loaded
        self._mtime   = None   # last seen file mtime

        self.poll(0.0)         # load immediately if file already exists

    # ── trajectory loading ────────────────────────────────────────────────

    @staticmethod
    def _parse_csv(path: Path):
        pts, headings, speeds = [], [], []
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                pts.append((float(row['lat']), float(row['lon'])))
        last_hdg = 0.0
        for i in range(len(pts) - 1):
            az, dist_m = _inv(pts[i][1], pts[i][0], pts[i+1][1], pts[i+1][0])
            if dist_m > 0.1:
                last_hdg = az
            headings.append(last_hdg)
            speeds.append(dist_m * 0.000539957 * 60.0)
        headings.append(last_hdg)
        speeds.append(0.0)
        return pts, headings, speeds

    def poll(self, sim_time: float):
        """Check the CSV file; load, reload, or unload as needed. Thread-safe."""
        exists = self.csv_path.exists()
        if not exists:
            with self._lock:
                self._data  = None
                self._mtime = None
            return

        mtime = self.csv_path.stat().st_mtime
        with self._lock:
            if self._data is not None and mtime == self._mtime:
                return   # unchanged

        try:
            pts, headings, speeds = self._parse_csv(self.csv_path)
        except Exception:
            return

        with self._lock:
            self._data  = (pts, headings, speeds, len(pts) - 1)
            self._mtime = mtime

    def reset(self):
        pass   # trajectory is indexed by sim_time directly; no local state to reset

    def state(self, sim_time: float, start_real_time: 'datetime | None') -> dict:
        short, full = SPECIES_NAMES.get(self.species, (f'sp{self.species}', f'Species {self.species}'))
        base = dict(id=self.id, name=f'{short}_{self.id+1}', species_full=full,
                    color=MAMMAL_COLORS[self.id % len(MAMMAL_COLORS)],
                    active=False, start_min=0.0,
                    sighted_at=self.sighted_at, description=self.description,
                    lat=None, lon=None, heading=None, speed_kn=None)

        with self._lock:
            data = self._data

        # No trajectory file
        if data is None:
            return base

        # Voyage not started yet — nothing shown
        if start_real_time is None:
            return base

        # Determine sim-minute at which this mammal becomes visible
        if self._sighted_at_dt is None or self._sighted_at_dt <= start_real_time:
            active_from_min = 0.0
        else:
            active_from_min = (self._sighted_at_dt - start_real_time).total_seconds() / 60.0

        if sim_time < active_from_min:
            return base

        pts, headings, speeds, max_min = data
        t  = min(max(0.0, sim_time), max_min)
        i  = int(t)
        fr = t - i
        if i >= max_min:
            lat, lon = pts[-1]
        else:
            lat = pts[i][0] + fr * (pts[i+1][0] - pts[i][0])
            lon = pts[i][1] + fr * (pts[i+1][1] - pts[i][1])
        idx = min(i, max_min)

        base.update(active=True, lat=round(lat, 6), lon=round(lon, 6),
                    heading=round(headings[idx], 1), speed_kn=round(speeds[idx], 2))
        return base


# ── Simulation engine ──────────────────────────────────────────────────────
RUNNING_DATA_DIR = STATIC_DIR / 'RunningData'


def _new_run_dir() -> tuple[str, Path]:
    """Create this session's RunningData directory, keyed by a deterministic ID
    derived from (pipeline version, 'sim', session-start timestamp) — the same
    formula both py_ship.py's use, so any Runs/ folder this session triggers
    can be traced back here (see Simulation._call_optimizer/_watch)."""
    RUNNING_DATA_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    rid = compute_run_id(PIPELINE_VERSION, 'sim', timestamp)
    path = RUNNING_DATA_DIR / rid
    suffix = 0
    while path.exists():
        suffix += 1
        path = RUNNING_DATA_DIR / f'{rid}_{suffix}'
    path.mkdir(parents=True, exist_ok=False)
    return path.name, path


def _cleanup_run_dir(path: Path | None):
    """Delete the run directory if it exists and is empty."""
    if path and path.exists() and not any(path.iterdir()):
        path.rmdir()


class Simulation:
    def __init__(self, route: Route):
        self._route       = route
        self._lock        = threading.Lock()
        self._queues: list[Queue] = []
        self.sim_time     = 0.0
        self.playing      = False
        self.speed_factor = 1.0
        self._last_wall   = None
        self.recording    = False
        self._rec_log: list[dict] = []
        self._last_rec    = None    # path of most recent saved recording
        self._last_state_write_min = -999.0   # triggers first write at t=15
        self._STATE_INTERVAL = float(_cfg['simulator'].get('state_interval_min', 15.0))
        self._start_real_time: datetime | None = None
        self._run_id, self._run_dir = _new_run_dir()
        self._opt_proc       = None    # running optimizer Popen, or None
        self._opt_status     = 'idle'  # 'idle' | 'running' | 'done' | 'error'
        self._opt_msg        = ''
        self._opt_done_t     = None    # monotonic time when last run finished
        self._opt_log        = None    # Path to current optimizer log file
        self._opt_speeds        = None   # list[float] indexed by waypoint, or None
        self._opt_speeds_mtime  = None   # mtime of loaded optimized_speeds.csv
        self._opt_path          = None   # list[{'lat','lon'}], GA-optimized route, or None
        self._opt_path_mtime    = None   # mtime of loaded optimized_path.csv
        self._adopted_path_mtime   = None  # mtime pair last actually adopted by the ship
        self._adopted_speeds_mtime = None  # (vs. just loaded for overlay/display)
        self._session_start     = time.time()  # reject opt files older than this session
        self._remaining_time_lut: list[float] | None = None  # min remaining from wp[i]

        # --- Dead-reckoning navigation state ---------------------------------
        # The ship steers waypoint-to-waypoint (acceleration-limited speed ramp
        # + heading-to-target), mirroring v2/src/ship/ship/py_ship.py's model,
        # rather than being a pure function of elapsed sim time. It starts on
        # the baseline route/speeds and hot-swaps onto the optimizer's output
        # (see _maybe_adopt_optimized) once simulator/source/ has a matching
        # optimized_path.csv + optimized_speeds.csv pair from the same run.
        self.acc_limit = route.acc_limit
        self._waypoints: list[dict] = [{'lat': p['lat'], 'lon': p['lon']} for p in route._pts]
        self._speeds:    list[float] = [p['speed_kn'] for p in route._pts]
        self._wp_cum_dist_nm: list[float] = self._build_cum_dist(self._waypoints)
        self.current_waypoint_index = 0
        self.current_speed_actual_kn = 0.0
        self._speed_initialized = False
        self.cum_dist_nm = 0.0
        self.destination_reached = False
        self.lat = self._waypoints[0]['lat']
        self.lon = self._waypoints[0]['lon']
        self.heading = self._initial_heading()

        # NOTE: _load_opt_speeds() is intentionally NOT called here — we only pick up
        # optimized_speeds.csv written during this session, not leftovers from prior runs.
        self._rebuild_remaining_lut()    # build LUT after speeds are resolved
        self._last_opt_mammal_key = None  # frozenset of active mammals at last optimization
        self._mission_log: list[dict] = []
        self._mammal_gen_busy = False   # guards against overlapping regenerations
        self._regenerate_mammal_trajectories()   # one-time synchronous generation at startup
        self._mammals: list[Mammal] = self._build_mammals(0.0)
        self._sighting_mtime: float | None = self._sighting_path_mtime()
        t = threading.Thread(target=self._poll_loop, daemon=True)
        t.start()

    # ── optimized speed profile ──────────────────────────────────────────────

    def _load_opt_speeds(self):
        path = STATIC_DIR / 'source' / 'optimized_speeds.csv'
        if not path.exists():
            return
        mtime = path.stat().st_mtime
        if mtime <= self._session_start:
            return   # leftover from a previous session — ignore
        if mtime == self._opt_speeds_mtime:
            return
        try:
            with open(path, newline='') as f:
                reader = csv.DictReader(f)
                opt_speeds = [float(row['speed_knots']) for row in reader]
            self._opt_speeds       = opt_speeds
            self._opt_speeds_mtime = mtime
            print(f'[optimizer] loaded optimized_speeds.csv ({len(self._opt_speeds)} waypoints)')
            self._log('speeds_loaded',
                      f'optimized_speeds.csv loaded from disk ({len(self._opt_speeds)} waypoints)')
            self._maybe_adopt_optimized()
        except Exception as e:
            print(f'[optimizer] failed to load optimized_speeds.csv: {e}')

    # ── optimized route (path_planning's GA output) ──────────────────────────

    def _load_opt_path(self):
        path = STATIC_DIR / 'source' / 'optimized_path.csv'
        if not path.exists():
            return
        mtime = path.stat().st_mtime
        if mtime <= self._session_start:
            return   # leftover from a previous session — ignore
        if mtime == self._opt_path_mtime:
            return
        try:
            with open(path, newline='') as f:
                reader = csv.DictReader(f)
                opt_path = [{'lat': float(row['latitude']), 'lon': float(row['longitude'])}
                            for row in reader]
            self._opt_path       = opt_path
            self._opt_path_mtime = mtime
            print(f'[optimizer] loaded optimized_path.csv ({len(self._opt_path)} waypoints)')
            self._log('path_loaded',
                      f'optimized_path.csv loaded from disk ({len(self._opt_path)} waypoints)')
            self._maybe_adopt_optimized()
        except Exception as e:
            print(f'[optimizer] failed to load optimized_path.csv: {e}')

    # ── waypoint-follower navigation (mirrors py_ship.py's dead-reckoning) ───

    @staticmethod
    def _build_cum_dist(waypoints: list[dict]) -> list[float]:
        """cum[i] = geodesic distance (NM) from waypoints[0] to waypoints[i]."""
        cum = [0.0] * len(waypoints)
        for i in range(1, len(waypoints)):
            _, d_m = _inv(waypoints[i - 1]['lon'], waypoints[i - 1]['lat'],
                          waypoints[i]['lon'],     waypoints[i]['lat'])
            cum[i] = cum[i - 1] + d_m * 0.000_539_957
        return cum

    def _initial_heading(self) -> float:
        if len(self._waypoints) < 2:
            return 0.0
        az, _ = _inv(self._waypoints[0]['lon'], self._waypoints[0]['lat'],
                     self._waypoints[1]['lon'], self._waypoints[1]['lat'])
        return az

    def _nearest_waypoint_index(self, lat: float, lon: float) -> int:
        dists = [_inv(lon, lat, wp['lon'], wp['lat'])[1] for wp in self._waypoints]
        return min(range(len(dists)), key=lambda i: dists[i])

    def _rewind_to_start(self):
        """Reset dead-reckoning state to waypoint 0 of the currently-active route
        (called with self._lock held)."""
        self.current_waypoint_index  = 0
        self.lat                     = self._waypoints[0]['lat']
        self.lon                     = self._waypoints[0]['lon']
        self.heading                 = self._initial_heading()
        self.current_speed_actual_kn = 0.0
        self._speed_initialized      = False
        self.cum_dist_nm             = 0.0
        self.destination_reached     = False

    def _adopt_new_route(self, waypoints: list[dict], speeds: list[float]):
        """Hot-swap the ship onto a freshly-arrived optimized path/speed pair,
        keeping its current position and progress — it just retargets to
        whichever waypoint in the new list is nearest, same resync method
        py_ship.py uses when a fresh waypoints message arrives (called with
        self._lock held)."""
        self._waypoints      = waypoints
        self._speeds         = speeds
        self._wp_cum_dist_nm = self._build_cum_dist(waypoints)
        self.current_waypoint_index = self._nearest_waypoint_index(self.lat, self.lon)
        self.destination_reached    = False

    def _maybe_adopt_optimized(self):
        """Once both optimized_path.csv and optimized_speeds.csv from the same
        optimizer cycle have loaded, switch the ship onto them. Re-fires on
        every subsequent optimizer cycle that produces newer files."""
        if self._opt_path is None or self._opt_speeds is None:
            return
        if (self._opt_path_mtime == self._adopted_path_mtime and
                self._opt_speeds_mtime == self._adopted_speeds_mtime):
            return
        with self._lock:
            self._adopt_new_route(self._opt_path, self._opt_speeds)
            self._adopted_path_mtime   = self._opt_path_mtime
            self._adopted_speeds_mtime = self._opt_speeds_mtime
            wp = self.current_waypoint_index
        self._rebuild_remaining_lut()
        print(f'[optimizer] ship adopted optimized route, resuming at waypoint {wp}')
        self._log('route_adopted',
                  f'Ship transitioned to optimized path/speed ({len(self._opt_path)} waypoints, '
                  f'resuming at waypoint {wp})', level='ok')

    def _target_speed_kn(self) -> float:
        """The assigned speed of the waypoint currently being headed toward."""
        if not self._speeds:
            return 0.0
        idx = min(self.current_waypoint_index, len(self._speeds) - 1)
        return float(self._speeds[idx])

    def _ramp_current_speed(self, advance_min: float):
        """Advance current_speed_actual_kn toward _target_speed_kn(), limited to
        acc_limit (kn/hr) — mirrors py_ship.py's ramp_current_speed()."""
        target = self._target_speed_kn()
        if not self._speed_initialized:
            self.current_speed_actual_kn = target
            self._speed_initialized = True
            return
        max_delta = self.acc_limit * (advance_min / 60.0)
        delta = max(-max_delta, min(max_delta, target - self.current_speed_actual_kn))
        self.current_speed_actual_kn += delta

    def _advance(self, advance_min: float):
        """Steer toward the current target waypoint, ramping speed and advancing
        current_waypoint_index on arrival — mirrors py_ship.py's update_state()
        (called with self._lock held)."""
        if self.destination_reached or advance_min <= 0:
            return
        self._ramp_current_speed(advance_min)

        target = self._waypoints[self.current_waypoint_index]
        heading, dist_to_target_m = _inv(self.lon, self.lat, target['lon'], target['lat'])
        speed_mps = self.current_speed_actual_kn * 0.514_444
        if speed_mps <= 0:
            self.heading = heading
            return
        travel_m = speed_mps * advance_min * 60.0

        while travel_m > dist_to_target_m:
            if self.current_waypoint_index + 1 < len(self._waypoints):
                residual = travel_m - dist_to_target_m
                self.current_waypoint_index += 1
                self.lat, self.lon = target['lat'], target['lon']
                self.cum_dist_nm  += dist_to_target_m * 0.000_539_957
                target = self._waypoints[self.current_waypoint_index]
                heading, dist_to_target_m = _inv(self.lon, self.lat, target['lon'], target['lat'])
                travel_m = residual
            else:
                self.lat, self.lon = target['lat'], target['lon']
                self.cum_dist_nm  += dist_to_target_m * 0.000_539_957
                self.heading = heading
                self.destination_reached = True
                return

        self.lon, self.lat = _fwd(self.lon, self.lat, heading, travel_m)
        self.cum_dist_nm  += travel_m * 0.000_539_957
        self.heading = heading

    def _rebuild_remaining_lut(self):
        """Build a lookup table: lut[wp] = projected minutes remaining from waypoint wp,
        against the currently-active waypoint/speed list."""
        dists  = self._wp_cum_dist_nm
        speeds = self._speeds
        n      = len(dists)
        lut    = [0.0] * n
        for i in range(n - 2, -1, -1):
            seg_nm = dists[i + 1] - dists[i]
            spd    = speeds[min(i, len(speeds) - 1)] if speeds else 0.0
            lut[i] = lut[i + 1] + ((seg_nm / spd * 60.0) if spd > 0 else 0.0)
        self._remaining_time_lut = lut  # atomic assignment — safe across threads

    # ── mission log ──────────────────────────────────────────────────────────

    def _log(self, event: str, msg: str, t: float | None = None, level: str = 'info'):
        entry = {
            'real_time': datetime.now(VAN_TZ).strftime('%H:%M:%S %Z'),
            'sim_min':   round(t, 1) if t is not None else None,
            'event':     event,
            'msg':       msg,
            'level':     level,  # 'info' | 'ok' | 'warn' | 'error'
        }
        self._mission_log.append(entry)

    # ── mammal management ────────────────────────────────────────────────────

    def _regenerate_mammal_trajectories(self) -> bool:
        """Run the shared mammal-motion generator (same tool v1/v2's
        mammals_launch_new.py uses) for this simulator's own live preview, then
        copy its output into MammalTrajectories/ — a private snapshot immune to
        being overwritten if a real optimizer run regenerates
        config/mammal_configs/ concurrently. Returns True on success."""
        if not MAMMAL_GENERATOR_SCRIPT.exists():
            print(f'[mammals] generator not found at {MAMMAL_GENERATOR_SCRIPT} — skipping')
            return False
        try:
            result = subprocess.run(
                ['python3', str(MAMMAL_GENERATOR_SCRIPT), '--export-type', 'simulator'],
                cwd=str(MAMMAL_GENERATOR_SCRIPT.parent),
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                print(f'[mammals] generator failed:\n{result.stdout}\n{result.stderr}')
                return False
        except Exception as e:
            print(f'[mammals] generator error: {e}')
            return False

        import shutil
        MAMMAL_TRAJ_DIR.mkdir(exist_ok=True)
        for old in MAMMAL_TRAJ_DIR.glob('layer2_path_*.csv'):
            old.unlink()
        for csv_file in MAMMAL_CONFIGS_DIR.glob('layer2_path_*.csv'):
            shutil.copy2(csv_file, MAMMAL_TRAJ_DIR / csv_file.name)
        print(f'[mammals] regenerated trajectories → {MAMMAL_TRAJ_DIR}')
        return True

    @staticmethod
    def _sighting_path_mtime() -> float | None:
        p = CONFIG_DIR / 'sighting.yaml'
        return p.stat().st_mtime if p.exists() else None

    def _build_mammals(self, sim_time: float) -> list:
        p = CONFIG_DIR / 'sighting.yaml'
        sightings = []
        if p.exists():
            with open(p) as f:
                sightings = (yaml.safe_load(f) or {}).get('sightings', [])
        return [Mammal(i, MAMMAL_TRAJ_DIR / f'layer2_path_{i}.csv',
                       species=s.get('species', 0),
                       sighted_at=str(s.get('sighted_at', '')),
                       description=str(s.get('description', '')))
                for i, s in enumerate(sightings)]

    def _poll_loop(self):
        while True:
            time.sleep(2.0)
            sim_t = self.sim_time   # float read is atomic under GIL

            self._load_opt_speeds()
            self._load_opt_path()

            # Regenerate + rebuild mammal list if sighting.yaml changed. Runs in a
            # background thread since the generator can take several seconds —
            # the guard flag prevents overlapping regenerations if sighting.yaml
            # changes again before the previous one finishes.
            new_mtime = self._sighting_path_mtime()
            if new_mtime != self._sighting_mtime and not self._mammal_gen_busy:
                self._sighting_mtime = new_mtime
                self._mammal_gen_busy = True

                def _regen():
                    try:
                        self._regenerate_mammal_trajectories()
                        self._mammals = self._build_mammals(self.sim_time)
                    finally:
                        self._mammal_gen_busy = False
                threading.Thread(target=_regen, daemon=True).start()

            # Poll each trajectory file
            for m in self._mammals:
                m.poll(sim_t)

    def play(self):
        with self._lock:
            if self.destination_reached:
                self.sim_time = 0.0
                self._rewind_to_start()
            first_start = self._start_real_time is None
            if first_start:
                self._start_real_time = datetime.now(VAN_TZ)
            self.playing    = True
            self._last_wall = time.monotonic()
            t = self.sim_time
        if first_start:
            self._log('mission_start', 'Mission started', t=t, level='ok')
        else:
            self._log('resume', f'Mission resumed at t={t:.1f} min', t=t)

    def pause(self):
        with self._lock:
            self.playing = False
            t = self.sim_time
        self._log('pause', f'Mission paused at t={t:.1f} min', t=t)

    def reset(self):
        _cleanup_run_dir(self._run_dir)
        self._run_id, self._run_dir = _new_run_dir()
        with self._lock:
            self.sim_time         = 0.0
            self.playing          = False
            self._last_wall       = None
            self._start_real_time = None
            self._last_state_write_min = -999.0
            # Fresh mission — back onto the baseline route/speed until a new
            # optimizer cycle completes and re-adopts (see _maybe_adopt_optimized).
            self._waypoints = [{'lat': p['lat'], 'lon': p['lon']} for p in self._route._pts]
            self._speeds    = [p['speed_kn'] for p in self._route._pts]
            self._wp_cum_dist_nm = self._build_cum_dist(self._waypoints)
            self._rewind_to_start()
            self._opt_speeds, self._opt_speeds_mtime     = None, None
            self._opt_path,   self._opt_path_mtime       = None, None
            self._adopted_path_mtime, self._adopted_speeds_mtime = None, None
        self._rebuild_remaining_lut()
        self._last_opt_mammal_key = None
        self._mission_log = []
        self._log('reset', 'Mission reset — new run started', t=0.0)
        for m in self._mammals:
            m.reset()         # re-zeroes trajectory clock so paths replay from t=0
        self.write_idle_state()

    def set_speed(self, factor: float):
        with self._lock:
            self.speed_factor = max(0.25, min(1000.0, float(factor)))

    def toggle_record(self):
        with self._lock:
            if not self.recording:
                self._rec_log = []
                self.recording = True
            else:
                self.recording = False
                self._flush_recording()

    def _flush_recording(self):
        """Write accumulated recording to a CSV file (called with lock held)."""
        if not self._rec_log:
            return
        ts   = time.strftime('%Y%m%d_%H%M%S')
        path = STATIC_DIR / f'recording_{ts}.csv'
        cols = ['sim_time', 'lat', 'lon', 'heading', 'speed_kn',
                'cum_dist_nm', 'pilotage_cost']
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(self._rec_log)
        self._last_rec = path
        print(f'Recording saved → {path.name}  ({len(self._rec_log)} rows)')

    def last_recording_csv(self) -> str | None:
        """Return CSV text of the most recently saved recording, or None."""
        with self._lock:
            p = self._last_rec
        if p is None or not p.exists():
            return None
        return p.read_text()

    def tick(self) -> dict:
        with self._lock:
            if self.playing and not self.destination_reached:
                now = time.monotonic()
                if self._last_wall is not None:
                    advance_min = (now - self._last_wall) * self.speed_factor / REAL_SECS_PER_SIM_MIN
                    self.sim_time += advance_min
                    self._advance(advance_min)
                    if self.destination_reached:
                        self.playing = False
                self._last_wall = time.monotonic()

            t            = self.sim_time
            lat, lon     = self.lat, self.lon
            heading      = self.heading
            speed_kn     = self.current_speed_actual_kn
            cum_dist_nm  = self.cum_dist_nm
            wp           = self.current_waypoint_index
            total_dist_nm  = self._wp_cum_dist_nm[-1] if self._wp_cum_dist_nm else 0.0
            dest_reached = self.destination_reached
            start_real_t = self._start_real_time
            opt_path_mtime = self._opt_path_mtime

        elapsed_days = t / (60.0 * 24.0)
        cost = PILOTAGE_DIST_RATE * cum_dist_nm + PILOTAGE_TIME_RATE * elapsed_days

        # Projected remaining + final cost using current speed profile
        lut = self._remaining_time_lut
        if lut:
            remaining_min  = lut[min(wp, len(lut) - 1)]
            remaining_days = remaining_min / (60.0 * 24.0)
            remaining_dist = max(0.0, total_dist_nm - cum_dist_nm)
            proj_remaining = round(PILOTAGE_DIST_RATE * remaining_dist + PILOTAGE_TIME_RATE * remaining_days, 2)
            proj_final     = round(cost + PILOTAGE_DIST_RATE * remaining_dist + PILOTAGE_TIME_RATE * remaining_days, 2)
            eta            = round(t + remaining_min, 1)
        else:
            proj_remaining = None
            proj_final     = None
            eta             = round(t, 1)

        # Simulated Vancouver time
        if start_real_t is not None:
            sim_dt           = start_real_t + timedelta(minutes=t)
            sim_clock        = sim_dt.strftime('%H:%M:%S')
            sim_date         = sim_dt.strftime('%Y-%m-%d')
            sim_tz           = sim_dt.strftime('%Z')
            sim_full         = sim_dt.strftime('%Y-%m-%d %H:%M:%S %Z')
            start_time_str   = start_real_t.strftime('%Y-%m-%d %H:%M:%S %Z')
        else:
            sim_clock = sim_date = sim_tz = sim_full = start_time_str = None

        state = dict(
            type          = 'state',
            sim_time      = round(t,                2),
            eta           = eta,
            total_dist_nm = round(total_dist_nm,     2),
            lat           = round(lat,                6),
            lon           = round(lon,                6),
            speed_kn      = round(speed_kn,           2),
            heading       = round(heading,            1),
            cum_dist_nm   = round(cum_dist_nm,        3),
            wp_idx        = wp,
            destination_reached = dest_reached,
            pilotage_cost      = round(cost,           2),
            proj_remaining     = proj_remaining,
            proj_final         = proj_final,
            playing            = self.playing,
            speed_factor  = self.speed_factor,
            recording     = self.recording,
            sim_clock     = sim_clock,
            sim_date      = sim_date,
            sim_tz        = sim_tz,
            start_time    = start_time_str,
            mammals       = [m.state(t, start_real_t) for m in self._mammals],
            opt_status    = self._opt_status,
            opt_msg       = self._opt_msg,
            opt_path_mtime = round(opt_path_mtime, 3) if opt_path_mtime else None,
        )

        # Auto-clear 'done' after 10 real seconds
        if self._opt_status == 'done' and self._opt_done_t and \
                time.monotonic() - self._opt_done_t > 10:
            self._opt_status = 'idle'
            self._opt_msg    = ''

        if self.recording:
            with self._lock:
                self._rec_log.append({k: state[k] for k in
                    ['sim_time','lat','lon','heading','speed_kn','cum_dist_nm','pilotage_cost']})

        # Publish ship_state.yaml every STATE_INTERVAL sim-minutes while playing
        if self.playing or dest_reached:
            crossed = int(t / self._STATE_INTERVAL)
            last    = int(self._last_state_write_min / self._STATE_INTERVAL)
            if crossed > last or (dest_reached and self._last_state_write_min < t):
                self._last_state_write_min = t
                self._write_active_state(state)

        return state

    # ── Ship state YAML ───────────────────────────────────────────────────
    def publish_now(self):
        """Write the current ship state to YAML immediately, regardless of interval."""
        with self._lock:
            t           = self.sim_time
            lat, lon    = self.lat, self.lon
            heading     = self.heading
            speed_kn    = self.current_speed_actual_kn
            cum_dist_nm = self.cum_dist_nm
            wp          = self.current_waypoint_index
            dest_reached  = self.destination_reached
            total_dist_nm = self._wp_cum_dist_nm[-1] if self._wp_cum_dist_nm else 0.0
        elapsed_days = t / (60.0 * 24.0)
        cost = PILOTAGE_DIST_RATE * cum_dist_nm + PILOTAGE_TIME_RATE * elapsed_days
        lut = self._remaining_time_lut
        eta = round(t + lut[min(wp, len(lut) - 1)], 1) if lut else round(t, 1)
        state = dict(
            sim_time      = round(t,             2),
            eta           = eta,
            total_dist_nm = round(total_dist_nm, 2),
            lat           = round(lat,            6),
            lon           = round(lon,            6),
            speed_kn      = round(speed_kn,       2),
            heading       = round(heading,        1),
            cum_dist_nm   = round(cum_dist_nm,    3),
            wp_idx        = wp,
            destination_reached = dest_reached,
            pilotage_cost = round(cost,           2),
        )
        self._write_active_state(state)

    def write_idle_state(self, status: str = 'voyage_not_started'):
        doc = {'status': status, 'ship_state': None}
        self._write_yaml(doc)

    def _write_active_state(self, s: dict):
        t   = s['sim_time']
        wp  = s['wp_idx']
        rem = max(0.0, s['eta'] - t)
        pct = round(t / s['eta'] * 100, 1) if s['eta'] > 0 else 0.0
        status = 'voyage_completed' if s.get('destination_reached') else 'voyage_in_progress'

        doc = {
            'status':   status,
            'voyage':   _cfg['voyage']['name'],
            'run_id':   self._run_id,
            'published_at_sim_min': round(t, 1),
            'position': {
                'latitude':               s['lat'],
                'longitude':              s['lon'],
                'heading_deg':            s['heading'],
                'nearest_waypoint_index': wp,
                'waypoints_total':        len(self._waypoints),
            },
            'motion': {
                'speed_kn':              s['speed_kn'],
                'distance_traveled_nm':  s['cum_dist_nm'],
                'distance_remaining_nm': round(s['total_dist_nm'] - s['cum_dist_nm'], 3),
                'progress_pct':          pct,
            },
            'time': {
                'elapsed_min':      round(t, 1),
                'elapsed_hms':      '{:02d}:{:02d}:{:02d}'.format(int(t//60), int(t%60), int((t*60)%60)),
                'remaining_min':    round(rem, 1),
                'eta_min':          s['eta'],
                'start_time_pdt':   s.get('start_time'),
                'current_sim_time': s.get('start_time') and '{} {} {}'.format(s.get('sim_date',''), s.get('sim_clock',''), s.get('sim_tz','')).strip(),
            },
            'pilotage': {
                'cost_usd':              s['pilotage_cost'],
                'time_rate_per_day':     PILOTAGE_TIME_RATE,
                'distance_rate_per_nm':  PILOTAGE_DIST_RATE,
            },
        }
        self._write_yaml(doc)
        self._log('state_dump', f'State published — t={t:.0f} min, wp={wp}, {status}', t=t)

        # Only optimize when the set of currently-active mammals has changed
        active_mammals = [m for m in s.get('mammals', []) if m.get('active')]
        active_key     = frozenset((m['id'], m['sighted_at']) for m in active_mammals)

        # Log newly arrived mammals (those not in the previous key)
        if self._last_opt_mammal_key is not None:
            prev_ids = {mid for mid, _ in self._last_opt_mammal_key}
            for m in active_mammals:
                if m['id'] not in prev_ids:
                    self._log('mammal_arrived',
                              f'New mammal arrived: {m["name"]} ({m["species_full"]}) at t={t:.0f} min',
                              t=t, level='warn')

        if active_key != self._last_opt_mammal_key:
            self._last_opt_mammal_key = active_key
            self._call_optimizer()
        else:
            self._log('opt_skipped', f'Optimizer skipped — active mammals unchanged (t={t:.0f} min)', t=t)
            print(f'[optimizer] active mammals unchanged — skipping (t={t:.0f} min)')

        print(f'ship_state.yaml  t={t:.0f} min  wp={wp}  '
              f'${s["pilotage_cost"]:,.0f}  {status}')

    def _call_optimizer(self):
        script = LAUNCHER_SCRIPT
        if not script.exists():
            print(f'[optimizer] {script} not found — skipping')
            return

        # Overlap: previous run still alive → error and stop
        if self._opt_proc is not None and self._opt_proc.poll() is None:
            self._opt_status = 'error'
            self._opt_msg    = 'Optimizer overlap — previous run still active. Simulation stopped.'
            self.playing     = False
            self._log('opt_error', 'Optimizer overlap — simulation stopped', level='error')
            print(f'[optimizer] ERROR: overlap detected — simulation stopped')
            return

        # Force 1× speed before launching — ship must not race ahead unoptimized
        with self._lock:
            self.speed_factor = 1.0

        log_path = self._run_dir / 'optimizer.log'
        log_file = open(log_path, 'w', buffering=1)   # line-buffered
        proc = subprocess.Popen(['bash', str(script), PIPELINE_VERSION, 'simulator'], cwd=str(WORKSPACE),
                                 stdout=log_file, stderr=subprocess.STDOUT)
        self._opt_proc   = proc
        self._opt_log    = log_path
        self._opt_status = 'running'
        self._opt_msg    = f'Optimizer running ({PIPELINE_VERSION})…'
        self._log('opt_triggered',
                  f'Optimizer triggered (run {self._run_id}, {PIPELINE_VERSION} — {script.name})',
                  level='ok')
        print(f'[optimizer] started (run {self._run_id}, {PIPELINE_VERSION}), log → {log_path}')

        # Progress monitor — reads log every second, updates _opt_msg
        def _progress():
            while proc.poll() is None:
                try:
                    if log_path.exists():
                        text = log_path.read_text(errors='replace')
                        ga = re.findall(r'GA running: gen (\d+) / (\d+)', text)
                        if ga:
                            cur, tot = int(ga[-1][0]), int(ga[-1][1])
                            pct = round(cur / tot * 100) if tot else 0
                            self._opt_msg = f'Optimizer running… {pct}%'
                        else:
                            phases = re.findall(r'\[(\d+)/6\]', text)
                            if phases:
                                self._opt_msg = f'Optimizer running… [{max(int(p) for p in phases)}/6]'
                except Exception:
                    pass
                time.sleep(1.0)
        threading.Thread(target=_progress, daemon=True).start()

        # Watcher thread — notifies when process exits
        def _watch():
            proc.wait()
            log_file.close()

            # Locate the Runs/ folder this invocation created. Start_MUTE.sh
            # always prints "Run complete. Directory: <path>" as its last line
            # (v2's RUN_DIR is created upfront; v1's is discovered internally
            # from its own ship node log — either way that final line is the
            # authoritative answer), and this process's own optimizer.log
            # (log_path, above) captured the launcher's whole stdout, so no
            # separate /tmp log lookup is needed — that path only ever existed
            # for v1 (v2 writes straight into $RUN_DIR/logs instead), which
            # silently broke this discovery for every v2 run.
            run_dir = None
            if log_path.exists():
                m = re.search(r'Run complete\. Directory: (\S+)', log_path.read_text(errors='replace'))
                if m:
                    run_dir = Path(m.group(1))

            src = run_dir / 'optimized_speeds.csv' if run_dir else None
            dst = STATIC_DIR / 'source' / 'optimized_speeds.csv'
            if src is not None and src.exists():
                import shutil
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                print(f'[optimizer] copied optimized_speeds.csv → {dst}  (from {src})')
                self._load_opt_speeds()   # pick it up immediately
                self._log('speeds_updated',
                          f'Optimized speeds loaded — {len(self._opt_speeds or [])} waypoints updated',
                          level='ok')
            else:
                print(f'[optimizer] warning: optimized_speeds.csv not found (looked in {src})')
                self._log('opt_warn', 'Optimizer finished but no optimized_speeds.csv found', level='warn')

            # path_planning writes its GA-optimized route to <run_dir>/waypoints.csv
            # (same file whether or not route optimization actually ran — v1's
            # OMPL-optimized route and v2's fixed downsample both land there too,
            # so this copy is harmless either way, just not very interesting to
            # show as a second line when it's identical to the baseline).
            path_src = run_dir / 'waypoints.csv' if run_dir else None
            path_dst = STATIC_DIR / 'source' / 'optimized_path.csv'
            if path_src is not None and path_src.exists():
                import shutil
                path_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path_src, path_dst)
                print(f'[optimizer] copied waypoints.csv → {path_dst}  (from {path_src})')
                self._load_opt_path()   # pick it up immediately
                self._log('path_updated',
                          f'Optimized route loaded — {len(self._opt_path or [])} waypoints updated',
                          level='ok')
            else:
                print(f'[optimizer] warning: waypoints.csv not found (looked in {path_src})')
                self._log('path_warn', 'Optimizer finished but no waypoints.csv found', level='warn')

            if run_dir is not None:
                self._link_run(run_dir)

            self._opt_proc   = None
            self._opt_status = 'done'
            self._opt_msg    = 'Optimizer finished'
            self._opt_done_t = time.monotonic()
            self._log('opt_done', f'Optimizer complete (run {self._run_id})', level='ok')
            print(f'[optimizer] done (run {self._run_id})')
        threading.Thread(target=_watch, daemon=True).start()

    def _link_run(self, run_dir: Path):
        """Record this session's link to a Runs/ folder the optimizer just produced.
        Keeps RunningData/<session_id>/ lean (no data duplication) while making the
        full run's data discoverable from here — a session can trigger the optimizer
        (and thus a fresh Runs/ folder) more than once, so this is a list, not 1:1."""
        link_path = self._run_dir / 'linked_runs.yaml'
        links = []
        if link_path.exists():
            try:
                links = yaml.safe_load(link_path.read_text()) or []
            except Exception:
                links = []
        links.append({
            'run_dir':   str(run_dir),
            'linked_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        })
        with open(link_path, 'w') as f:
            yaml.dump(links, f, default_flow_style=False, sort_keys=False)

    @staticmethod
    def _write_yaml(doc: dict):
        path = STATIC_DIR / 'ship_state.yaml'
        with open(path, 'w') as f:
            yaml.dump(doc, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    # ── SSE pub/sub ────────────────────────────────────────────────────────
    def add_client(self) -> Queue:
        q: Queue = Queue(maxsize=200)
        with self._lock:
            self._queues.append(q)
        return q

    def remove_client(self, q: Queue):
        with self._lock:
            try:
                self._queues.remove(q)
            except ValueError:
                pass

    def broadcast(self, payload: str):
        with self._lock:
            dead = []
            for q in self._queues:
                try:
                    q.put_nowait(payload)
                except Exception:
                    dead.append(q)
            for q in dead:
                try:
                    self._queues.remove(q)
                except ValueError:
                    pass


# ── HTTP handler ───────────────────────────────────────────────────────────
_SIM:   Simulation = None   # type: ignore
_ROUTE: Route      = None   # type: ignore


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass

    def do_GET(self):
        if   self.path == '/':                self._file('map.html', 'text/html; charset=utf-8')
        elif self.path == '/route':           self._json(self._route_with_optimized())
        elif self.path == '/stream':          self._sse()
        elif self.path == '/recording':       self._recording_csv()
        elif self.path == '/optimizer-log':      self._optimizer_log_page()
        elif self.path == '/optimizer-log-data': self._optimizer_log_data()
        elif self.path == '/mission-log':          self._mission_log_page()
        elif self.path == '/mission-log-data':     self._mission_log_data()
        elif self.path == '/speed-profile-data':   self._speed_profile_data()
        else:                                 self.send_error(404)

    def do_POST(self):
        if self.path != '/control':
            self.send_error(404)
            return
        n = int(self.headers.get('Content-Length', 0))
        try:
            cmd = json.loads(self.rfile.read(n))
        except (json.JSONDecodeError, ValueError):
            self.send_error(400)
            return

        action = cmd.get('action', '')
        if   action == 'play':    _SIM.play()
        elif action == 'pause':   _SIM.pause()
        elif action == 'reset':   _SIM.reset()
        elif action == 'speed':   _SIM.set_speed(cmd.get('value', 1.0))
        elif action == 'record':   _SIM.toggle_record()
        elif action == 'publish':  _SIM.publish_now()
        self._json({'ok': True})

    def _file(self, name: str, ct: str):
        p = STATIC_DIR / name
        if not p.exists():
            self.send_error(404)
            return
        data = p.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type',   ct)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj: dict):
        data = json.dumps(obj, allow_nan=False).encode()
        self.send_response(200)
        self.send_header('Content-Type',   'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _route_with_optimized(self) -> dict:
        """_ROUTE.to_json() (the fixed baseline the ship actually sails) plus
        the GA-optimized route as a separate overlay field, if one has been
        loaded this session (see Simulation._load_opt_path) — kept as an
        overlay rather than replacing `waypoints` so both are visible on the
        map at once, same as optimized_speeds.csv never replaces the route's
        own timing, only overlays a display value."""
        data = _ROUTE.to_json()
        if _SIM._opt_path:
            data['optimized_waypoints'] = _SIM._opt_path
        return data

    def _recording_csv(self):
        text = _SIM.last_recording_csv()
        if text is None:
            self.send_error(404, 'No recording available')
            return
        data = text.encode()
        self.send_response(200)
        self.send_header('Content-Type',        'text/csv')
        self.send_header('Content-Disposition', 'attachment; filename="recording.csv"')
        self.send_header('Content-Length',       str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _optimizer_log_data(self):
        log = _SIM._opt_log
        text = log.read_text(errors='replace') if (log and log.exists()) else '(no log yet)'
        data = text.encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _optimizer_log_page(self):
        html = (
            '<!DOCTYPE html><html><head><meta charset="utf-8"><title>Optimizer Log</title>'
            '<style>'
            'body{margin:0;padding:10px;background:#1a1a2e;color:#ccc;font-family:"Courier New",monospace;font-size:.78rem}'
            '#hdr{color:#4CC9F0;font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;margin-bottom:8px;display:flex;justify-content:space-between}'
            '#log{white-space:pre-wrap;word-break:break-all;line-height:1.5}'
            '</style></head><body>'
            '<div id="hdr"><span>Optimizer Output</span><span id="ts"></span></div>'
            '<div id="log">Loading...</div>'
            '<script>'
            'function refresh(){'
            'fetch("/optimizer-log-data").then(r=>r.text()).then(t=>{'
            'document.getElementById("log").textContent=t;'
            'document.getElementById("ts").textContent="Updated: "+new Date().toLocaleTimeString();'
            'window.scrollTo(0,document.body.scrollHeight);});}'
            'refresh();setInterval(refresh,1000);'
            '</script></body></html>'
        ).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def _mission_log_data(self):
        data = json.dumps(_SIM._mission_log).encode()
        self.send_response(200)
        self.send_header('Content-Type',  'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _speed_profile_data(self):
        sim = _SIM
        with sim._lock:
            waypoints  = list(sim._waypoints)
            speeds     = list(sim._speeds)
            current_wp = sim.current_waypoint_index
            is_optimized     = sim._opt_speeds is not None
            opt_speeds_mtime = sim._opt_speeds_mtime

        source   = 'optimized' if is_optimized else 'baseline'
        last_upd = ((datetime.fromtimestamp(opt_speeds_mtime, tz=VAN_TZ)
                    .strftime('%H:%M:%S %Z') if opt_speeds_mtime else 'unknown')
                    if is_optimized else 'N/A (baseline only)')

        sightings = []
        if sim._last_opt_mammal_key:
            for mid, sighted_at in sorted(sim._last_opt_mammal_key):
                if mid < len(sim._mammals):
                    sightings.append(sim._mammals[mid].species_full + ' -- sighted ' + sighted_at)

        profile = []
        for i, pt in enumerate(waypoints):
            if i < current_wp:
                continue
            spd = speeds[min(i, len(speeds) - 1)] if speeds else 0.0
            profile.append({'wp': i, 'lat': round(pt['lat'], 5),
                            'lon': round(pt['lon'], 5), 'speed_kn': round(spd, 2)})

        body = json.dumps({'last_updated': last_upd, 'source': source,
                           'sightings': sightings, 'current_wp': current_wp,
                           'profile': profile}).encode()
        self.send_response(200)
        self.send_header('Content-Type',  'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _mission_log_page(self):
        html = (
            '<!DOCTYPE html><html><head><meta charset="utf-8">'
            '<title>Mission Log</title><style>'
            'html,body{margin:0;padding:0;height:100%;background:#1a1a2e;color:#ccc;'
            'font-family:"Segoe UI",sans-serif;font-size:.8rem;display:flex;flex-direction:column}'
            '#hdr{background:#16213e;padding:9px 14px;border-bottom:1px solid #0f3460;'
            'display:flex;justify-content:space-between;align-items:center;flex-shrink:0}'
            '#hdr-title{color:#4CC9F0;font-size:.72rem;letter-spacing:.1em;'
            'text-transform:uppercase;font-weight:700}'
            '#ts{color:#555;font-size:.68rem}'
            '#tab-bar{display:flex;background:#16213e;border-bottom:1px solid #0f3460;flex-shrink:0}'
            '.tab{background:none;border:none;border-bottom:2px solid transparent;color:#666;'
            'padding:7px 18px;cursor:pointer;font-size:.74rem;letter-spacing:.04em;transition:all .15s}'
            '.tab:hover{color:#aaa}'
            '.tab.active{color:#4CC9F0;border-bottom-color:#4CC9F0}'
            '.panel{flex:1;overflow-y:auto;display:none}'
            '.panel.active{display:block}'
            '#log-inner{padding:10px 14px}'
            '.entry{display:grid;grid-template-columns:80px 58px 1fr;gap:0 10px;'
            'padding:5px 0;border-bottom:1px solid rgba(255,255,255,.05);align-items:baseline}'
            '.entry:last-child{border-bottom:none}'
            '.t-real{font-family:"Courier New",monospace;color:#555;font-size:.72rem}'
            '.t-sim{font-family:"Courier New",monospace;color:#4CC9F0;font-size:.72rem}'
            '.msg{line-height:1.4}'
            '#empty{color:#555;padding:20px;text-align:center}'
            '#sp-meta{margin:10px 14px 8px;background:#16213e;border:1px solid #0f3460;'
            'border-radius:5px;padding:8px 12px;line-height:1.9}'
            '.ml{color:#555;font-size:.68rem;text-transform:uppercase;letter-spacing:.07em}'
            '.mv{color:#ccc}'
            '.mv.opt{color:#2ECC71}'
            '.mv.base{color:#F39C12}'
            '.ms{color:#4CC9F0}'
            '#sp-table-wrap{padding:0 14px 14px}'
            'table{width:100%;border-collapse:collapse}'
            'thead th{position:sticky;top:0;background:#16213e;color:#4CC9F0;'
            'font-size:.7rem;text-transform:uppercase;letter-spacing:.06em;'
            'padding:5px 8px;border-bottom:1px solid #0f3460;text-align:right}'
            'thead th:first-child{text-align:center}'
            'tbody td{padding:4px 8px;border-bottom:1px solid rgba(255,255,255,.04);'
            'text-align:right;font-family:"Courier New",monospace;font-size:.76rem}'
            'tbody td:first-child{text-align:center;color:#4CC9F0}'
            'tr.cur td{background:rgba(76,201,240,.1)}'
            'tbody tr:last-child td{border-bottom:none}'
            '</style></head><body>'
            '<div id="hdr"><span id="hdr-title">Mission Log</span><span id="ts"></span></div>'
            '<div id="tab-bar">'
            '<button id="tab-log"   class="tab active" onclick="showTab(\'log\')">&#128221; Mission Log</button>'
            '<button id="tab-speed" class="tab"        onclick="showTab(\'speed\')">&#9889; Speed Profile</button>'
            '</div>'
            '<div id="log-panel" class="panel active">'
            '<div id="log-inner"><div id="empty">No events yet.</div></div>'
            '</div>'
            '<div id="speed-panel" class="panel">'
            '<div id="sp-meta">Loading...</div>'
            '<div id="sp-table-wrap">'
            '<table><thead><tr>'
            '<th>WP</th><th>Lat</th><th>Lon</th><th>Speed (kn)</th>'
            '</tr></thead><tbody id="sp-body"></tbody></table>'
            '</div></div>'
            '<script>'
            'const LC={"info":"#ccc","ok":"#2ECC71","warn":"#F39C12","error":"#E74C3C"};'
            'const LI={"info":"i","ok":"v","warn":"!","error":"x"};'
            'function showTab(n){'
            '["log","speed"].forEach(k=>{'
            'document.getElementById("tab-"+k).classList.toggle("active",k===n);'
            'document.getElementById(k+"-panel").classList.toggle("active",k===n);});'
            'document.getElementById("hdr-title").textContent='
            'n==="log"?"Mission Log":"Speed Profile";}'
            'function refreshLog(){'
            'fetch("/mission-log-data").then(r=>r.json()).then(entries=>{'
            'const inner=document.getElementById("log-inner");'
            'if(!entries.length){inner.innerHTML=\'<div id="empty">No events yet.</div>\';return;}'
            'inner.innerHTML=entries.map(e=>{'
            'const sim=e.sim_min!=null?e.sim_min.toFixed(1)+"m":"--";'
            'const col=LC[e.level]||"#ccc";'
            'const ico=LI[e.level]||".";'
            'return "<div class=\'entry\'>"'
            '+"<span class=\'t-real\'>"+e.real_time+"</span>"'
            '+"<span class=\'t-sim\'>t="+sim+"</span>"'
            '+"<span class=\'msg\' style=\'color:"+col+"\'>"+ico+" "+e.msg+"</span>"'
            '+"</div>";}).join("");'
            'const lp=document.getElementById("log-panel");'
            'if(lp.classList.contains("active"))lp.scrollTop=lp.scrollHeight;'
            '});}'
            'function refreshSpeed(){'
            'fetch("/speed-profile-data").then(r=>r.json()).then(d=>{'
            'const sc=d.source==="optimized"?"opt":"base";'
            'const st=d.source==="optimized"?"Optimized":"Baseline (no optimization yet)";'
            'const sg=d.sightings.length?d.sightings.join("<br>"):"None";'
            'document.getElementById("sp-meta").innerHTML='
            '"<div><span class=\'ml\'>Last updated</span>&nbsp;<span class=\'mv\'>"+d.last_updated+"</span></div>"'
            '+"<div><span class=\'ml\'>Source</span>&nbsp;<span class=\'mv "+sc+"\'>"+st+"</span></div>"'
            '+"<div><span class=\'ml\'>Sightings used</span>&nbsp;<span class=\'ms\'>"+sg+"</span></div>";'
            'document.getElementById("sp-body").innerHTML=d.profile.map(r=>{'
            'const cur=r.wp===d.current_wp;'
            'return "<tr"+(cur?\' class="cur"\':"")+"><td>"+r.wp+(cur?" &#9664;":"")+"</td>"'
            '+"<td>"+r.lat.toFixed(5)+"</td><td>"+r.lon.toFixed(5)+"</td>"'
            '+"<td>"+r.speed_kn.toFixed(2)+"</td></tr>";}).join("");'
            '});}'
            'function refresh(){'
            'refreshLog();refreshSpeed();'
            'document.getElementById("ts").textContent="Updated: "+new Date().toLocaleTimeString();}'
            'refresh();setInterval(refresh,2000);'
            '</script></body></html>'
        ).encode()
        self.send_response(200)
        self.send_header('Content-Type',  'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(html)))
        self.end_headers()
        self.wfile.write(html)


    def _sse(self):
        self.send_response(200)
        self.send_header('Content-Type',  'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection',    'keep-alive')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()

        q = _SIM.add_client()

        def push(payload: str):
            self.wfile.write(f'data: {payload}\n\n'.encode())
            self.wfile.flush()

        try:
            push(json.dumps(_SIM.tick(), allow_nan=False))
            while True:
                try:
                    push(q.get(timeout=20))
                except Empty:
                    self.wfile.write(b': ping\n\n')
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            _SIM.remove_client(q)


# ── Sim loop ───────────────────────────────────────────────────────────────
def _run_loop():
    interval = 1.0 / UPDATE_HZ
    while True:
        state = _SIM.tick()
        _SIM.broadcast(json.dumps(state, allow_nan=False))
        time.sleep(interval)


def main():
    global _SIM, _ROUTE
    print('Loading route …')
    _ROUTE = Route()
    _SIM   = Simulation(_ROUTE)
    _SIM.write_idle_state()

    threading.Thread(target=_run_loop, daemon=True).start()

    server = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
    print(f'\nOpen  http://localhost:{PORT}')
    print('Ctrl+C to stop.\n')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        _cleanup_run_dir(_SIM._run_dir)
        _SIM.write_idle_state('voyage_not_started')


if __name__ == '__main__':
    main()
