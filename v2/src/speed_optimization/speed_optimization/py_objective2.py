from custom_interfaces.msg import State, HelperPosition, HeadingAngle, Path
from speed_optimization.py_util import calculate_path_length
import numpy as np
import csv as csv_mod
from pyproj import Geod
from shapely.geometry import Point, Polygon, MultiPolygon
from models.jomopans_echo.model import jomopans_model_matrix

# Define the geodesic object for WGS84
GEODESIC = Geod(ellps="WGS84")

from noise_propagation_model.models.RBF.utils2 import RBFInterpolatorCustom


class SpeedOptimizationObjective():
    """
    v2 — waypoint-indexed speeds with acceleration-limited kinematics between
    waypoints, plus a time-penalty term. Compare with v1/src/speed_optimization's
    py_objective2.py (v1), which indexes speed by fixed TIME chunks and has no
    time penalty (total time there is fixed before the GA even runs, so nothing
    in that model can distinguish "slow everywhere" from "slow only where it
    matters" — see the v1 vs v2 design discussion this was built from).

    Key structural differences from v1:
      - Ship position at waypoint i is exactly waypoints[i] — fixed, not derived
        from a candidate's speed history — since the route itself never changes.
      - Segment travel time is the free/derived quantity: distance is fixed by
        the waypoints, so segment_time = distance / avg(v_i, v_i+1), approximating
        a linear (acceleration-limited) ramp between the two waypoints' assigned
        speeds. This means mammal position at waypoint i has to be evaluated at a
        *candidate-specific* arrival time (cumulative segment times), unlike v1
        where mammal trajectories are shared/cached across the whole population.
      - No distance constraint: covering the fixed route is guaranteed by
        construction, so the GA only needs the acceleration constraint.
    """

    def __init__(self, waypoints: list, mammal_states: list, shoreline_polygons,
                 freq: np.ndarray, ship_type: str, ship_length: float,
                 n_waypoints: int, min_v: float, max_v: float, TL_model_path: str,
                 mammal_motion_configs=None, simulation_time_min=0.0,
                 sel_max_weight=0.75, time_penalty_weight=10.0,
                 nominal_time_hr=None):
        self.waypoints = waypoints
        self.mammal_states = mammal_states
        self.shoreline_polygons = shoreline_polygons
        self.verbose_logging = False
        self.freq = freq
        self.ship_type = ship_type
        self.ship_length = ship_length
        self.n_waypoints = n_waypoints
        self.min_v = min_v
        self.max_v = max_v
        self.TL_model = RBFInterpolatorCustom.import_model(TL_model_path)
        self.sel_max_weight = sel_max_weight
        self.time_penalty_weight = time_penalty_weight
        self.nominal_time_hr = nominal_time_hr

        self.mammal_motion_configs = mammal_motion_configs or {}
        self.simulation_time_min = simulation_time_min

        # Ship position at each waypoint is fixed — precompute once.
        self._wp_lats = np.array([w.latitude for w in waypoints])
        self._wp_lons = np.array([w.longitude for w in waypoints])

        # Segment distances (NM) are fixed by the route geometry — precompute once.
        self.segment_distances_nm = self._compute_segment_distances(waypoints)

        # Load CSV mammal trajectories once (not per GA evaluation).
        self._csv_data = {}   # {mammal_index: (times_min, lats, lons)}
        for j, cfg in self.mammal_motion_configs.items():
            if cfg.get('motion') == 'csv':
                path = cfg.get('csv_path', '')
                if path:
                    self._csv_data[j] = self._load_csv(path)

    def _compute_segment_distances(self, waypoints) -> np.ndarray:
        dist_vec = []
        for i in range(len(waypoints) - 1):
            _, _, dist_m = GEODESIC.inv(
                waypoints[i].longitude, waypoints[i].latitude,
                waypoints[i + 1].longitude, waypoints[i + 1].latitude)
            dist_vec.append(dist_m * 0.000539957)  # metres to NM
        return np.array(dist_vec)

    def _load_csv(self, path: str):
        """Load a layer2_path.csv into (times_min, lats, lons) numpy arrays."""
        times, lats, lons = [], [], []
        with open(path, newline='') as f:
            for row in csv_mod.DictReader(f):
                times.append(float(row['minute']))
                lats.append(float(row['lat']))
                lons.append(float(row['lon']))
        return np.array(times), np.array(lats), np.array(lons)

    # ------------------------------------------------------------------
    # Core cost function
    # ------------------------------------------------------------------

    def cost_function_noise(self, x):
        """
        x: shape (num_gen, n_waypoints) — target speed (kn) at each waypoint.
        Returns: shape (num_gen,) — combined noise + time-penalty cost.
        """
        num_gen, n_wp = x.shape

        # --- Segment travel times from the acceleration-ramp approximation ---
        avg_speed = (x[:, :-1] + x[:, 1:]) / 2.0   # (num_gen, n_wp-1), kn
        avg_speed = np.clip(avg_speed, 1e-3, None)  # guard against div-by-zero
        segment_time_hr = self.segment_distances_nm[np.newaxis, :] / avg_speed  # (num_gen, n_wp-1)

        # --- Cumulative arrival time at each waypoint, per candidate ---
        cum_time_hr = np.hstack([
            np.zeros((num_gen, 1)),
            np.cumsum(segment_time_hr, axis=1),
        ])  # (num_gen, n_wp)
        total_time_hr = cum_time_hr[:, -1]  # (num_gen,)

        # --- Ship position at each waypoint: fixed, same for every candidate ---
        ship_lat = np.broadcast_to(self._wp_lats, (num_gen, n_wp))
        ship_lon = np.broadcast_to(self._wp_lons, (num_gen, n_wp))

        # --- Mammal positions at each waypoint's candidate-specific arrival time ---
        mammal_traj = self._compute_mammal_traj(cum_time_hr)  # (num_mammals, num_gen, n_wp, 2)
        num_mammals = mammal_traj.shape[0]

        # --- Source level (speed-dependent, same shape work as v1) ---
        L_s_JE_decidecade, f_decidecade = jomopans_model_matrix(
            self.freq, self.ship_type, x, self.ship_length)  # (num_gen, n_wp, num_freq)
        num_freq = L_s_JE_decidecade.shape[2]

        # --- Transmission loss, per mammal, vectorised over (gen, waypoint) ---
        NL_peaks = np.zeros((num_gen, n_wp, num_mammals))
        for m in range(num_mammals):
            m_lat = mammal_traj[m, :, :, 0]  # (num_gen, n_wp)
            m_lon = mammal_traj[m, :, :, 1]
            model_input = np.column_stack([
                ship_lat.ravel(), ship_lon.ravel(), m_lat.ravel(), m_lon.ravel(),
            ])  # (num_gen*n_wp, 4)
            tl_flat = self.TL_model(model_input)  # (num_gen*n_wp, 1) — single-freq model
            tl = tl_flat.reshape(num_gen, n_wp)
            tl_repeated = np.repeat(tl[:, :, np.newaxis], num_freq, axis=2)  # (num_gen, n_wp, num_freq)

            nl = L_s_JE_decidecade - tl_repeated
            nl[nl < 0] = 0
            NL_peaks[:, :, m] = np.max(nl, axis=2)  # peak over frequency

        # --- SEL per mammal: energy-domain sum, weighted by *variable* segment
        #     duration (unlike v1's fixed timestep) ---
        weight_hr = self._waypoint_duration_weights(segment_time_hr)  # (num_gen, n_wp)
        E = weight_hr[:, :, np.newaxis] * np.power(10.0, NL_peaks / 10.0)  # (num_gen, n_wp, num_mammals)
        E_total = np.sum(E, axis=1)  # (num_gen, num_mammals)
        SEL = 10.0 * np.log10(np.clip(E_total, 1e-30, None))  # (num_gen, num_mammals)

        w = self.sel_max_weight
        noise_cost = w * np.max(SEL, axis=1) + (1 - w) * np.mean(SEL, axis=1)  # (num_gen,)

        # --- Time penalty: only overage vs. the nominal (baseline-speed) schedule
        #     counts as a cost — arriving early isn't penalized. ---
        if self.nominal_time_hr is not None and self.time_penalty_weight > 0:
            overage_hr = np.clip(total_time_hr - self.nominal_time_hr, 0.0, None)
            time_penalty = self.time_penalty_weight * overage_hr
        else:
            time_penalty = 0.0

        return noise_cost + time_penalty

    def _waypoint_duration_weights(self, segment_time_hr):
        """
        Approximate the exposure-duration "belonging" to each waypoint as half of
        each adjacent segment's travel time (first/last waypoint only get the one
        segment touching them). Shape: (num_gen, n_waypoints).
        """
        num_gen, n_seg = segment_time_hr.shape
        n_wp = n_seg + 1
        weight = np.zeros((num_gen, n_wp))
        weight[:, 0] = segment_time_hr[:, 0] / 2.0
        weight[:, -1] = segment_time_hr[:, -1] / 2.0
        if n_seg > 1:
            weight[:, 1:-1] = (segment_time_hr[:, :-1] + segment_time_hr[:, 1:]) / 2.0
        return weight

    def _compute_mammal_traj(self, cum_time_hr):
        """
        Mammal position at each (candidate, waypoint), for every mammal.
        Returns shape (num_mammals, num_gen, n_waypoints, 2) — lat/lon.

        Unlike v1 (mammal trajectory cached once, independent of ship speed),
        here arrival time at each waypoint depends on each candidate's own
        speed choices, so this must be recomputed per GA batch, not cached.
        """
        num_gen, n_wp = cum_time_hr.shape
        num_mammals = len(self.mammal_states)
        traj = np.zeros((num_mammals, num_gen, n_wp, 2))

        # Absolute simulation time (minutes) at each (candidate, waypoint)
        abs_time_min = self.simulation_time_min + cum_time_hr * 60.0  # (num_gen, n_wp)
        flat_query = abs_time_min.ravel()

        for j, mammal_state in enumerate(self.mammal_states):
            cfg = self.mammal_motion_configs.get(j, {})
            motion = cfg.get('motion', 'linear')

            if motion == 'csv' and j in self._csv_data:
                csv_times, csv_lats, csv_lons = self._csv_data[j]
                lat_flat = np.interp(flat_query, csv_times, csv_lats)
                lon_flat = np.interp(flat_query, csv_times, csv_lons)
                traj[j, :, :, 0] = lat_flat.reshape(num_gen, n_wp)
                traj[j, :, :, 1] = lon_flat.reshape(num_gen, n_wp)
            else:
                # Simplification for v2's first version: mammals without a CSV
                # trajectory are treated as stationary at their initial position,
                # rather than re-deriving a candidate-specific linear projection
                # (which would need per-candidate heading/shoreline-bounce logic
                # analogous to v1's compute_mammal_traj). Revisit if linear-motion
                # mammals become a real use case for v2.
                traj[j, :, :, 0] = mammal_state.position.latitude
                traj[j, :, :, 1] = mammal_state.position.longitude

        return traj

    # ------------------------------------------------------------------
    # Diagnostics helper (used by py_speed_optimizer.py's plotting code)
    # ------------------------------------------------------------------

    def compute_total_time_hr(self, x):
        """Total voyage time (hours) implied by a single candidate speed profile."""
        avg_speed = np.clip((x[:-1] + x[1:]) / 2.0, 1e-3, None)
        segment_time_hr = self.segment_distances_nm / avg_speed
        return float(np.sum(segment_time_hr))
