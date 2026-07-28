import os
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from custom_interfaces.msg import State, HelperPosition, HeadingAngle, Path
from custom_interfaces.srv import PolygonService, BoundsService, StateService
from std_msgs.msg import Bool
from pyproj import Geod
import geopandas as gpd
import numpy as np
from collections import deque
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
import pandas as pd
import yaml

from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize

from path_planning.py_mammal_paths import (
    DEFAULT_OUTPUT_DIR as MAMMAL_PATHS_DEFAULT_OUTPUT_DIR,
    generate_mammal_csv_paths, load_generated_mammal_paths,
)
from path_planning.py_pymoo_config import AdaptiveCrossover, AdaptiveMutation
from path_planning.py_route_ga import (
    BaselineCurve, LocalProjector, RouteOffsetProblem,
    load_baseline_curve, local_halfwidths_m, project_geom_to_xy,
)

from pathlib import Path as Path2


def find_src_dir(start_path: Path2) -> Path2:
    current = start_path.resolve()
    while current != current.parent:
        candidate = current / 'src'
        if candidate.exists() and candidate.is_dir():
            return candidate
        current = current.parent
    raise FileNotFoundError("Could not locate a 'src' directory.")


GEODESIC = Geod(ellps='WGS84')
base_directory = find_src_dir(Path2(__file__))

LATCHED_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
)


class NavigateSystem(Node):
    """
    v2 — GA-based lateral-offset route optimization (see py_route_ga.py),
    searching optimization_config.yaml's route_optimization.num_control_points
    lateral offsets along the fixed baseline route against real sighting-driven mammal paths
    (py_mammal_paths.py); speed is optimized separately by v2's speed
    optimizer. Compare with v1/src/path_planning's py_navigation_system.py
    (v1), which runs OMPL route optimization instead and publishes a
    time-based /ETA that the v2 model has no use for (v2's schedule is an
    output of the chosen speeds, not a fixed input).
    """

    def __init__(self):
        super().__init__('navigate_system')
        self.setup_logger()

        self.repo_root = base_directory.parent.parent
        _vcfg_path = self.repo_root / 'config' / 'voyage_config.yaml'
        with open(_vcfg_path, 'r') as _f:
            _vcfg = yaml.safe_load(_f)
        self._vcfg = _vcfg
        # GA-tuning parameters (route_optimization, mammal_paths) live in their
        # own file, separate from voyage_config.yaml's ship/route/voyage terms.
        _ocfg_path = self.repo_root / 'config' / 'optimization_config.yaml'
        with open(_ocfg_path, 'r') as _f:
            _ocfg = yaml.safe_load(_f)
        self._ocfg = _ocfg
        self.case_study = self.repo_root / _vcfg['route']['waypoints_csv']
        self.num_waypoints_target = int(_ocfg.get('route_optimization', {}).get('num_waypoints', 30))

        self.ship_start_state = State()
        self.ship_end_state = State()
        self.ship_optimized_waypoints = Path()

        self.shoreline_polygons = []
        self.shiplane_polygons = []

        self.bb_buffer = float(_ocfg.get('route_optimization', {}).get('bbox_buffer_deg', 1.0))
        self.bb_max_lat = self.bb_min_lat = self.bb_max_long = self.bb_min_long = 0.0

        # Run directory — created by Start_MUTE.sh (tools/make_run_dir.py)
        # before any node starts.
        run_dir_env = os.environ.get('MUTE_RUN_DIR')
        if not run_dir_env:
            raise RuntimeError(
                'MUTE_RUN_DIR not set — the run directory must be created by '
                'Start_MUTE.sh (tools/make_run_dir.py) before this node starts.')
        self.run_dir = Path2(run_dir_env)
        self.waypoints_saved = False
        self._voyage_data = None  # downsampled rows actually used as GA waypoints

        self.load_voyage_definition(self.case_study)
        self.get_bounding_box(self.bb_buffer)

        # Services provided to other nodes
        self.create_service(StateService, 'ship_start_state_service',
                            self.handle_ship_start_state_service)
        self.create_service(StateService, 'ship_end_state_service',
                            self.handle_ship_end_state_service)
        self.create_service(BoundsService, 'bounds_service',
                            self.handle_bounds_service)

        # Publisher — latched: the waypoint list is fixed and never changes in v2,
        # so late-joining subscribers (ship, speed_optimizer) still get it.
        self.ship_optimized_waypoints_publisher = self.create_publisher(
            Path, 'ship_optimized_waypoints', LATCHED_QOS)
        self.nav_ready_publisher = self.create_publisher(Bool, '/nav_ready', LATCHED_QOS)

        # Get polygons from environment node
        self.shoreline_client = self.create_client(PolygonService, 'shoreline_service')
        while not self.shoreline_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('ShorelineService not available, waiting...')
        self.get_polygon_service_response(self.shoreline_client, 'shoreline',
                                          'shoreline_polygons')

        self.shiplane_client = self.create_client(PolygonService, 'shiplane_service')
        while not self.shiplane_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('ShiplaneService not available, waiting...')
        self.get_polygon_service_response(self.shiplane_client, 'shiplane',
                                          'shiplane_polygons')

        self.check_ship_states_in_lane()

        # GA-optimize the route against real sighting-driven mammal paths
        # before publishing — replaces the old "publish the fixed downsample
        # immediately" behaviour. This blocks node startup (same synchronous
        # style the polygon-service calls above already use) for however
        # long the GA takes; early stopping (route_optimization.early_stop_*
        # in voyage_config.yaml) keeps that bounded once the population
        # converges rather than always burning the full n_gen budget.
        self.run_route_optimization()

        self.ship_optimized_waypoints_publisher.publish(self.ship_optimized_waypoints)
        self.save_waypoints_and_signal()

    def setup_logger(self):
        self.get_logger().info(
            'Navigation Node started (v2 — GA-based lateral-offset route optimization).')

    # ------------------------------------------------------------------
    # Service handlers
    # ------------------------------------------------------------------

    def handle_ship_start_state_service(self, request, response):
        response.state = self.ship_start_state
        return response

    def handle_ship_end_state_service(self, request, response):
        response.state = self.ship_end_state
        return response

    def handle_bounds_service(self, request, response):
        response.max_lat = self.bb_max_lat
        response.min_lat = self.bb_min_lat
        response.max_lon = self.bb_max_long
        response.min_lon = self.bb_min_long
        return response

    # ------------------------------------------------------------------
    # Ready handshake
    # ------------------------------------------------------------------

    def save_waypoints_and_signal(self):
        if self.waypoints_saved:
            return
        self.waypoints_saved = True
        try:
            # Built from the published waypoints themselves (the optimized
            # route), not self._voyage_data (the pre-optimization baseline
            # downsample) — keeps this CSV and the ship_optimized_waypoints
            # topic in agreement by construction.
            waypoints = [{'latitude': wp.latitude, 'longitude': wp.longitude}
                        for wp in self.ship_optimized_waypoints.waypoints]
            pd.DataFrame(waypoints).to_csv(
                str(self.run_dir / 'waypoints.csv'), index=False)
            self.get_logger().info(f'Saved waypoints to {self.run_dir}')
        except Exception as e:
            self.get_logger().error(f'Failed to save waypoints: {e}')

        msg = Bool()
        msg.data = True
        self.nav_ready_publisher.publish(msg)
        self.get_logger().info('Published /nav_ready.')

    # ------------------------------------------------------------------
    # Voyage definition
    # ------------------------------------------------------------------

    def _downsample_indices(self, n_rows: int, n_target: int) -> list:
        """Evenly-spaced row indices spanning the full route, always keeping the
        first and last row so ship start/end position is unaffected."""
        if n_target <= 1 or n_rows <= n_target:
            return list(range(n_rows))
        step = (n_rows - 1) / (n_target - 1)
        return sorted({round(i * step) for i in range(n_target)})

    def load_voyage_definition(self, file_path):
        try:
            voyage_data = pd.read_csv(file_path, header=None)
            if len(voyage_data.columns) < 4:
                self.get_logger().error('CSV has insufficient columns.')
                return

            idx = self._downsample_indices(len(voyage_data), self.num_waypoints_target)
            voyage_data = voyage_data.iloc[idx].reset_index(drop=True)
            self._voyage_data = voyage_data

            start_row = voyage_data.iloc[0]
            end_row   = voyage_data.iloc[-1]
            self.ship_start_state = self._make_state(start_row[3], start_row[2])
            self.ship_end_state   = self._make_state(end_row[3],   end_row[2])

            waypoints = [
                HelperPosition(latitude=row[3], longitude=row[2], depth=0.0)
                for _, row in voyage_data.iterrows()
            ]
            self.ship_optimized_waypoints.waypoints = waypoints
            self.get_logger().info(f'Loaded {len(waypoints)} fixed waypoints '
                                    f'(downsampled from case study).')

        except FileNotFoundError:
            self.get_logger().error(f'CSV not found: {file_path}')
        except pd.errors.EmptyDataError:
            self.get_logger().error('CSV is empty.')
        except Exception as e:
            self.get_logger().error(f'Error loading voyage: {e}')

    def _make_state(self, lat, lon):
        return State(
            position=HelperPosition(latitude=lat, longitude=lon, depth=0.0),
            angle=HeadingAngle(heading=0.0),
            speed=0.0,
        )

    def get_bounding_box(self, buffer=1.0):
        s_lat = self.ship_start_state.position.latitude
        s_lon = self.ship_start_state.position.longitude
        e_lat = self.ship_end_state.position.latitude
        e_lon = self.ship_end_state.position.longitude
        self.bb_max_lat  = max(s_lat, e_lat) + buffer
        self.bb_min_lat  = min(s_lat, e_lat) - buffer
        self.bb_max_long = max(s_lon, e_lon) + buffer
        self.bb_min_long = min(s_lon, e_lon) - buffer
        self.get_logger().info(
            f'Bounding box: lat [{self.bb_min_lat:.3f}, {self.bb_max_lat:.3f}], '
            f'lon [{self.bb_min_long:.3f}, {self.bb_max_long:.3f}]')

    def check_ship_states_in_lane(self):
        start_pt = Point(self.ship_start_state.position.longitude,
                         self.ship_start_state.position.latitude)
        end_pt   = Point(self.ship_end_state.position.longitude,
                         self.ship_end_state.position.latitude)
        if not any(p.contains(start_pt) for p in self.shiplane_polygons):
            self.get_logger().error('Start state outside shipping lane.')
            raise RuntimeError('Start state outside shipping lane.')
        if not any(p.contains(end_pt) for p in self.shiplane_polygons):
            self.get_logger().error('End state outside shipping lane.')
            raise RuntimeError('End state outside shipping lane.')

    # ------------------------------------------------------------------
    # Route optimization
    # ------------------------------------------------------------------

    def run_route_optimization(self):
        """
        GA-optimize lateral offsets along the baseline route against real
        sighting-driven mammal paths, replacing self.ship_optimized_waypoints
        (previously the fixed downsample) with the optimized route. See
        py_route_ga.py for the algorithm and sandbox/route_ga_test for the
        design history/validation behind it.
        """
        opt_cfg = self._ocfg.get('route_optimization', {})
        mp_cfg = self._ocfg.get('mammal_paths', {})
        log = self.get_logger()

        nominal_speed_mps = max(float(self._voyage_data[1].mean()) * 0.514444, 0.001)

        projector = LocalProjector(
            ref_lat=self.ship_start_state.position.latitude,
            ref_lon=self.ship_start_state.position.longitude,
        )
        # Re-read the baseline CSV at full resolution — independent of
        # self._voyage_data's coarser num_waypoints_target downsample (used
        # only for the GA's own control/eval points below). baseline.s ends
        # up holding every original baseline point's arc-length fraction,
        # which the dense decode after the GA converges uses directly to
        # publish at full resolution instead of num_waypoints_target.
        curve_lats, curve_lons, _ = load_baseline_curve(str(self.case_study))
        baseline = BaselineCurve(curve_lats, curve_lons, projector)
        log.info(f'Route optimization: baseline length {baseline.total_length_m / 1852.0:.1f} NM, '
                 f'nominal speed {nominal_speed_mps:.2f} m/s')

        lane_union = unary_union(self.shiplane_polygons.values)
        lane_union_xy = project_geom_to_xy(lane_union, projector)

        # --- Control points + per-point corridor half-widths --------------------
        num_control_points = int(opt_cfg.get('num_control_points', self.num_waypoints_target))
        control_s_full = np.linspace(0.0, 1.0, num_control_points)
        control_s_free = control_s_full[1:-1]

        hw_neg, hw_pos = [], []
        for s in control_s_free:
            anchor = baseline.xy_at_s(np.array([s]))
            anchor = (anchor[0][0], anchor[1][0])
            normal = baseline.normal_at_s(np.array([s]))
            normal = (normal[0][0], normal[1][0])
            neg, pos = local_halfwidths_m(anchor, normal, lane_union_xy)
            hw_neg.append(neg)
            hw_pos.append(pos)
        hw_neg, hw_pos = np.array(hw_neg), np.array(hw_pos)

        # --- Real, sighting-driven mammal paths ---------------------------------
        nominal_time_min = int(np.ceil(baseline.total_length_m / nominal_speed_mps / 60.0))
        sighting_yaml = self.repo_root / mp_cfg.get('sighting_yaml', 'config/sighting.yaml')
        mammals_config_path = generate_mammal_csv_paths(
            sighting_yaml=sighting_yaml, output_dir=MAMMAL_PATHS_DEFAULT_OUTPUT_DIR,
            n_steps=nominal_time_min + 10, n_samples=int(mp_cfg.get('n_samples', 1000)),
            logger=log,
        )
        mammal_entries = load_generated_mammal_paths(mammals_config_path, nominal_time_min)
        mammal_names = [name for name, _, _ in mammal_entries]
        mammal_paths = [(lats, lons) for _, lats, lons in mammal_entries]
        log.info(f'Generated {len(mammal_entries)} mammal path(s) from {sighting_yaml}')

        # --- TL model -------------------------------------------------------------
        tl_model_choice = opt_cfg.get('tl_model', 'full')
        rbf_dir = base_directory / 'noise_propagation_model' / 'noise_propagation_model' / 'models' / 'RBF'
        if tl_model_choice == 'light':
            from noise_propagation_model.models.RBF.utils2 import RBFInterpolatorCustom
            tl_model = RBFInterpolatorCustom.import_model(str(rbf_dir / 'model_single_freq'))
        else:
            from noise_propagation_model.models.RBF.utils_rbf import RBFInterpolatorCustom
            tl_model = RBFInterpolatorCustom.import_model(str(rbf_dir / 'model'))

        # --- GA problem -------------------------------------------------------------
        output_s = np.linspace(0.0, 1.0, self.num_waypoints_target)
        problem = RouteOffsetProblem(
            baseline=baseline, projector=projector,
            control_s_free=control_s_free, halfwidths_neg=hw_neg, halfwidths_pos=hw_pos,
            output_s=output_s, nominal_speed_mps=nominal_speed_mps,
            mammal_paths=mammal_paths, tl_model=tl_model, lane_union=lane_union_xy,
            lane_penalty_weight=float(opt_cfg.get('lane_penalty_weight', 0.02)),
            offset_margin=float(opt_cfg.get('offset_margin', 0.85)),
            mammal_regression_penalty_weight=float(opt_cfg.get('mammal_regression_penalty', 0.1)),
        )

        zero_row = np.zeros((1, len(control_s_free)))
        base_mammal_tl, base_violation = problem.evaluate_components(zero_row)
        base_mammal_tl = base_mammal_tl[0]
        problem.active_mammal_idx = int(np.argmin(base_mammal_tl))
        log.info(f'Baseline route (zero offset): lane_violation={base_violation[0]:.1f} m')
        for name, tl in zip(mammal_names, base_mammal_tl):
            log.info(f'  {name}: worst-case TL={tl:.2f}')

        pop_size = int(opt_cfg.get('pop_size', 100))
        n_gen = int(opt_cfg.get('n_gen', 600))
        seed = int(opt_cfg.get('seed', 42))
        np.random.seed(seed)

        jitter = np.random.uniform(-0.3, 0.3, size=(pop_size - 1, len(control_s_free)))
        jitter = jitter * np.minimum(hw_neg, hw_pos)[np.newaxis, :]
        sampling = np.vstack([zero_row, np.clip(jitter, problem.xl, problem.xu)])

        mammal_switch_interval = int(opt_cfg.get('mammal_switch_interval', 10))
        algorithm = GA(
            pop_size=pop_size, eliminate_duplicates=True, sampling=sampling,
            mutation=AdaptiveMutation(
                initial_rate=float(opt_cfg.get('adaptive_mutation_initial', 0.3)),
                final_rate=float(opt_cfg.get('adaptive_mutation_final', 0.01)), n_gen=n_gen),
            crossover=AdaptiveCrossover(
                initial_rate=float(opt_cfg.get('adaptive_crossover_initial', 0.95)),
                final_rate=float(opt_cfg.get('adaptive_crossover_final', 0.7)), n_gen=n_gen),
        )

        early_stop_window = int(opt_cfg.get('early_stop_window', 5))
        early_stop_tol = float(opt_cfg.get('early_stop_tol', 0.01))
        early_stop_min_gen = int(opt_cfg.get('early_stop_min_gen', 50))
        convergence_window = deque(maxlen=early_stop_window)

        def callback(alg):
            X = alg.pop.get('X')
            mammal_tl, violation = problem.evaluate_components(X)

            active = problem.active_mammal_idx
            total, _ = problem.total_cost(mammal_tl, violation, active_idx=active)
            best = int(np.argmin(total))

            if alg.n_gen % 20 == 0 or alg.n_gen == 1:
                # "GA running: gen X / Y" is the exact format simulator/sim.py's
                # optimizer-progress monitor already greps for (originally
                # written for v1 speed_optimization's GA) — reusing it here
                # gets this GA the same live percentage display for free.
                log.info(f'GA running: gen {alg.n_gen} / {n_gen}')
                mammal_str = '  '.join(f'{n}={t:.2f}' for n, t in zip(mammal_names, mammal_tl[best]))
                log.info(f'  gen {alg.n_gen:4d}  active={mammal_names[active]:>8s}  '
                         f'{mammal_str}  violation={violation[best]:.1f} m')

            # Re-focus on the current bottleneck mammal every switch interval,
            # using the running best-ever, so it reflects the true best
            # achieved so far, not a transient dip.
            if alg.n_gen == 1 or alg.n_gen % mammal_switch_interval == 0:
                problem.active_mammal_idx = int(np.argmin(problem.mammal_running_best))

            # Early stopping: once the best total fitness barely moves across
            # early_stop_window consecutive cycles, past early_stop_min_gen,
            # further generations aren't buying anything.
            if alg.n_gen % mammal_switch_interval == 0:
                convergence_window.append(total[best])
                if (alg.n_gen >= early_stop_min_gen
                        and len(convergence_window) == convergence_window.maxlen):
                    spread = max(convergence_window) - min(convergence_window)
                    if spread < early_stop_tol:
                        log.info(f'  Early stop at gen {alg.n_gen}: best total fitness spread '
                                 f'{spread:.5f} < {early_stop_tol} over last '
                                 f'{convergence_window.maxlen} cycles')
                        alg.termination.force_termination = True

            # Refresh every surviving individual's cached F under whatever the
            # objective (active mammal / running-best thresholds) is heading
            # into the next generation — otherwise pymoo's survival step
            # would compare some individuals' stale F (computed against an
            # earlier, looser regression threshold) directly against fresh
            # ones judged against the current, tighter threshold.
            fresh_total, _ = problem.total_cost(mammal_tl, violation)
            alg.pop.set('F', fresh_total.reshape(-1, 1))

        log.info(f'Running route optimization GA: pop_size={pop_size}, n_gen={n_gen}, '
                 f'{len(control_s_free)} free control points ...')
        res = minimize(problem, algorithm, termination=('n_gen', n_gen),
                        callback=callback, seed=seed, verbose=False)

        best_x = res.X
        best_mammal_tl, best_violation = problem.evaluate_components(best_x[np.newaxis, :])
        best_mammal_tl, best_violation = best_mammal_tl[0], best_violation[0]
        log.info(f'Optimized route (lane_violation={best_violation:.1f} m):')
        for name, base_tl, opt_tl in zip(mammal_names, base_mammal_tl, best_mammal_tl):
            log.info(f'  {name}: {base_tl:.2f} -> {opt_tl:.2f}  (delta {opt_tl - base_tl:+.2f})')

        # Publish at full baseline resolution (baseline.s — every original
        # baseline point's own arc-length fraction), not num_waypoints_target
        # (output_s, used only for GA fitness eval above). Same fitted offset
        # spline, just evaluated more densely — a one-time cost, not paid
        # per-generation.
        dense_lat, dense_lon, _, _ = problem.decode_at(best_x, baseline.s)
        self.ship_optimized_waypoints.waypoints = [
            HelperPosition(latitude=float(lat), longitude=float(lon), depth=0.0)
            for lat, lon in zip(dense_lat, dense_lon)
        ]
        log.info(f'Published {len(dense_lat)} full-resolution waypoints '
                 f'(GA searched {len(control_s_free)} free control points, '
                 f'evaluated fitness at {self.num_waypoints_target}).')

    # ------------------------------------------------------------------
    # Polygon service helper
    # ------------------------------------------------------------------

    def get_polygon_service_response(self, client, service_name, polygons_attribute):
        request = PolygonService.Request()
        request.min_box_edge.latitude  = self.bb_min_lat
        request.min_box_edge.longitude = self.bb_min_long
        request.max_box_edge.latitude  = self.bb_max_lat
        request.max_box_edge.longitude = self.bb_max_long
        future = client.call_async(request)
        while rclpy.ok():
            rclpy.spin_once(self)
            if future.done():
                if future.result() is not None:
                    result = future.result()
                    polygons = []
                    starts = list(result.polygon_starts)
                    for k, start_index in enumerate(starts):
                        end_index = (starts[k + 1] if k + 1 < len(starts)
                                     else len(result.latitudes))
                        pts = [(result.longitudes[i], result.latitudes[i])
                               for i in range(start_index, end_index)]
                        if len(pts) > 2:
                            polygons.append(Polygon(pts))
                    setattr(self, polygons_attribute, gpd.GeoSeries(polygons))
                    self.get_logger().info(
                        f'Received {service_name}: '
                        f'{len(getattr(self, polygons_attribute))} polygons.')
                else:
                    self.get_logger().error(
                        f'{service_name} call failed: {future.exception()}')
                break


def main(args=None):
    rclpy.init(args=args)
    navig_obj = NavigateSystem()
    rclpy.spin(navig_obj)
    navig_obj.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
