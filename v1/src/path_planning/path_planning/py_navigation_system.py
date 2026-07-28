import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from custom_interfaces.msg import State, HelperPosition, HeadingAngle, Path
from custom_interfaces.srv import PolygonService, BoundsService, StateService
from std_msgs.msg import String, Bool
from pyproj import Geod
import geopandas as gpd
from shapely.geometry import Polygon, Point
from threading import Thread
import numpy as np
import os
import re
import yaml
import pandas as pd
from rosgraph_msgs.msg import Clock
import time
import gc

from path_planning.ompl_path2 import OMPLPath, OMPLPathState
from pathlib import Path as Path2

import random
from ompl.util import RNG

import matplotlib
matplotlib.use('Agg')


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
    def __init__(self):
        super().__init__('navigate_system')
        self.setup_logger()

        _vcfg_path = base_directory.parent.parent / 'config' / 'voyage_config.yaml'
        with open(_vcfg_path, 'r') as _f:
            _vcfg = yaml.safe_load(_f)
        # GA-tuning parameters (speed_optimization.schedule_slack_hr) live in
        # their own file, separate from voyage_config.yaml's ship/route/voyage terms.
        _ocfg_path = base_directory.parent.parent / 'config' / 'optimization_config.yaml'
        with open(_ocfg_path, 'r') as _f:
            _ocfg = yaml.safe_load(_f)
        self.case_study = base_directory.parent.parent / _vcfg['route']['waypoints_csv']
        # Extra time budget (minutes) added to the published ETA so the speed optimizer
        # can plan explicit, trackable speed changes across it instead of creating an
        # unplanned "coast to destination" tail past the nominal schedule.
        self.schedule_slack_min = float(_ocfg.get('speed_optimization', {}).get('schedule_slack_hr', 0.0)) * 60.0
        self.export_path = base_directory / 'ship' / 'case_studies' / 'Case_3'
        self.TL_model_path = (base_directory / 'noise_propagation_model'
                              / 'noise_propagation_model' / 'models' / 'RBF' / 'model')

        self.verbose_logging = False
        self.ompl_path_state = None
        self.ompl_path = None
        RNG.setSeed(42)
        random.seed(42)

        self.ship_start_state = State()
        self.ship_end_state = State()
        # Snapshot of mammal states taken at startup — not updated live
        self.mammal_initial_states = []

        self.ship_optimized_waypoints = Path()
        self.num_ompl_sol = 0
        self.ompl_runtime = 120.0
        self.solve_ompl_thread = None
        self.skip_process = None
        self.optimize_once = False

        self.ETA = None
        self.shoreline_polygons = []
        self.shiplane_polygons = []

        self.bb_buffer = 1
        self.bb_max_lat = self.bb_min_lat = self.bb_max_long = self.bb_min_long = 0.0

        self.run_dir = None
        self.waypoints_saved = False

        self.load_voyage_definition(self.case_study)
        self.geting_ompl_boundingbox(self.bb_buffer)

        # Services provided to other nodes
        self.create_service(StateService, 'ship_start_state_service',
                            self.handle_ship_start_state_service)
        self.create_service(StateService, 'ship_end_state_service',
                            self.handle_ship_end_state_service)
        self.create_service(BoundsService, 'bounds_service',
                            self.handle_bounds_service)

        # Publishers
        self.ship_optimized_waypoints_publisher = self.create_publisher(
            Path, 'ship_optimized_waypoints', 10)
        self.ETA_publisher = self.create_publisher(Clock, 'ETA', 10)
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

        # Run directory from ship node (latched — ship publishes this at startup)
        self.run_dir_sub = self.create_subscription(
            String, '/run_directory', self.run_directory_callback, LATCHED_QOS)

        # Start publishing ETA immediately — mammal nodes block on this topic at startup
        self.solving_timer = self.create_timer(1.0, self.all_publishers)

    def setup_logger(self):
        self.get_logger().info('Navigation Node started.')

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
    # Run directory / ready handshake
    # ------------------------------------------------------------------

    def run_directory_callback(self, msg):
        self.run_dir = Path2(msg.data)
        self.get_logger().info(f'Received run directory: {self.run_dir}')
        self.try_save_and_signal()

    def try_save_and_signal(self):
        if self.run_dir is None or self.waypoints_saved:
            return
        if len(self.ship_optimized_waypoints.waypoints) > 0:
            self.save_waypoints_and_signal()

    def save_waypoints_and_signal(self):
        if self.waypoints_saved:
            return
        self.waypoints_saved = True
        try:
            voyage_data = pd.read_csv(self.case_study, header=None)
            original = [{'latitude': row[3], 'longitude': row[2]}
                        for _, row in voyage_data.iterrows()]
            pd.DataFrame(original).to_csv(
                str(self.run_dir / 'original_waypoints.csv'), index=False)

            optimized = [{'latitude': wp.latitude, 'longitude': wp.longitude}
                         for wp in self.ship_optimized_waypoints.waypoints]
            pd.DataFrame(optimized).to_csv(
                str(self.run_dir / 'optimized_waypoints.csv'), index=False)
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

    def load_voyage_definition(self, file_path):
        try:
            voyage_data = pd.read_csv(file_path, header=None)
            if len(voyage_data.columns) < 4:
                self.get_logger().error('CSV has insufficient columns.')
                return

            start_row = voyage_data.iloc[0]
            end_row   = voyage_data.iloc[-1]
            self.ship_start_state = self._make_state(start_row[3], start_row[2])
            self.ship_end_state   = self._make_state(end_row[3],   end_row[2])
            self.nominal_speed_mps = max(
                (voyage_data.iloc[:, 1] * 0.514444).mean(), 0.001)
            nominal_eta = self.compute_lag_time_case_study(voyage_data)
            self.ETA = nominal_eta + int(round(self.schedule_slack_min))
            self.get_logger().info(
                f'Voyage loaded. Nominal ETA={nominal_eta} min + '
                f'{self.schedule_slack_min:.0f} min schedule slack = {self.ETA} min published '
                f'(nominal speed {self.nominal_speed_mps:.2f} m/s).')

            print('\nChoose an option:')
            print('(1) Run the case study')
            print('(2) Optimize the case study')
            print('(3) Optimize the case study only ONCE')
            _env_mode = os.environ.get('MUTE_PATHPLAN_MODE', '').strip()
            user_choice = _env_mode if _env_mode else input('Enter your choice (1/2/3): ').strip()

            if user_choice == '1':
                self.skip_process = True
                waypoints = [
                    HelperPosition(latitude=row[3], longitude=row[2], depth=0.0)
                    for _, row in voyage_data.iterrows()
                ]
                self.ship_optimized_waypoints.waypoints = waypoints
                self.get_logger().info(
                    f'Loaded {len(waypoints)} waypoints from case study.')
            elif user_choice == '2':
                self.skip_process = False
                self.get_logger().info('Will optimize continuously.')
            elif user_choice == '3':
                self.skip_process = False
                self.optimize_once = True
                self.get_logger().info('Will optimize once.')
            else:
                self.get_logger().warn('Invalid choice — defaulting to option 1.')
                self.skip_process = True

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

    def compute_lag_time_case_study(self, df):
        longitudes = df.iloc[:, 2]
        latitudes  = df.iloc[:, 3]
        velocities_mps = df.iloc[:, 1] * 0.514444
        distances_m = [0.0]
        for i in range(1, len(longitudes)):
            _, _, d = GEODESIC.inv(longitudes[i-1], latitudes[i-1],
                                   longitudes[i],   latitudes[i])
            distances_m.append(d)
        total_dist = sum(distances_m)
        mean_speed = velocities_mps.mean()
        return int(total_dist / max(mean_speed, 0.001) / 60.0)

    def _recompute_eta_from_waypoints(self, waypoints: list) -> int:
        """Recompute ETA in minutes from OMPL waypoints using nominal speed."""
        if len(waypoints) < 2:
            return self.ETA
        total_m = 0.0
        for i in range(1, len(waypoints)):
            _, _, d = GEODESIC.inv(
                waypoints[i-1].longitude, waypoints[i-1].latitude,
                waypoints[i].longitude,   waypoints[i].latitude,
            )
            total_m += d
        return int(total_m / self.nominal_speed_mps / 60.0)

    def geting_ompl_boundingbox(self, buffer=1.0):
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
    # Mammal auto-discovery
    # ------------------------------------------------------------------

    def auto_discover_mammals(self, stable_secs=5.0):
        """Scan for mammal state topics and wait indefinitely until they appear.

        Mirrors the speed optimizer's approach: poll topic names until at least one
        matching topic is found, then wait stable_secs for any further mammals to
        appear before subscribing and snapshotting initial states.
        """
        self.get_logger().info('Scanning for mammal topics (no timeout)...')

        mammal_topics = []
        last_count = 0
        stable_since = None

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.5)
            all_topics = self.get_topic_names_and_types()
            mammal_topics = [name for name, _ in all_topics
                             if re.match(r'^/m\d.*state$', name)]

            if len(mammal_topics) > last_count:
                last_count = len(mammal_topics)
                stable_since = time.time()
                self.get_logger().info(
                    f'Found {last_count} mammal topic(s): {mammal_topics}')

            if (last_count > 0 and stable_since is not None
                    and (time.time() - stable_since) >= stable_secs):
                break

        if not mammal_topics:
            self.get_logger().warn(
                'No mammal topics found — OMPL will run without mammal avoidance.')
            return

        self.get_logger().info(f'Mammal topics stable: {mammal_topics}')

        self._mammal_states_live = [None] * len(mammal_topics)
        for i, topic in enumerate(mammal_topics):
            self.create_subscription(
                State, topic,
                lambda msg, idx=i: self._mammal_state_cb(msg, idx),
                10)

        # Wait indefinitely — mammals publish via a 1s timer, but their __init__
        # may still be loading shoreline polygons when topics first appear
        self.get_logger().info('Waiting for initial state from each mammal...')
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.5)
            if all(s is not None for s in self._mammal_states_live):
                break

        received = sum(1 for s in self._mammal_states_live if s is not None)
        self.get_logger().info(
            f'Snapshotted {received}/{len(mammal_topics)} mammal states.')
        self.mammal_initial_states = [
            s for s in self._mammal_states_live if s is not None
        ]

    def _mammal_state_cb(self, msg, idx):
        self._mammal_states_live[idx] = msg

    # ------------------------------------------------------------------
    # OMPL solve
    # ------------------------------------------------------------------

    def _fallback_to_original_path(self):
        """Load original case study waypoints and signal nav_ready, as if option 1 was chosen."""
        self.get_logger().warn('Falling back to original case study path.')
        try:
            voyage_data = pd.read_csv(self.case_study, header=None)
            waypoints = [
                HelperPosition(latitude=row[3], longitude=row[2], depth=0.0)
                for _, row in voyage_data.iterrows()
            ]
            self.ship_optimized_waypoints.waypoints = waypoints
            self.get_logger().info(
                f'Loaded {len(waypoints)} original waypoints as fallback.')
        except Exception as e:
            self.get_logger().error(f'Fallback path load failed: {e}')
            return
        self.try_save_and_signal()

    def solve_ompl(self):
        """Run OMPL once (or continuously for option 2) in a background thread."""
        if not self.mammal_initial_states:
            self.get_logger().warn(
                'No mammal states available — cannot run OMPL.')
            self._fallback_to_original_path()
            return

        while True:
            # Thread guard: don't stack solves
            self.get_logger().info(
                f'Starting OMPL solve #{self.num_ompl_sol + 1} '
                f'(runtime={self.ompl_runtime:.0f}s) ...')

            try:
                self.ompl_path_state = OMPLPathState(
                    ship_current_state=self.ship_start_state,
                    mammal_current_states=np.array(self.mammal_initial_states),
                    ship_start_state=self.ship_start_state,
                    ship_end_state=self.ship_end_state,
                    bounding_box=[self.bb_min_lat, self.bb_min_long,
                                  self.bb_max_lat, self.bb_max_long],
                    count=self.num_ompl_sol,
                    shipplanes_polygons=self.shiplane_polygons,
                    GEODESIC=GEODESIC,
                    TL_model_path=str(self.TL_model_path),
                    previous_waypoints=self.ship_optimized_waypoints.waypoints,
                )
                self.ompl_path = OMPLPath(
                    max_runtime=self.ompl_runtime,
                    ompl_state=self.ompl_path_state,
                )
            except Exception as e:
                self.get_logger().error(f'OMPL initialisation failed: {e}')
                self._fallback_to_original_path()
                return

            if self.ompl_path.solved:
                self.num_ompl_sol += 1
                # Halve runtime after first solution (for option 2 re-solves)
                if self.num_ompl_sol == 1:
                    self.ompl_runtime = self.ompl_runtime / 2

                distance  = self.ompl_path.distance_from_goal()
                total_cost = self.ompl_path._simple_setup.getSolutionPath().cost(
                    self.ompl_path._simple_setup.getOptimizationObjective()).value()
                self.get_logger().info(
                    f'OMPL solved: cost={total_cost:.4f}, '
                    f'dist_to_goal={distance:.4f} km')

                monetary, dist_nm, days = self.ompl_path.compute_monetary_cost(self.ETA)
                self.get_logger().info(
                    f'Monetary cost: ${monetary:.2f} '
                    f'({dist_nm:.2f} NM, {days:.4f} days)')

                self.ship_optimized_waypoints.waypoints = self.ompl_path.get_waypoints()

                new_eta = self._recompute_eta_from_waypoints(
                    self.ship_optimized_waypoints.waypoints)
                if new_eta != self.ETA:
                    self.get_logger().info(
                        f'ETA updated: {self.ETA} → {new_eta} min '
                        f'(optimized path length differs from baseline)')
                    self.ETA = new_eta

                self.ompl_path.plot_ompl_solution(
                    1.0, self.ship_start_state, np.array(self.mammal_initial_states),
                    waypoints=self.ompl_path.get_waypoints())
                self.ompl_path.plot_convergence(filename='OMPL_convergence.png')
                self.ompl_path.export_waypoints_to_csv(
                    self.ship_optimized_waypoints.waypoints, self.export_path)

                # Signal ship ready after first solution
                self.try_save_and_signal()

                if self.optimize_once or self.skip_process:
                    # Option 3 or option 1 (shouldn't reach here for option 1)
                    break

                self.ompl_path._simple_setup.clear()
                del self.ompl_path
                del self.ompl_path_state
                gc.collect()
                # Option 2: loop and re-solve
            else:
                self.get_logger().error(
                    f'OMPL did not find a solution within {self.ompl_runtime:.0f}s.')
                self._fallback_to_original_path()
                break

    # ------------------------------------------------------------------
    # Publisher timer
    # ------------------------------------------------------------------

    def all_publishers(self):
        msg = Clock()
        msg.clock.sec = self.ETA
        self.ETA_publisher.publish(msg)
        self.ship_optimized_waypoints_publisher.publish(self.ship_optimized_waypoints)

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

    if not navig_obj.skip_process:
        navig_obj.auto_discover_mammals(stable_secs=5.0)
        navig_obj.solve_ompl_thread = Thread(target=navig_obj.solve_ompl, daemon=True)
        navig_obj.solve_ompl_thread.start()

    rclpy.spin(navig_obj)
    navig_obj.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
