import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from custom_interfaces.msg import Path, ShipInfo
from custom_interfaces.srv import BoundsService
from std_msgs.msg import String, Bool
from pyproj import Geod
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize

import yaml
import json
import pandas as pd
from datetime import datetime
import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless — no display needed in container
import matplotlib.pyplot as plt

from environment.py_polyshp import Polyshp

from speed_optimization.py_pymoo_config import SpeedOptimizationProblem, SpeedOptimizationCallback, AdaptiveMutation, AdaptiveCrossover
from custom_interfaces.msg import State, HelperPosition, HeadingAngle, Path, Speed

from threading import Thread

from pathlib import Path as Path2

def find_src_dir(start_path: Path2) -> Path2:
    current = start_path.resolve()
    while current != current.parent:
        candidate = current / "src"
        if candidate.exists() and candidate.is_dir():
            return candidate
        current = current.parent
    raise FileNotFoundError("Could not find a 'src' directory in any parent directories.")

src_dir = find_src_dir(Path2(__file__))

GEODESIC = Geod(ellps="WGS84")

LATCHED_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST
)


class SpeedOptimizer(Node):
    """
    v2 — one target speed per waypoint, no distance constraint (the route is
    fixed), and a time-penalty term that only applies to arriving later than
    the nominal (baseline-speed) schedule. Compare with v1/src/speed_optimization's
    py_speed_optimizer.py (v1): no /ETA, no interactive 1/2/3 menu (v2 always
    runs the GA once), no checkpoint-resume / simulator-export modes — kept
    deliberately simple for this first version. The GA itself and its seeded
    initial population follow the same shape as v1's, adapted for the new
    decision-variable meaning.
    """

    def __init__(self):
        super().__init__('speed_optimizer_node')
        self.waypoints = []            # downsampled subset actually used as GA decision variables
        self.full_waypoints = []       # full-resolution waypoints as received from path_planning
        self._full_s = None            # cumulative distance (m) of each full_waypoints entry
        self._downsample_idx = []      # indices into full_waypoints chosen as GA control points
        self.speed_num_waypoints = 30  # overwritten from optimization.num_waypoints in load_voyage_definition
        self.case_study = 'Case_3'
        self.TL_model_path = str(src_dir / 'noise_propagation_model' / 'noise_propagation_model' / 'models' / 'RBF' / 'model_single_freq')

        self.simulation_time = 0.0

        self.min_v = None
        self.max_v = None
        self.n_waypoints = 0
        self.optimized_speed = []

        self.verbose_logging = False
        self.has_received_waypoints = False
        self._waypoints_msg_received = False

        self.freq = np.array([12.5, 16, 20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250,
                               315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150,
                               4000, 5000, 6300, 8000, 10000])
        self.ship_type = None
        self.ship_length = None
        self.acc_limit = None
        self.sel_max_weight = None
        self.time_penalty_weight = None

        self.solve_optimization_thread = None
        self.num_gen = 500
        self.problem_ref = None  # set once the GA starts, read by the callback for logging

        # Original (baseline) speeds from CSV — used as the nominal-time reference
        # for the time penalty, and saved for run-directory comparison.
        self.original_speeds = []
        self.nominal_time_hr = None

        # Run directory — created by Start_MUTE.sh (tools/make_run_dir.py)
        # before any node starts.
        run_dir_env = os.environ.get('MUTE_RUN_DIR')
        if not run_dir_env:
            raise RuntimeError(
                'MUTE_RUN_DIR not set — the run directory must be created by '
                'Start_MUTE.sh (tools/make_run_dir.py) before this node starts.')
        self.run_dir = Path2(run_dir_env)
        self.speeds_saved = False
        self._last_problem = None
        self._min_f_values = None
        self._progress_rows = []  # buffered GA progress for ga_progress.csv

        # GA progress (written by callback thread, read by ROS callback thread)
        self.current_gen = 0

        self.load_voyage_definition()

        self.shoreline_polygons = None
        self.get_the_shoreline()

        ######### Publishers
        self.optimized_speed_publisher = self.create_publisher(Speed, 'optimized_speeds', 10)
        self.speed_ready_publisher = self.create_publisher(Bool, '/speed_ready', LATCHED_QOS)

        ######### Subscriptions
        self.mammal_current_states = np.empty((0,), dtype=State)
        self.mammal_motion_configs = {}   # {mammal_index: {motion, csv_path}}

        self.subscribe_to_mammal_topics()

        self.subscription_path = self.create_subscription(
            Path, 'ship_optimized_waypoints',
            self.ship_optimized_waypoints_callback, LATCHED_QOS)
        self.setup_logger()

        self.get_logger().info('Waiting for "ship_optimized_waypoints"...')
        while not self._waypoints_msg_received:
            rclpy.spin_once(self, timeout_sec=1.0)

        self.get_logger().info('Waiting for all mammal states to be received...')
        while any(state is None for state in self.mammal_current_states):
            rclpy.spin_once(self, timeout_sec=1.0)

        self.has_received_waypoints = True
        self.run_speed_optimization()

        ######### Timer
        self.timer = self.create_timer(1.0, self.all_publishers)

    def setup_logger(self):
        self.get_logger().info("Speed Optimizer Node is started! (v2 — waypoint-indexed speeds)")

    def get_the_shoreline(self):
        self.client = self.create_client(BoundsService, 'bounds_service')
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('BoundsService not available, waiting...')
        request = BoundsService.Request()
        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        if future.result() is not None:
            response = future.result()
            self.lat_max = response.max_lat
            self.lat_min = response.min_lat
            self.lon_max = response.max_lon
            self.lon_min = response.min_lon
            self.get_logger().info(
                f"Bounds: lat [{self.lat_min}, {self.lat_max}], lon [{self.lon_min}, {self.lon_max}]")
            self.load_shoreline(self.lat_min, self.lat_max, self.lon_min, self.lon_max)
        else:
            self.get_logger().error('BoundsService call failed')

    def load_shoreline(self, lat_min, lat_max, lon_min, lon_max):
        shoreline_paths = src_dir / "environment" / "shoreline_data"
        shoreline = Polyshp(shoreline_paths)
        self.shoreline_polygons = shoreline.get_polygons(lat_min, lat_max, lon_min, lon_max)

    # --- Ready handshake ---
    def try_save_and_signal(self):
        if self.speeds_saved:
            return
        if len(self.optimized_speed) > 0:
            self.save_speeds_and_signal()

    def save_speeds_and_signal(self):
        if self.speeds_saved:
            return
        self.speeds_saved = True

        try:
            pd.DataFrame({'speed_knots': self.original_speeds}).to_csv(
                str(self.run_dir / 'original_speeds.csv'), index=False)
            pd.DataFrame({'speed_knots': list(self.optimized_speed)}).to_csv(
                str(self.run_dir / 'optimized_speeds.csv'), index=False)
            self.get_logger().info(f'Saved speeds to {self.run_dir}')
        except Exception as e:
            self.get_logger().error(f'Failed to save speeds: {e}')

        if self._progress_rows:
            try:
                pd.DataFrame(self._progress_rows,
                             columns=['generation', 'f_min', 'total_time_hr']).to_csv(
                    str(self.run_dir / 'ga_progress.csv'), index=False)
                self.get_logger().info('Saved ga_progress.csv')
            except Exception as e:
                self.get_logger().error(f'Failed to save ga_progress.csv: {e}')

        if self._min_f_values is not None:
            try:
                plt.plot(self._min_f_values)
                plt.xlabel('Generation')
                plt.ylabel('Min F')
                plt.title('Convergence Plot')
                plt.savefig(str(self.run_dir / 'speed_opt_convergence.png'))
                plt.close()
            except Exception as e:
                self.get_logger().error(f'Failed to save convergence plot: {e}')

        msg = Bool()
        msg.data = True
        self.speed_ready_publisher.publish(msg)
        self.get_logger().info('Published /speed_ready.')

    # --- Publishing ---
    def all_publishers(self):
        if len(self.optimized_speed) > 0:
            msg = Speed()
            msg.opt_speeds = list(self.optimized_speed)
            self.optimized_speed_publisher.publish(msg)

    def load_voyage_definition(self):
        try:
            voyage_config_path = src_dir.parent.parent / 'config' / 'voyage_config.yaml'
            with open(voyage_config_path, 'r') as f:
                vcfg = yaml.safe_load(f)
            # GA-tuning parameters (speed_optimization.*) live in their own
            # file, separate from voyage_config.yaml's ship/route/voyage terms.
            opt_config_path = src_dir.parent.parent / 'config' / 'optimization_config.yaml'
            with open(opt_config_path, 'r') as f:
                ocfg = yaml.safe_load(f)

            csv_file_path = src_dir.parent.parent / vcfg['route']['waypoints_csv']
            ship = vcfg['ship']
            self.ship_type   = ship.get('type', 'Unknown')
            self.ship_length = float(ship.get('length_ft', 0.0))
            self.min_v       = float(ship.get('min_speed_kn', 0.0))
            self.max_v       = float(ship.get('max_speed_kn', 0.0))
            self.acc_limit   = float(ship.get('acceleration_limit_kn_per_hr', 1.5))
            self.sel_max_weight = float(ocfg.get('speed_optimization', {}).get('sel_max_weight', 0.75))
            self.time_penalty_weight = float(
                ocfg.get('speed_optimization', {}).get('time_penalty_weight', 10.0))
            self.speed_num_waypoints = int(ocfg.get('speed_optimization', {}).get('num_waypoints', 30))
            self.get_logger().info(
                f"Ship: Type={self.ship_type}, Length={self.ship_length} ft, "
                f"Speed=[{self.min_v}, {self.max_v}] kn, Acc limit={self.acc_limit} kn/hr, "
                f"SEL max weight={self.sel_max_weight}, Time penalty weight={self.time_penalty_weight} "
                f"(from voyage_config.yaml/optimization_config.yaml). Note: v2 ignores "
                f"schedule_slack_hr/dist_tolerance_nm — those are v1-only concepts (v1 has a fixed "
                f"time budget and a distance constraint; v2 has a fixed route and a free time budget).")

            voyage_data = pd.read_csv(csv_file_path, header=None)
            if len(voyage_data.columns) < 4:
                self.get_logger().error("CSV has insufficient columns.")
                return

            # Full baseline resolution, no downsampling — path_planning now
            # publishes waypoints at this same full resolution (see
            # optimization_config.yaml's route_optimization.num_waypoints
            # comment), so this stays row-for-row comparable with
            # optimized_speeds.csv for the viz dashboard without needing to
            # match anyone's GA-tractable working resolution.
            self.original_speeds = voyage_data.iloc[:, 1].tolist()
            # nominal_time_hr uses the full-resolution baseline for accuracy —
            # it's just a scalar reference for the time penalty, not tied to
            # the GA's decision-variable granularity.
            self.nominal_time_hr = self._compute_nominal_time_hr(voyage_data)
            self.get_logger().info(
                f"Voyage definition loaded. Nominal (baseline-speed) time: "
                f"{self.nominal_time_hr:.2f} hr.")

        except FileNotFoundError as e:
            self.get_logger().error(f"File not found: {e}")
            raise SystemExit("Terminating.")
        except pd.errors.EmptyDataError:
            self.get_logger().error("CSV empty or invalid.")
            raise SystemExit("Terminating.")
        except yaml.YAMLError as e:
            self.get_logger().error(f"YAML parse error: {e}")
            raise SystemExit("Terminating.")

    def _downsample_indices_by_distance(self, waypoints, n_target: int):
        """Pick n_target indices from `waypoints`, evenly spaced by cumulative
        geodesic distance along the route — not raw row index. The route's
        point density is uneven (inherited from the baseline CSV), so
        index-based spacing would give wildly uneven physical spacing between
        GA decision variables. Always keeps the first and last point. Returns
        (indices, cumulative_distance_m for every point in `waypoints`) — the
        caller needs the latter again later, to upsample the optimized speeds
        back out to full resolution.
        """
        n_rows = len(waypoints)
        lats = np.array([wp.latitude for wp in waypoints])
        lons = np.array([wp.longitude for wp in waypoints])
        if n_rows > 1:
            _, _, seg = GEODESIC.inv(lons[:-1], lats[:-1], lons[1:], lats[1:])
            cum_dist = np.concatenate([[0.0], np.cumsum(seg)])
        else:
            cum_dist = np.zeros(n_rows)

        if n_target <= 1 or n_rows <= n_target or cum_dist[-1] <= 0:
            return list(range(n_rows)), cum_dist

        target_dist = np.linspace(0.0, cum_dist[-1], n_target)
        idx = sorted({int(np.argmin(np.abs(cum_dist - td))) for td in target_dist})
        return idx, cum_dist

    def _compute_nominal_time_hr(self, voyage_data) -> float:
        """Total voyage time (hr) if the ship followed the original per-waypoint
        speeds exactly — the reference the time penalty measures overage against."""
        lons = voyage_data.iloc[:, 2].values
        lats = voyage_data.iloc[:, 3].values
        speeds_kn = voyage_data.iloc[:, 1].values
        total_hr = 0.0
        for i in range(1, len(lons)):
            _, _, dist_m = GEODESIC.inv(lons[i - 1], lats[i - 1], lons[i], lats[i])
            dist_nm = dist_m * 0.000539957
            avg_speed = max((speeds_kn[i - 1] + speeds_kn[i]) / 2.0, 1e-3)
            total_hr += dist_nm / avg_speed
        return total_hr

    def subscribe_to_mammal_topics(self):
        pattern = re.compile(r'^/m\d.*state$')
        while rclpy.ok():
            topics = self.get_topic_names_and_types()
            mammal_topics = [name for name, _ in topics if pattern.match(name)]
            if mammal_topics:
                self.get_logger().info(f"Found mammal topics: {mammal_topics}")
                _env_confirm = os.environ.get('MUTE_OPT_CONFIRM_TOPICS', '').strip()
                if _env_confirm:
                    user_input = 'y'
                    print("Process these topics? (y/n): y  [auto]")
                else:
                    user_input = input("Process these topics? (y/n): ").strip().lower()
                if user_input == 'y':
                    self.mammal_current_states = np.empty((len(mammal_topics),), dtype=State)
                    for i, topic in enumerate(mammal_topics):
                        self.create_subscription(
                            State, topic,
                            lambda msg, index=i: self.mammal_state_callback(msg, index),
                            10)
                        config_topic = topic.replace('_state', '_motion_config')
                        self.create_subscription(
                            String, config_topic,
                            lambda msg, index=i: self.mammal_motion_config_callback(msg, index),
                            LATCHED_QOS)
                    break
                else:
                    self.get_logger().info("Retrying...")
            else:
                self.get_logger().warn("No mammal topics found. Retrying...")
            rclpy.spin_once(self, timeout_sec=1.0)

    def ship_optimized_waypoints_callback(self, msg):
        # Latched publisher — this fires exactly once. Mammal states may still be
        # arriving asynchronously at this point, so just record the waypoints here;
        # the __init__ spin loop separately waits for mammal readiness before
        # actually triggering the GA (see run_speed_optimization() call site).
        if self._waypoints_msg_received:
            return
        self._waypoints_msg_received = True
        self.full_waypoints = msg.waypoints
        self._downsample_idx, self._full_s = self._downsample_indices_by_distance(
            self.full_waypoints, self.speed_num_waypoints)
        self.waypoints = [self.full_waypoints[i] for i in self._downsample_idx]
        self.n_waypoints = len(self.waypoints)
        self.get_logger().info(
            f'Received {len(self.full_waypoints)} full-resolution waypoints, '
            f'downsampled to {self.n_waypoints} for the speed GA.')

    def run_speed_optimization(self):
        try:
            self.get_logger().info(
                f"Starting GA: {self.num_gen} generations, {self.n_waypoints} waypoints")
            self.solve_optimization_thread = Thread(target=self.optimize_speed)
            self.solve_optimization_thread.start()
        except Exception as e:
            self.get_logger().error(f"Error starting optimization thread: {e}")

    def _build_seeded_population(self, problem, pop_size):
        """
        Seed the GA's initial population around the original per-waypoint speed
        profile, same rationale as v1: pure random init can struggle to find a
        good solution in a search space this size, so start from something
        already close to reasonable. Unlike v1, there's no "guaranteed exactly
        feasible" individual to construct here — v2 has no distance constraint,
        so *any* speed profile within [min_v, max_v] is automatically distance-
        feasible (the route is fixed) — only the acceleration constraint can be
        violated, and the original profile (resampled) is usually gentle enough
        to satisfy it already.
        """
        orig = np.array(self.original_speeds, dtype=float)
        if orig.size == self.n_waypoints:
            shaped = orig.copy()
        else:
            src_idx = np.linspace(0, orig.size - 1, self.n_waypoints)
            shaped = np.interp(src_idx, np.arange(orig.size), orig)
        shaped = np.clip(shaped, self.min_v, self.max_v)

        flat_speed = float(np.clip(np.mean(shaped), self.min_v, self.max_v))
        flat = np.full(self.n_waypoints, flat_speed)

        pop = np.tile(shaped, (pop_size, 1))
        pop[0] = flat
        if pop_size > 2:
            rng = np.random.default_rng()
            jitter = rng.uniform(-0.5, 0.5, size=(pop_size - 2, self.n_waypoints))
            pop[2:] = np.clip(shaped + jitter, self.min_v, self.max_v)
        return pop

    def optimize_speed(self):
        if not any(state is not None for state in self.mammal_current_states):
            self.get_logger().warn("No mammal states available — skipping optimization.")
            return

        self.get_logger().info("Running speed optimization.")

        problem = SpeedOptimizationProblem(
            n_waypoints=self.n_waypoints, n_obj=1, n_constr=1,
            xl=self.min_v, xu=self.max_v,
            waypoints=self.waypoints,
            mammal_states=self.mammal_current_states,
            shoreline_polygons=self.shoreline_polygons,
            freq=self.freq,
            ship_type=self.ship_type,
            ship_length=self.ship_length,
            TL_model_path=self.TL_model_path,
            mammal_motion_configs=self.mammal_motion_configs,
            simulation_time_min=self.simulation_time,
            acc_limit=self.acc_limit,
            sel_max_weight=self.sel_max_weight,
            time_penalty_weight=self.time_penalty_weight,
            nominal_time_hr=self.nominal_time_hr,
        )
        self.problem_ref = problem

        callback_obj = SpeedOptimizationCallback(
            export_path=src_dir / 'ship' / 'case_studies' / self.case_study,
            every_n_gen=20,
            initial_gen=0,
            node=self,
            problem=problem,
        )

        adaptive_mutation = AdaptiveMutation(initial_rate=0.3, final_rate=0.01, n_gen=self.num_gen)
        adaptive_crossover = AdaptiveCrossover(initial_rate=0.95, final_rate=0.7, n_gen=self.num_gen)

        pop_size = 20  # production: 200
        sampling = self._build_seeded_population(problem, pop_size=pop_size)

        algorithm = GA(
            pop_size=pop_size,
            eliminate_duplicates=True,
            mutation=adaptive_mutation,
            crossover=adaptive_crossover,
            sampling=sampling
        )

        res = minimize(
            problem, algorithm,
            termination=('n_gen', self.num_gen),
            callback=callback_obj
        )

        self.get_logger().info(f"Optimized speeds (knots): {res.X}")

        # Upsample back to full resolution — same principle as the route
        # optimizer's dense decode: the GA only ever searched/evaluated at
        # self.n_waypoints (coarse, GA-tractable), but the published result
        # must match path_planning's full-resolution waypoint count. Plain
        # linear interpolation over distance, not a spline — it can't
        # overshoot past its two neighboring optimized values, which matters
        # here since speed has a hard [min_v, max_v] bound that a spline
        # could violate between control points; the ship's own
        # acceleration-limited ramping smooths over the rest downstream.
        control_dist = self._full_s[self._downsample_idx]
        self.optimized_speed = list(np.interp(self._full_s, control_dist, res.X))
        self.get_logger().info(
            f'Upsampled optimized speeds from {self.n_waypoints} to '
            f'{len(self.optimized_speed)} (full resolution).')

        self._last_problem = problem
        self._min_f_values = callback_obj.min_f_values
        self._progress_rows = callback_obj.progress_rows

        ready_msg = Bool()
        ready_msg.data = True
        self.speed_ready_publisher.publish(ready_msg)
        self.get_logger().info('Published /speed_ready (GA complete).')

        self.try_save_and_signal()

    def mammal_state_callback(self, msg, index):
        self.mammal_current_states[index] = msg

    def mammal_motion_config_callback(self, msg, index):
        try:
            self.mammal_motion_configs[index] = json.loads(msg.data)
            self.get_logger().info(
                f"Mammal {index} motion config: {self.mammal_motion_configs[index]}")
        except Exception as e:
            self.get_logger().error(f"Failed to parse motion config for mammal {index}: {e}")


def main(args=None):
    rclpy.init(args=args)
    speed_optimizer = SpeedOptimizer()
    try:
        rclpy.spin(speed_optimizer)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        # SIGINT/SIGTERM from Start_MUTE.sh's (v2) teardown can trigger rclpy's own
        # signal handler first, which already shuts the context down — guard the
        # shutdown call below so we don't crash on an already-shut-down context.
        pass
    finally:
        speed_optimizer.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
