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
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless — no display needed in container
import matplotlib.pyplot as plt
from rosgraph_msgs.msg import Clock

from environment.py_polyshp import Polyshp

from matplotlib.path import Path
from matplotlib.patches import PathPatch

from speed_optimization.py_pymoo_config import SpeedOptimizationProblem, SpeedOptimizationCallback, AdaptiveMutation, AdaptiveCrossover
from custom_interfaces.msg import State, HelperPosition, HeadingAngle, Path, Speed
from speed_optimization.py_util import calculate_path_length

from models.jomopans_echo.model import jomopans_model_matrix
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
    def __init__(self):
        super().__init__('speed_optimizer_node')
        self.waypoints = []
        self.case_study = 'Case_3'
        self.skip_process = None
        self.TL_model_path = str(src_dir / 'noise_propagation_model' / 'noise_propagation_model' / 'models' / 'RBF' / 'model_single_freq')
        self.previous_solution_path = str(src_dir / 'ship' / 'case_studies' / 'Case_3' / 'optimal_population_5000.csv')

        self.timestep = 0.15
        self.ETA = None
        self.simulation_time = 0.0
        self.remaining_time = None

        self.min_v = None
        self.max_v = None
        self.path_length = 0.0
        self.n_waypoints = 0
        self.optimized_speed = []

        self.verbose_logging = False
        self.has_received_waypoints = False

        self.freq = np.array([12.5, 16, 20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250,
                               315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150,
                               4000, 5000, 6300, 8000, 10000])
        self.ship_type = None
        self.ship_length = None
        self.acc_limit = None
        self.sel_max_weight = None
        self.dist_tolerance_nm = None

        self.solve_optimization_thread = None
        self.previous_solution_num_gen = 0
        self.previous_population = None
        self.num_gen = 500

        # Original speeds from CSV (stored for run directory export)
        self.original_speeds = []

        # Run directory state
        self.run_dir = None
        self.speeds_saved = False
        self._last_problem = None
        self._min_f_values = None
        self._progress_rows = []  # buffered GA progress for ga_progress.csv

        # Simulator export mode
        self.export_type = 'test'

        # GA progress (written by callback thread, read by ROS callback thread)
        self.current_gen = 0

        # Partial optimization state
        self.start_waypoint_idx = 0
        self.pre_speeds = []

        self.load_voyage_definition(self.case_study)

        self.shoreline_polygons = None
        if not self.skip_process:
            self.get_the_shoreline()

        ######### Publishers
        self.optimized_speed_publisher = self.create_publisher(Speed, 'optimized_speeds', 10)
        self.speed_ready_publisher = self.create_publisher(Bool, '/speed_ready', LATCHED_QOS)

        ######### Subscriptions
        # Subscribe to run directory from ship node (latched)
        self.run_dir_sub = self.create_subscription(
            String, '/run_directory', self.run_directory_callback, LATCHED_QOS)

        if not self.skip_process:
            self.mammal_current_states = np.empty((0,), dtype=State)
            self.mammal_motion_configs = {}   # {mammal_index: {motion, csv_path}}

            self.subscription_ETA = self.create_subscription(
                Clock, 'ETA', self.ETA_callback, 10)

            self.subscribe_to_mammal_topics()

            # input() in subscribe_to_mammal_topics() blocks all spinning, so /ETA
            # may not have been processed yet — spin until it arrives.
            self.get_logger().info('Waiting for /ETA from path planning...')
            while rclpy.ok() and self.ETA is None:
                rclpy.spin_once(self, timeout_sec=0.5)

            self.subscription_path = self.create_subscription(
                Path, 'ship_optimized_waypoints',
                self.ship_optimized_waypoints_callback, 10)
            self.setup_logger()

            self.remaining_time = self.ETA

            self.subscription_clock = self.create_subscription(
                Clock, '/clock', self.get_simulation_time, 10)

            self.get_logger().info('Waiting for "ship_optimized_waypoints"...')
            while not self.has_received_waypoints:
                rclpy.spin_once(self, timeout_sec=1.0)

        ######### Timer
        self.timer = self.create_timer(1.0, self.all_publishers)

    def setup_logger(self):
        self.get_logger().info("Speed Optimizer Node is started!")

    def ETA_callback(self, msg):
        self.ETA = msg.clock.sec / 60.0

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

    # --- Run directory / ready handshake ---
    def run_directory_callback(self, msg):
        self.run_dir = Path2(msg.data)
        self.get_logger().info(f'Received run directory: {self.run_dir}')
        self.try_save_and_signal()

    def try_save_and_signal(self):
        if self.run_dir is None or self.speeds_saved:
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
                             columns=['generation', 'f_min', 'path_diff']).to_csv(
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

        if self._last_problem is not None:
            try:
                self.plot_speeds(self._last_problem, self.optimized_speed)
            except Exception as e:
                self.get_logger().error(f'Failed to save speed plot: {e}')

        msg = Bool()
        msg.data = True
        self.speed_ready_publisher.publish(msg)
        self.get_logger().info('Published /speed_ready.')

    # --- Publishing ---
    def all_publishers(self):
        if self.previous_solution_num_gen >= self.num_gen or self.skip_process:
            msg = Speed()
            msg.opt_speeds = list(self.optimized_speed)
            self.optimized_speed_publisher.publish(msg)

    def load_voyage_definition(self, case_path='Case_1'):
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
            self.dist_tolerance_nm = float(ocfg.get('speed_optimization', {}).get('dist_tolerance_nm', 0.1))
            self.export_type = os.environ.get('MUTE_SOURCE', 'test').strip() or 'test'
            self.get_logger().info(
                f"Ship: Type={self.ship_type}, Length={self.ship_length} ft, "
                f"Speed=[{self.min_v}, {self.max_v}] kn, Acc limit={self.acc_limit} kn/hr, "
                f"SEL max weight={self.sel_max_weight}, Dist tolerance={self.dist_tolerance_nm} NM "
                f"(from voyage_config.yaml), export_type={self.export_type} (from MUTE_SOURCE). "
                f"Note: ETA (read from /ETA) already includes any schedule slack from path_planning.")

            voyage_data = pd.read_csv(csv_file_path, header=None)
            if len(voyage_data.columns) < 4:
                self.get_logger().error("CSV has insufficient columns.")
                return

            # Store original speeds from CSV for run directory export
            self.original_speeds = voyage_data.iloc[:, 1].tolist()

            self.get_logger().info("Voyage definition loaded.")

            print("\nChoose an option:")
            print("(1) Run the case study")
            print("(2) Optimize the case study")
            print("(3) Import the previous pop and run the case study")

            _env_opt = os.environ.get('MUTE_OPT_MODE', '').strip()
            if self.export_type == 'simulator':
                user_choice = '2'
                print(f"Enter your choice (1/2/3): 2  [auto — simulator mode]")
            elif _env_opt:
                user_choice = _env_opt
                print(f"Enter your choice (1/2/3): {user_choice}  [auto]")
            else:
                try:
                    import termios
                    termios.tcflush(sys.stdin, termios.TCIFLUSH)
                except Exception:
                    pass
                import re as _re
                user_choice = _re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', input("Enter your choice (1/2/3): ")).strip()
            if user_choice == '1':
                self.skip_process = True
                self.optimized_speed = self.original_speeds
                self.get_logger().info(f"Loaded {len(self.optimized_speed)} speeds from case study.")
            elif user_choice == '2':
                self.skip_process = False
                ship_state_path = src_dir.parent.parent / 'simulator' / 'ship_state.yaml'
                try:
                    with open(ship_state_path) as _f:
                        _doc = yaml.safe_load(_f)
                    _ship = _doc.get('ship_state') or {}
                    _pos  = _ship.get('position', {}) if _ship else {}
                    self.start_waypoint_idx = int(_pos.get('nearest_waypoint_index', 0))
                    self.get_logger().info(f"Read simulator/ship_state.yaml: current_waypoint={self.start_waypoint_idx}")
                except Exception as _e:
                    self.get_logger().warn(f"Could not read ship_state.yaml ({_e}) — defaulting to full route.")
                    self.start_waypoint_idx = 0
                max_wp = len(self.original_speeds) - 1
                if self.start_waypoint_idx < 0:
                    self.start_waypoint_idx = 0
                if self.start_waypoint_idx > max_wp:
                    self.get_logger().warn(
                        f"Waypoint {self.start_waypoint_idx} exceeds max ({max_wp}). Clamping to {max_wp}.")
                    self.start_waypoint_idx = max_wp
                self.get_logger().info(
                    f"Will optimize from waypoint {self.start_waypoint_idx}."
                    if self.start_waypoint_idx > 0 else "Will optimize full route.")
            elif user_choice == '3':
                if not hasattr(self, 'previous_solution_path') or not os.path.exists(self.previous_solution_path):
                    self.get_logger().error("Previous population file not found.")
                    sys.exit("Terminating: previous population file not found.")
                try:
                    self.previous_solution_num_gen = int(
                        self.previous_solution_path.split('_')[-1].split('.')[0])
                except ValueError:
                    sys.exit("Terminating: invalid file naming format.")
                self.previous_population = pd.read_csv(self.previous_solution_path).to_numpy()
                self.get_logger().info(
                    f"Loaded previous population from gen {self.previous_solution_num_gen}, "
                    f"shape {self.previous_population.shape}.")
            else:
                self.get_logger().warn("Invalid choice. Defaulting to option 1.")
                self.skip_process = True
                self.optimized_speed = self.original_speeds

        except FileNotFoundError as e:
            self.get_logger().error(f"File not found: {e}")
            sys.exit("Terminating.")
        except pd.errors.EmptyDataError:
            self.get_logger().error("CSV empty or invalid.")
            sys.exit("Terminating.")
        except yaml.YAMLError as e:
            self.get_logger().error(f"YAML parse error: {e}")
            sys.exit("Terminating.")
        except Exception as e:
            self.get_logger().error(f"Error loading voyage: {e}")
            sys.exit("Terminating.")

    def subscribe_to_mammal_topics(self):
        pattern = re.compile(r'^/m\d.*state$')
        while rclpy.ok():
            topics = self.get_topic_names_and_types()
            mammal_topics = [name for name, _ in topics if pattern.match(name)]
            if mammal_topics:
                self.get_logger().info(f"Found mammal topics: {mammal_topics}")
                _env_confirm = os.environ.get('MUTE_OPT_CONFIRM_TOPICS', '').strip()
                if self.export_type == 'simulator' or _env_confirm:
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
        self.has_received_waypoints = True

        if any(state is None for state in self.mammal_current_states):
            self.get_logger().warn("Mammal states not all received yet. Skipping.")
            return

        if self.simulation_time is None or self.remaining_time is None:
            self.get_logger().info("Simulation/remaining time not set. Skipping.")
        else:
            if self.solve_optimization_thread is not None and self.solve_optimization_thread.is_alive():
                self.get_logger().info(f"GA running: gen {self.current_gen} / {self.num_gen}")
            else:
                if calculate_path_length(msg.waypoints) != self.path_length:
                    self.waypoints = msg.waypoints
                    self.n_waypoints = len(self.waypoints)
                    self.path_length = calculate_path_length(self.waypoints)
                    if self.path_length / self.ETA > self.max_v:
                        self.get_logger().error(
                            f"Constraint cannot be satisfied: required {self.path_length / self.remaining_time:.1f} kn, max {self.max_v} kn.")
                    else:
                        if self.previous_solution_num_gen < self.num_gen:
                            self.run_speed_optimization()
                        else:
                            self.get_logger().info(
                                f"Generation limit reached ({self.previous_solution_num_gen} >= {self.num_gen}). Skipping.")
                else:
                    self.get_logger().info("Same path received. Skipping.")

    def run_speed_optimization(self):
        try:
            self.get_logger().info(
                f"Starting GA: {self.num_gen - self.previous_solution_num_gen} generations, "
                f"dist={self.path_length:.2f} NM")
            self.solve_optimization_thread = Thread(
                target=self.optimize_speed,
                kwargs={
                    'total_gen': self.num_gen,
                    'previous_gen': self.previous_solution_num_gen,
                    'previous_pop': self.previous_population,
                })
            self.solve_optimization_thread.start()
        except Exception as e:
            self.get_logger().error(f"Error starting optimization thread: {e}")

    def get_simulation_time(self, msg):
        if self.ETA is None:
            self.get_logger().info("Waiting for ETA.")
        else:
            self.simulation_time = msg.clock.sec / 60.0
            self.remaining_time = self.ETA - self.simulation_time
            if self.remaining_time < 0:
                self.get_logger().error("Simulation time exceeded ETA.")

    def _compute_cumulative_time(self):
        """Cumulative travel time (hours) to each waypoint using original case-study speeds."""
        times = [0.0]
        for i in range(len(self.waypoints) - 1):
            _, _, dist_m = GEODESIC.inv(
                self.waypoints[i].longitude, self.waypoints[i].latitude,
                self.waypoints[i + 1].longitude, self.waypoints[i + 1].latitude)
            dist_nm = dist_m * 0.000539957
            speed = self.original_speeds[i] if i < len(self.original_speeds) else self.original_speeds[-1]
            times.append(times[-1] + dist_nm / speed)
        return np.array(times)

    def _build_seeded_population(self, problem, pop_size, n_var, extra_time, start_idx):
        """
        Build the GA's initial population anchored on the original case-study speed
        profile instead of pure random sampling.

        With a near-equality distance constraint plus an acceleration-limit constraint,
        random init can fail to ever land a feasible individual within the generation
        budget (res.X comes back None). This guarantees the population always contains
        one exactly-feasible individual — the constant/average speed needed to cover
        the remaining distance in the remaining time, which has zero acceleration and
        matches the distance constraint by construction — plus individuals shaped like
        the real speed profile (rescaled to also match distance) for realistic diversity.
        """
        orig = np.array(self.original_speeds[start_idx:], dtype=float)
        if orig.size == 0:
            orig = np.array([(self.min_v + self.max_v) / 2.0])
        if orig.size == 1:
            shaped = np.full(n_var, orig[0])
        else:
            src_idx = np.linspace(0, orig.size - 1, n_var)
            shaped = np.interp(src_idx, np.arange(orig.size), orig)

        denom = self.timestep * (n_var + extra_time)
        flat_speed = float(np.clip(problem.path_length / denom, self.min_v, self.max_v))
        flat = np.full(n_var, flat_speed)

        shaped_total = shaped.sum() * self.timestep + extra_time * self.timestep * shaped[-1]
        if shaped_total > 0:
            shaped = np.clip(shaped * (problem.path_length / shaped_total), self.min_v, self.max_v)

        pop = np.tile(shaped, (pop_size, 1))
        pop[0] = flat  # guaranteed-feasible individual — always present
        if pop_size > 2:
            rng = np.random.default_rng()
            jitter = rng.uniform(-0.5, 0.5, size=(pop_size - 2, n_var))
            pop[2:] = np.clip(shaped + jitter, self.min_v, self.max_v)
        return pop

    def optimize_speed(self, total_gen, previous_gen, previous_pop=None):
        if any(state is not None for state in self.mammal_current_states):
            self.get_logger().info("Running speed optimization.")

            start_idx = max(0, min(self.start_waypoint_idx, len(self.waypoints) - 1))
            if start_idx > 0:
                cumtime = self._compute_cumulative_time()
                time_to_start = cumtime[start_idx]
                self.pre_speeds = list(self.original_speeds[:start_idx])
                waypoints_to_use = self.waypoints[start_idx:]
                opt_remaining_time = self.remaining_time - time_to_start
                self.get_logger().info(
                    f"Partial opt: waypoints {start_idx}–{len(self.waypoints)-1}, "
                    f"{opt_remaining_time:.2f} hr remaining.")
            else:
                self.pre_speeds = []
                waypoints_to_use = self.waypoints
                opt_remaining_time = self.remaining_time

            n_var = int(opt_remaining_time / self.timestep)
            extra_time = (opt_remaining_time / self.timestep) - n_var

            problem = SpeedOptimizationProblem(
                n_var=n_var, n_obj=1, n_constr=2,
                xl=self.min_v, xu=self.max_v,
                waypoints=waypoints_to_use,
                timestep=self.timestep,
                mammal_states=self.mammal_current_states,
                shoreline_polygons=self.shoreline_polygons,
                freq=self.freq,
                ship_type=self.ship_type,
                ship_length=self.ship_length,
                extra_time=extra_time,
                TL_model_path=self.TL_model_path,
                mammal_motion_configs=self.mammal_motion_configs,
                simulation_time_min=self.simulation_time,
                acc_limit=self.acc_limit,
                sel_max_weight=self.sel_max_weight,
                dist_tolerance_nm=self.dist_tolerance_nm,
            )

            callback_obj = SpeedOptimizationCallback(
                export_path=src_dir / 'ship' / 'case_studies' / self.case_study,
                every_n_gen=20,
                initial_gen=previous_gen,
                node=self
            )

            adaptive_mutation = AdaptiveMutation(initial_rate=0.3, final_rate=0.01, n_gen=total_gen)
            adaptive_crossover = AdaptiveCrossover(initial_rate=0.95, final_rate=0.7, n_gen=total_gen)
            num_new_generations = total_gen - previous_gen

            pop_size = 20  # production: 200

            if previous_pop is None:
                sampling = self._build_seeded_population(
                    problem, pop_size=pop_size, n_var=n_var,
                    extra_time=extra_time, start_idx=start_idx)
            else:
                sampling = previous_pop
                assert previous_pop.shape[1] == n_var, (
                    f"n_var mismatch: {n_var} vs population shape {previous_pop.shape[1]}")

            algorithm = GA(
                pop_size=pop_size,
                eliminate_duplicates=True,
                mutation=adaptive_mutation,
                crossover=adaptive_crossover,
                sampling=sampling
            )

            res = minimize(
                problem, algorithm,
                termination=('n_gen', num_new_generations),
                callback=callback_obj
            )

            self.get_logger().info(f"Optimized speeds (knots): {res.X}")
            self.optimized_speed = self.pre_speeds + list(res.X)
            self.previous_solution_num_gen = total_gen

            # Store for deferred saving — all outputs go to run_dir in
            # save_speeds_and_signal(), which runs once run_dir is available.
            self._last_problem = problem
            self._min_f_values = callback_obj.min_f_values
            self._progress_rows = callback_obj.progress_rows

            # Publish /speed_ready immediately — the ship hasn't started yet (it was
            # waiting for this signal), so the run directory doesn't exist yet.
            # CSVs and plots are saved in run_directory_callback once the ship creates the dir.
            ready_msg = Bool()
            ready_msg.data = True
            self.speed_ready_publisher.publish(ready_msg)
            self.get_logger().info('Published /speed_ready (GA complete).')

            # Save CSVs and plots if run_dir is somehow already available (edge case)
            self.try_save_and_signal()

    def plot_speeds(self, problem, optimized_speed: list):
        cost = problem.speed_objective.cost_function_noise(
            np.array(optimized_speed).reshape(1, len(optimized_speed)))
        time_vec = np.ones((1, len(optimized_speed))) * self.timestep
        ship_vec = problem.speed_objective.compute_ship_traj(
            time_vec=time_vec,
            speed_profile=np.array(optimized_speed).reshape(1, len(optimized_speed)))
        mammal_poss = problem.speed_objective.compute_mammal_traj(
            time_vec=time_vec, mammal_states=self.mammal_current_states)
        time_axis = [(self.timestep * i + self.timestep / 2) for i in range(len(optimized_speed))]
        L_s_JE_decidecade, f_decidecade = jomopans_model_matrix(
            self.freq, self.ship_type,
            np.array(optimized_speed).reshape(1, len(optimized_speed)), self.ship_length)
        reshaped_L_s_JE = L_s_JE_decidecade.reshape((-1, f_decidecade.shape[0]))

        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(21, 5))
        axs[0].bar(time_axis, optimized_speed, width=self.timestep, color='blue', edgecolor='black')
        axs[0].set_title('Optimized Speed Over Time')
        axs[0].set_xlabel('Time (hrs)')
        axs[0].set_ylabel('Speed (knots)')
        axs[0].grid(True)
        axs[0].set_ylim(self.min_v, self.max_v)
        axs[0].set_xlim(0, self.remaining_time)

        ship_latitudes = ship_vec[0, :, 0]
        ship_longitudes = ship_vec[0, :, 1]
        ship_alpha_values = np.linspace(0.2, 1, len(ship_latitudes))
        for lat, lon, alpha in zip(ship_latitudes, ship_longitudes, ship_alpha_values):
            axs[1].plot(lon, lat, 'bo', alpha=alpha)
        for mammal in mammal_poss:
            mammal_latitudes = mammal[:, 0]
            mammal_longitudes = mammal[:, 1]
            mammal_alpha_values = np.linspace(0.2, 1, len(mammal_latitudes))
            for lat, lon, alpha in zip(mammal_latitudes, mammal_longitudes, mammal_alpha_values):
                axs[1].plot(lon, lat, 'ro', alpha=alpha)
        for i in range(len(self.waypoints)):
            axs[1].plot(self.waypoints[i].longitude, self.waypoints[i].latitude,
                        'ko', fillstyle='none', markersize=5)
        for geom in self.shoreline_polygons['geometry']:
            if geom.geom_type == 'Polygon':
                xs, ys = geom.exterior.xy
                axs[1].fill(xs, ys, alpha=0.5, fc='r', ec='none')
            elif geom.geom_type == 'MultiPolygon':
                for polygon in geom.geoms:
                    xs, ys = polygon.exterior.xy
                    axs[1].fill(xs, ys, alpha=0.5, fc='r', ec='none')
        axs[1].set_title('Ship and Mammal Positions')
        axs[1].set_xlabel('Longitude')
        axs[1].set_ylabel('Latitude')
        axs[1].set_aspect('equal')

        for i in range(reshaped_L_s_JE.shape[0]):
            axs[2].plot(f_decidecade, reshaped_L_s_JE[i, :], color='black')
        axs[2].set_xscale('log')
        axs[2].set_xlabel('Frequency (Hz)')
        axs[2].set_ylabel('L_{s,JE} (dB)')
        axs[2].set_title(f'L_s_JE vs Frequency\nCost = {cost}')
        axs[2].grid(True, which='both', linestyle='--', linewidth=0.5)

        plt.savefig(str(self.run_dir / 'optimized_speed_and_positions.png'))
        plt.close()

    def mammal_state_callback(self, msg, index):
        self.mammal_current_states[index] = msg

    def mammal_motion_config_callback(self, msg, index):
        try:
            self.mammal_motion_configs[index] = json.loads(msg.data)
            self.get_logger().info(
                f"Mammal {index} motion config: {self.mammal_motion_configs[index]}")
        except Exception as e:
            self.get_logger().error(f"Failed to parse motion config for mammal {index}: {e}")


import os
import re

def main(args=None):
    rclpy.init(args=args)
    speed_optimizer = SpeedOptimizer()
    try:
        rclpy.spin(speed_optimizer)
    except KeyboardInterrupt:
        pass
    finally:
        speed_optimizer.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
