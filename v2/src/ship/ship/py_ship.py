import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from custom_interfaces.msg import State, HelperPosition, HeadingAngle, Path, ShipInfo, Speed
from custom_interfaces.srv import StateService
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool

from pyproj import Geod
import math
import numpy as np
import pandas as pd
import yaml
import os
import subprocess
import re
from datetime import datetime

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

PIPELINE_VERSION = 'v2'

GEODESIC = Geod(ellps="WGS84")

LATCHED_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST
)

COST_LOG_INTERVAL  = 10        # log running cost every N simulated minutes


class Ship(Node):
    """
    v2 — waypoint-indexed speeds with acceleration-limited kinematics.

    There is no /ETA in this model: the optimizer assigns a target speed AT each
    waypoint (custom_interfaces/Speed, one entry per waypoint, same order as the
    Path message), and the ship's *actual* speed continuously ramps toward
    whichever waypoint it's currently heading to, bounded by acc_limit (kn/hr) —
    it does not snap instantly to a new speed the way v1/src/ship's v1 model does.
    Total voyage time is therefore an output of the simulation, not a fixed input.
    Compare with v1/src/ship/ship/py_ship.py (v1), which looks up a scheduled speed
    from a fixed /ETA-divided time interval instead.
    """

    def __init__(self):
        super().__init__('ship_node')
        self.setup_logger()
        self.case_study = str(src_dir / 'ship' / 'case_studies' / 'Case_3')
        self.voyage_config_path = src_dir.parent.parent / 'config' / 'voyage_config.yaml'

        # --- Run directory — created by Start_MUTE.sh (tools/make_run_dir.py)
        # before any node starts; just confirm it's there and use it. ---
        self.source = self.read_export_type()
        run_dir_env = os.environ.get('MUTE_RUN_DIR')
        if not run_dir_env:
            raise RuntimeError(
                'MUTE_RUN_DIR not set — the run directory must be created by '
                'Start_MUTE.sh (tools/make_run_dir.py) before the ship node starts.')
        self.run_dir = Path2(run_dir_env)
        self.run_dir.mkdir(exist_ok=True)
        self.run_id = self.run_dir.name.rsplit('_', 1)[-1]
        self.bag_file_path = str(self.run_dir / 'ship_data')
        self.get_logger().info(f'Run directory: {self.run_dir}')

        # --- Publishers ---
        self.clock_publisher = self.create_publisher(Clock, '/clock', 10)
        self.publisher = self.create_publisher(State, 'ship_state', 10)
        self.publisher_info = self.create_publisher(ShipInfo, 'ship_info', 10)

        # --- Subscribers ---
        self.subscription_ship_optimized_waypoints = self.create_subscription(
            Path, 'ship_optimized_waypoints', self.ship_optimized_waypoints_callback, LATCHED_QOS)

        self.subscription_ship_optimized_speed = self.create_subscription(
            Speed, 'optimized_speeds', self.ship_optimized_speed_callback, 10)

        # Ready handshake subscribers (latched so ship receives signals even if published before spinning)
        self.nav_ready = False
        self.speed_ready = False
        self.nav_ready_sub = self.create_subscription(
            Bool, '/nav_ready', self.nav_ready_callback, LATCHED_QOS)
        self.speed_ready_sub = self.create_subscription(
            Bool, '/speed_ready', self.speed_ready_callback, LATCHED_QOS)

        # --- State variables ---
        self.start_state = None
        self.current_state = None
        self.timer_period = 0.2
        self.optimized_waypoints = []
        self.optimized_speed = []          # one target speed (kn) per waypoint, same order/length
        self.current_speed_actual_kn = 0.0  # the ship's real, acceleration-limited speed
        self._speed_initialized = False    # see ramp_current_speed()
        self.current_waypoint_index = 0
        self.waypoint_proximity = 100
        self.ship_type = None
        self.ship_length = None
        self.acc_limit = None
        self.pilotage_time_rate = None   # $/day — read from voyage_config.yaml's pilotage section
        self.pilotage_dist_rate = None   # $/NM
        self.update_ready = False
        self.total_distance_NM = 0.0
        self.last_cost_log_min = -1
        self.destination_reached = False
        self._track = []       # list of position rows for ship_track.csv
        self._track_saved = False

        while self.ship_type is None or self.ship_length is None or self.acc_limit is None:
            self.load_ship_info()

        # Wait for path_planning's start-state service
        self.client = self.create_client(StateService, 'ship_start_state_service')
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('ship_start_state_service not available, waiting...')
        self.request_start_state()

        # --- Standby: wait for both ready signals + start state. No ETA to wait on
        # in v2 — the waypoint list itself (via /nav_ready and /speed_ready) is the
        # readiness signal, not a fixed schedule. ---
        self.get_logger().info('Standby — waiting for /nav_ready, /speed_ready, and start state...')
        while not (self.nav_ready and self.speed_ready and self.start_state is not None):
            rclpy.spin_once(self, timeout_sec=1.0)
        self.get_logger().info('All signals received. Starting simulation.')

        # Discover mammal topics now that all nodes are ready
        pattern = re.compile(r'^/m\d.*state$')
        all_topics = self.get_topic_names_and_types()
        mammal_topics = [name for name, _ in all_topics if pattern.match(name)]

        self.write_info_yaml(mammal_topics)
        self.start_bag_recording(mammal_topics)

        self.ship_started = False
        self.simulation_time = 0.0
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

    def setup_logger(self):
        self.get_logger().info("Ship Node is started! (v2 — acceleration-limited waypoint speeds)")

    # --- Ready handshake callbacks ---
    def nav_ready_callback(self, msg):
        if msg.data:
            self.nav_ready = True
            self.get_logger().info('Received /nav_ready.')

    def speed_ready_callback(self, msg):
        if msg.data:
            self.speed_ready = True
            self.get_logger().info('Received /speed_ready.')

    # --- Run directory helpers ---
    def read_export_type(self) -> str:
        """'sim' if MUTE_SOURCE (set by Start_MUTE.sh) is 'simulator', else 'test'."""
        export_type = os.environ.get('MUTE_SOURCE', 'test').strip()
        return 'sim' if export_type == 'simulator' else 'test'

    def write_info_yaml(self, mammal_topics):
        info = {
            'version': PIPELINE_VERSION,
            'source': self.source,
            'run_id': self.run_id,
            'timestamp': datetime.now().strftime('%Y-%m-%d_%H-%M-%S'),
            'case_study': 'Case_3',
            'ship_type': self.ship_type,
            'ship_length_ft': float(self.ship_length),
            'acceleration_limit_kn_per_hr': float(self.acc_limit),
            'start_position': {
                'latitude': float(self.start_state.position.latitude),
                'longitude': float(self.start_state.position.longitude),
            },
            'mammal_topics': mammal_topics,
        }
        info_path = self.run_dir / 'info.yaml'
        with open(str(info_path), 'w') as f:
            yaml.dump(info, f, default_flow_style=False, sort_keys=False)
        self.get_logger().info(f'Written info.yaml to {info_path}')

    def start_bag_recording(self, mammal_topics):
        static_topics = [
            '/ship_state', '/clock', '/source_noise_spl',
            '/optimized_speeds', '/ship_optimized_waypoints',
        ]
        all_topics = static_topics + mammal_topics
        self.get_logger().info(f'Recording topics: {all_topics}')
        try:
            subprocess.Popen(['ros2', 'bag', 'record', '-o', self.bag_file_path, *all_topics])
            self.get_logger().info(f'Bag recording started at {self.bag_file_path}')
        except Exception as e:
            self.get_logger().error(f'Failed to start bag recording: {e}')

    # --- Ship info ---
    def load_ship_info(self):
        try:
            with open(self.voyage_config_path, 'r') as f:
                cfg = yaml.safe_load(f)
            ship = cfg['ship']
            self.ship_type   = ship.get('type', 'Unknown')
            self.ship_length = float(ship.get('length_ft', 0.0))
            self.min_v       = float(ship.get('min_speed_kn', 0.0))
            self.max_v       = float(ship.get('max_speed_kn', 0.0))
            self.acc_limit   = float(ship.get('acceleration_limit_kn_per_hr', 1.5))
            pilotage = cfg.get('pilotage', {})
            self.pilotage_time_rate = float(pilotage.get('time_rate_per_day', 10000.0))
            self.pilotage_dist_rate = float(pilotage.get('distance_rate_per_nm', 50.0))
            self.get_logger().info(
                f"Ship Info: Type={self.ship_type}, Length={self.ship_length} ft, "
                f"Speed=[{self.min_v}, {self.max_v}] kn, Acc limit={self.acc_limit} kn/hr, "
                f"Pilotage rate=${self.pilotage_time_rate}/day + ${self.pilotage_dist_rate}/NM "
                f"(from voyage_config.yaml)")
        except FileNotFoundError:
            self.get_logger().error(f"voyage_config.yaml not found at {self.voyage_config_path}")
        except (ValueError, KeyError, yaml.YAMLError) as e:
            self.get_logger().error(f"Error parsing voyage_config.yaml: {e}")

    def generate_state(self, latitude, longitude, depth, heading, speed):
        return State(
            position=HelperPosition(latitude=latitude, longitude=longitude, depth=depth),
            angle=HeadingAngle(heading=heading),
            speed=speed
        )

    def request_start_state(self):
        request = StateService.Request()
        future = self.client.call_async(request)
        future.add_done_callback(self.handle_start_state_response)

    def handle_start_state_response(self, future):
        try:
            response = future.result()
            self.start_state = response.state
            self.get_logger().info(
                f'Start State: [{self.start_state.position.latitude}, '
                f'{self.start_state.position.longitude}, {self.start_state.position.depth}]'
            )
        except Exception as e:
            self.get_logger().error(f'Start state service call failed: {e}')

    # --- Subscription callbacks ---
    def ship_optimized_speed_callback(self, msg):
        if (np.sum(np.array(self.optimized_speed)) != np.sum(np.array(msg.opt_speeds))
                and msg.opt_speeds != []):
            self.update_ready = True
            if len(msg.opt_speeds) > 0:
                self.optimized_speed = msg.opt_speeds
                self.get_logger().info(
                    f"Optimized speeds received: {len(list(self.optimized_speed))} "
                    f"waypoint-indexed target speeds in knots")
            else:
                self.get_logger().warn("No optimized speeds in message.")

    def finding_waypoint_index(self):
        distances = []
        for waypoint in self.optimized_waypoints:
            _, _, distance_to_target = GEODESIC.inv(
                self.current_state.position.longitude,
                self.current_state.position.latitude,
                waypoint.longitude,
                waypoint.latitude
            )
            distances.append(distance_to_target)
        return distances.index(min(distances))

    def ship_optimized_waypoints_callback(self, msg):
        # v2's path_planning publishes this once (latched, fixed waypoints) — always
        # accept it rather than gating on update_ready from a prior speed update.
        self.optimized_waypoints = msg.waypoints
        waypoints_count = len(self.optimized_waypoints)
        self.get_logger().info(f"{waypoints_count} fixed waypoints received.")
        if self.current_state is None:
            self.current_state = self.start_state
        if (waypoints_count > 1 and self.current_state is not None
                and not math.isnan(self.current_state.position.latitude)
                and not math.isnan(self.current_state.position.longitude)):
            if waypoints_count == 2:
                last_waypoint = self.optimized_waypoints[-1]
                _, _, distance_to_target = GEODESIC.inv(
                    self.current_state.position.longitude,
                    self.current_state.position.latitude,
                    last_waypoint.longitude,
                    last_waypoint.latitude
                )
                self.current_waypoint_index = 1 if distance_to_target < self.waypoint_proximity else 0
            else:
                self.current_waypoint_index = self.finding_waypoint_index()
        else:
            self.get_logger().info("Single waypoint received.")

    # --- Acceleration-limited speed ramp ---
    def target_speed_kn(self) -> float:
        """The assigned speed of the waypoint currently being headed toward."""
        if not self.optimized_speed:
            return 0.0
        idx = min(self.current_waypoint_index, len(self.optimized_speed) - 1)
        return float(self.optimized_speed[idx])

    def ramp_current_speed(self, time_period_min: float):
        """
        Advance current_speed_actual_kn toward target_speed_kn(), limited to
        acc_limit (kn/hr). Ramped once per tick (not sub-stepped even if this
        tick's travel crosses multiple waypoints) — a reasonable approximation
        at this simulation's per-minute resolution.
        """
        target = self.target_speed_kn()

        if not self._speed_initialized:
            if not self.optimized_speed:
                return self.current_speed_actual_kn
            # This route starts at an open-sea point, not a port departure — the
            # ship has no reason to begin dead in the water and ramp up under
            # the acceleration limit. Start already cruising at whatever speed
            # was assigned to the first waypoint, the first tick that speed is
            # actually available.
            self.current_speed_actual_kn = target
            self._speed_initialized = True
            return self.current_speed_actual_kn

        max_delta = self.acc_limit * (time_period_min / 60.0)
        delta = target - self.current_speed_actual_kn
        delta = max(-max_delta, min(max_delta, delta))
        self.current_speed_actual_kn += delta
        return self.current_speed_actual_kn

    def compute_new_heading_speed(self, ship_pos: HelperPosition) -> tuple:
        if len(self.optimized_waypoints) > 0:
            target_waypoint = self.optimized_waypoints[self.current_waypoint_index]
            new_heading, _, distance_to_target = GEODESIC.inv(
                ship_pos.longitude, ship_pos.latitude,
                target_waypoint.longitude, target_waypoint.latitude
            )
            speed_kn = self.current_speed_actual_kn
            return (new_heading, speed_kn * (1 / 1.94384), distance_to_target)
        else:
            self.get_logger().info("No waypoints available.")
            return (self.start_state.angle.heading, self.start_state.speed, 0.0)

    def update_state(self, time_period):
        if len(self.optimized_waypoints) > 0 and len(self.optimized_speed) > 0:
            self.ramp_current_speed(time_period_min=1.0)
            new_heading, new_speed, distance_to_target = self.compute_new_heading_speed(
                ship_pos=self.current_state.position)
            if not math.isnan(new_heading) and not math.isnan(new_speed) and new_speed > 0.0:
                travel_distance = new_speed * time_period
                while travel_distance > distance_to_target:
                    if self.current_waypoint_index + 1 < len(self.optimized_waypoints):
                        residual_distance = travel_distance - distance_to_target
                        self.current_waypoint_index += 1
                        temp = self.optimized_waypoints[self.current_waypoint_index - 1]
                        self.current_state = self.generate_state(
                            temp.latitude, temp.longitude,
                            self.current_state.position.depth, new_heading, new_speed)
                        new_heading, _, distance_to_target = self.compute_new_heading_speed(
                            ship_pos=self.current_state.position)
                        travel_distance = residual_distance
                    else:
                        self.current_waypoint_index = len(self.optimized_waypoints) - 1
                        target_waypoint = self.optimized_waypoints[self.current_waypoint_index]
                        endlon, endlat = target_waypoint.longitude, target_waypoint.latitude

                        if not self.destination_reached:
                            remaining_time = distance_to_target / new_speed
                            self.simulation_time += remaining_time / time_period
                            self.destination_reached = True
                            self.current_state = self.generate_state(
                                endlat, endlon,
                                self.current_state.position.depth, new_heading, new_speed)

                            elapsed_days = self.simulation_time / (60.0 * 24.0)
                            final_cost = (self.pilotage_dist_rate * self.total_distance_NM
                                          + self.pilotage_time_rate * elapsed_days)
                            self.get_logger().info(
                                f"Reached destination in {self.simulation_time:.2f} minutes.")
                            self.get_logger().info(
                                f"Final pilotage cost: ${final_cost:.2f} "
                                f"(Dist: {self.total_distance_NM:.2f} NM | "
                                f"Time: {elapsed_days:.4f} days)"
                            )

                            output_file_path = str(self.run_dir / 'simulation_results.txt')
                            with open(output_file_path, 'w') as file:
                                file.write(f"Arrival Time: {self.simulation_time:.2f} minutes\n")
                                file.write(f"Distance: {self.total_distance_NM:.2f} NM\n")
                                file.write(f"Pilotage cost: ${final_cost:.2f}\n")
                                file.write(
                                    f"  Time component: ${self.pilotage_time_rate * elapsed_days:.2f} "
                                    f"({elapsed_days:.4f} days @ ${self.pilotage_time_rate}/day)\n")
                                file.write(
                                    f"  Distance component: ${self.pilotage_dist_rate * self.total_distance_NM:.2f} "
                                    f"({self.total_distance_NM:.2f} NM @ ${self.pilotage_dist_rate}/NM)\n")
                        else:
                            # Keep the clock advancing after arrival so downstream nodes
                            # (which watch /clock, not a fixed ETA) can settle and exit.
                            self.simulation_time += 1.0
                        return

                endlon, endlat, _ = GEODESIC.fwd(
                    self.current_state.position.longitude,
                    self.current_state.position.latitude,
                    new_heading,
                    travel_distance
                )
                self.current_state = self.generate_state(
                    endlat, endlon,
                    self.current_state.position.depth, new_heading, new_speed)
                self.ship_started = True
                self.simulation_time += 1.0
            else:
                self.get_logger().info("NaN heading/speed — not updating state.")
        else:
            self.get_logger().info("Waiting for waypoints and optimized speeds.")

    def timer_callback(self):
        ship_info_msg = ShipInfo(ship_type=self.ship_type, ship_length=self.ship_length)
        self.publisher_info.publish(ship_info_msg)

        clock_msg = Clock()
        clock_msg.clock.sec = int(self.simulation_time)
        self.clock_publisher.publish(clock_msg)

        if self.current_state is None:
            self.current_state = self.start_state
            self.get_logger().info(f"Start state set: {self.start_state}.")
            self._track.append({
                'time_min': 0.0,
                'latitude': self.current_state.position.latitude,
                'longitude': self.current_state.position.longitude,
                'heading': self.current_state.angle.heading,
                'speed_knots': 0.0,
            })
        else:
            prev_pos = self.current_state.position
            was_reached = self.destination_reached
            self.update_state(time_period=60.0)
            self.publisher.publish(self.current_state)

            if not math.isnan(self.current_state.position.latitude):
                self._track.append({
                    'time_min': round(self.simulation_time, 2),
                    'latitude': self.current_state.position.latitude,
                    'longitude': self.current_state.position.longitude,
                    'heading': self.current_state.angle.heading,
                    'speed_knots': round(self.current_state.speed * 1.94384, 4),
                })

            if self.destination_reached and not was_reached:
                self.save_ship_track()

            _, _, dist_m = GEODESIC.inv(
                prev_pos.longitude, prev_pos.latitude,
                self.current_state.position.longitude, self.current_state.position.latitude
            )
            self.total_distance_NM += dist_m * 0.000539957

            current_min = int(self.simulation_time)
            if (self.ship_started
                    and current_min % COST_LOG_INTERVAL == 0
                    and current_min != self.last_cost_log_min):
                self.last_cost_log_min = current_min
                elapsed_days = self.simulation_time / (60.0 * 24.0)
                running_cost = (self.pilotage_dist_rate * self.total_distance_NM
                                + self.pilotage_time_rate * elapsed_days)
                self.get_logger().info(
                    f"[Pilotage] t={self.simulation_time:.0f} min | "
                    f"Dist: {self.total_distance_NM:.2f} NM | "
                    f"Speed: {self.current_speed_actual_kn:.2f} kn | "
                    f"Cost: ${running_cost:.2f}"
                )
                # No total voyage time/distance is known upfront (see class
                # docstring), but the fixed waypoint count is — waypoint index
                # is the one progress fraction available before arrival.
                # Start_MUTE.sh's progress bar parses this line.
                self.get_logger().info(
                    f"Ship progress: waypoint {self.current_waypoint_index} / "
                    f"{len(self.optimized_waypoints) - 1}"
                )


    def save_ship_track(self):
        if self._track_saved or not self._track:
            return
        try:
            pd.DataFrame(self._track).to_csv(str(self.run_dir / 'ship_track.csv'), index=False)
            self._track_saved = True
            self.get_logger().info('Saved ship_track.csv')
        except Exception as e:
            self.get_logger().error(f'Failed to save ship_track.csv: {e}')


def main(args=None):
    rclpy.init(args=args)
    ship_obj = Ship()
    rclpy.spin(ship_obj)
    ship_obj.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
