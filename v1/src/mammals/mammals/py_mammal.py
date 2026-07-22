import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from custom_interfaces.msg import State, HelperPosition, HeadingAngle, SPL
from std_msgs.msg import String
from pyproj import Geod
from mammals.launch_utils import find_src_dir
from environment.py_polyshp import Polyshp
import os
import csv
from shapely.geometry import Point, Polygon, MultiPolygon
import math
from rosgraph_msgs.msg import Clock
import rosbag2_py
from threading import Thread
import numpy as np
import pandas as pd

from custom_interfaces.srv import BoundsService

from noise_propagation_model.models.RBF.utils_rbf import RBFInterpolatorCustom
from rosbag2_py import SequentialWriter
from rclpy.serialization import serialize_message
import signal

from pathlib import Path
import yaml
import json

src_dir = find_src_dir(Path(__file__))
base_directory = src_dir / "mammals"

LATCHED_QOS = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST
)

def get_bounds():
    rclpy.init()
    node = rclpy.create_node('bounds_service_client')
    client = node.create_client(BoundsService, 'bounds_service')
    while not client.wait_for_service(timeout_sec=1.0):
        node.get_logger().info('BoundsService not available, waiting...')
    request = BoundsService.Request()
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future)
    if future.result() is not None:
        response = future.result()
        node.get_logger().info(
            f"Bounds: lat [{response.min_lat}, {response.max_lat}], "
            f"lon [{response.min_lon}, {response.max_lon}]")
        rclpy.shutdown()
        return response
    else:
        node.get_logger().error('BoundsService call failed %r' % (future.exception(),))
        rclpy.shutdown()
        return None


GEODESIC = Geod(ellps="WGS84")
bounds = get_bounds()
lat_max = bounds.max_lat
lat_min = bounds.min_lat
lon_max = bounds.max_lon
lon_min = bounds.min_lon

class Mammal(Node):
    def __init__(self):
        super().__init__('mammal_node')
        signal.signal(signal.SIGINT, self.handle_shutdown)
        self.setup_logger()

        self.declare_parameter('latitude', 49.2072409066087)
        self.declare_parameter('longitude', -123.27497521916255)
        self.declare_parameter('depth', 10.0)
        self.declare_parameter('heading', 20.0)
        self.declare_parameter('speed', 5.0)
        self.declare_parameter('topic', 'm0_1_state')
        self.declare_parameter('bag_dir', str(src_dir / 'ship' / 'case_studies' / 'Case_1' / 'mammal_data'))
        self.declare_parameter('case_dir', str(src_dir / 'mammals' / 'case_studies'))
        self.declare_parameter('TL_model_path', str(src_dir / 'noise_propagation_model' / 'noise_propagation_model' / 'models' / 'RBF' / 'model'))
        self.declare_parameter('motion', 'linear')      # 'linear' or 'csv'
        self.declare_parameter('csv_path', '')         # path to layer2_path.csv
        self.declare_parameter('sighting_waypoint', 0) # ship waypoint at which mammal becomes active

        self.shoreline_polygons = []
        self.verbose_logging = False
        self.bag_exported = False
        self.yaml_written = False
        self.yaml_path: Path | None = None

        latitude = self.get_parameter('latitude').get_parameter_value().double_value
        longitude = self.get_parameter('longitude').get_parameter_value().double_value
        depth = self.get_parameter('depth').get_parameter_value().double_value
        heading = self.get_parameter('heading').get_parameter_value().double_value
        speed = self.get_parameter('speed').get_parameter_value().double_value
        topic = self.get_parameter('topic').get_parameter_value().string_value
        self.bag_dir = self.get_parameter('bag_dir').get_parameter_value().string_value
        self.case_dir = self.get_parameter('case_dir').get_parameter_value().string_value
        self.TL_model_path = self.get_parameter('TL_model_path').get_parameter_value().string_value

        self.motion           = self.get_parameter('motion').get_parameter_value().string_value
        csv_path_str          = self.get_parameter('csv_path').get_parameter_value().string_value
        self.sighting_waypoint = self.get_parameter('sighting_waypoint').get_parameter_value().integer_value

        # CSV motion: load waypoints once at startup
        self._csv_times: np.ndarray | None = None
        self._csv_lats:  np.ndarray | None = None
        self._csv_lons:  np.ndarray | None = None
        if self.motion == 'csv':
            if csv_path_str:
                self._load_csv(csv_path_str)
            else:
                self.get_logger().warn("motion=csv but no csv_path given — falling back to linear.")
                self.motion = 'linear'

        self.TL_model = RBFInterpolatorCustom.import_model(self.TL_model_path)
        self.bag_dir = os.path.join(self.bag_dir, topic[1:4] + '_TL')

        # Run directory (received from ship node)
        self.run_dir = None

        # Publishers
        self.publisher_ = self.create_publisher(State, topic, 10)

        # Latched motion config — speed optimizer reads this once to know mode + CSV path
        _motion_cfg_topic = topic.replace('_state', '_motion_config')
        self._motion_config_pub = self.create_publisher(String, _motion_cfg_topic, LATCHED_QOS)

        self.simulation_time = 0.0
        self.ETA = None
        self.TL_freq = [12.5, 16, 20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250,
                        315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150,
                        4000, 5000, 6300, 8000, 10000]
        self.TL_msgs = None
        self.received_level_msgs = None
        self.ship_spl = None  # Latest source SPL from noise_source_model

        self.get_logger().info(
            f"Parameters: lat={latitude}, lon={longitude}, depth={depth}, "
            f"heading={heading}, speed={speed}")

        # Shoreline
        shoreline_paths = src_dir / "environment" / "shoreline_data"
        shoreline = Polyshp(shoreline_paths)
        self.shoreline_polygons = shoreline.get_polygons(lat_min, lat_max, lon_min, lon_max)

        # Subscribers
        self.subscription_clock = self.create_subscription(
            Clock, '/clock', self.clock_callback, 10)

        self.ship_current_state_subscription = self.create_subscription(
            State, 'ship_state', self.ship_state_callback, 10)

        self.subscription_ETA = self.create_subscription(
            Clock, 'ETA', self.ETA_callback, 10)

        # Source SPL from noise_source_model
        self.subscription_source_spl = self.create_subscription(
            SPL, 'source_noise_spl', self.source_spl_callback, 10)

        # Run directory from ship node (latched)
        self.run_dir_sub = self.create_subscription(
            String, '/run_directory', self.run_directory_callback, LATCHED_QOS)

        if self.motion == 'csv' and self._csv_times is not None:
            _init_lat = float(np.interp(0.0, self._csv_times, self._csv_lats))
            _init_lon = float(np.interp(0.0, self._csv_times, self._csv_lons))
        else:
            _init_lat, _init_lon = latitude, longitude

        self.initial_state = State(
            position=HelperPosition(latitude=_init_lat, longitude=_init_lon, depth=depth),
            angle=HeadingAngle(heading=heading),
            speed=speed
        )
        self.current_state = self.initial_state
        self.ship_state = None
        self._position_log = {
            0: {'latitude': latitude, 'longitude': longitude,
                'heading': heading, 'speed_ms': speed}
        }
        self.timer = self.create_timer(1.0, self.timer_callback)

        # Broadcast motion config immediately (latched — any late subscriber receives it)
        _cfg_msg = String()
        _cfg_msg.data = json.dumps({
            'motion':            self.motion,
            'csv_path':          csv_path_str if self.motion == 'csv' else '',
            'sighting_waypoint': self.sighting_waypoint,
        })
        self._motion_config_pub.publish(_cfg_msg)
        self.get_logger().info(f"Motion config broadcast: {_cfg_msg.data}")

    def setup_logger(self):
        self.get_logger().info("Mammal Node is started!")

    def run_directory_callback(self, msg):
        self.run_dir = msg.data
        self.get_logger().info(f'Received run directory: {self.run_dir}')

    def source_spl_callback(self, msg):
        self.ship_spl = msg

    def ETA_callback(self, msg):
        new_eta = msg.clock.sec
        if self.TL_msgs is None:
            self.ETA = new_eta
            self.TL_msgs = np.array([SPL() for _ in range(self.ETA)])
            self.received_level_msgs = np.array([SPL() for _ in range(self.ETA)])
        elif new_eta > len(self.TL_msgs):
            # Path was optimised to a longer route — extend arrays, preserve existing data
            extra = new_eta - len(self.TL_msgs)
            self.TL_msgs = np.concatenate(
                [self.TL_msgs, np.array([SPL() for _ in range(extra)])])
            self.received_level_msgs = np.concatenate(
                [self.received_level_msgs, np.array([SPL() for _ in range(extra)])])
            self.ETA = new_eta
        else:
            self.ETA = new_eta

    def ship_state_callback(self, msg):
        self.ship_state = msg

    def export_params_to_yaml(self):
        node_name = self.get_name()
        topic_name = self.publisher_.topic

        content = {
            node_name: {
                "ros__parameters": {
                    "depth":     self.initial_state.position.depth,
                    "heading":   self.initial_state.angle.heading,
                    "latitude":  self.initial_state.position.latitude,
                    "longitude": self.initial_state.position.longitude,
                    "speed":     self.initial_state.speed,
                    "topic":     topic_name,
                }
            },
            "sim_parameters": {
                "start_clock": self.simulation_time,
                "end_clock":   None,
            },
        }

        file_name = topic_name.replace("_state", "_params.yaml")
        self.yaml_path = Path(self.case_dir) / file_name
        self.yaml_path.parent.mkdir(parents=True, exist_ok=True)

        with self.yaml_path.open("w") as f:
            yaml.safe_dump(content, f, sort_keys=False)

        self.get_logger().info(f"Wrote YAML to {self.yaml_path}")
        self.yaml_written = True

    def update_end_clock(self):
        if not self.yaml_path or not self.yaml_path.exists():
            return
        with self.yaml_path.open() as f:
            content = yaml.safe_load(f)
        content["sim_parameters"]["end_clock"] = self.simulation_time
        with self.yaml_path.open("w") as f:
            yaml.safe_dump(content, f, sort_keys=False)
        self.get_logger().info(f"Updated end_clock={self.simulation_time} in {self.yaml_path}")

    def _load_csv(self, path: str):
        """Load layer2_path.csv into numpy arrays for interpolation."""
        times, lats, lons = [], [], []
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                times.append(float(row['minute']))
                lats.append(float(row['lat']))
                lons.append(float(row['lon']))
        self._csv_times = np.array(times)
        self._csv_lats  = np.array(lats)
        self._csv_lons  = np.array(lons)
        self.get_logger().info(
            f"CSV path loaded: {len(times)} waypoints, "
            f"t=[{times[0]:.0f}, {times[-1]:.0f}] min  ({path})")

    def _update_state_csv(self, t_min: float) -> 'State':
        """
        Place the mammal at simulation time t_min by linearly interpolating
        between the nearest minute marks in the CSV.  Beyond the last CSV
        entry the position is held constant at the final waypoint.
        """
        lat = float(np.interp(t_min, self._csv_times, self._csv_lats))
        lon = float(np.interp(t_min, self._csv_times, self._csv_lons))

        # Heading: forward azimuth toward the next minute waypoint
        t_next  = min(t_min + 1.0, float(self._csv_times[-1]))
        lat_n   = float(np.interp(t_next, self._csv_times, self._csv_lats))
        lon_n   = float(np.interp(t_next, self._csv_times, self._csv_lons))
        if abs(lat_n - lat) > 1e-9 or abs(lon_n - lon) > 1e-9:
            fwd_az, _, _ = GEODESIC.inv(lon, lat, lon_n, lat_n)
            heading = float(fwd_az) % 360.0
        else:
            heading = self.current_state.angle.heading

        return State(
            position=HelperPosition(latitude=lat, longitude=lon,
                                    depth=self.current_state.position.depth),
            angle=HeadingAngle(heading=heading),
            speed=self.current_state.speed
        )

    def update_state(self, time_period: float, new_time: float | None = None):
        if self.motion == 'csv' and self._csv_times is not None:
            t = new_time if new_time is not None else self.simulation_time
            return self._update_state_csv(t)

        # Linear mode (original behaviour)
        distance = self.current_state.speed * time_period
        endlon, endlat, _ = GEODESIC.fwd(
            self.current_state.position.longitude,
            self.current_state.position.latitude,
            self.current_state.angle.heading,
            distance
        )
        new_state = State(
            position=HelperPosition(latitude=endlat, longitude=endlon,
                                    depth=self.current_state.position.depth),
            angle=HeadingAngle(heading=self.current_state.angle.heading),
            speed=self.current_state.speed
        )
        if self.check_state(new_state):
            new_state.angle.heading = (new_state.angle.heading + 180) % 360
        return new_state

    def handle_shutdown(self, signum, frame):
        self.get_logger().info("SIGINT received, shutting down.")
        self.destroy_node()
        rclpy.shutdown()

    def destroy_node(self):
        self.get_logger().info("Exporting data before shutdown.")
        self.update_end_clock()
        self.save_received_levels()
        self.export_as_bagfile()
        super().destroy_node()

    def check_state(self, state):
        point = Point(state.position.longitude, state.position.latitude)
        for geom in self.shoreline_polygons['geometry']:
            if isinstance(geom, MultiPolygon):
                for polygon in geom.geoms:
                    if polygon.contains(point):
                        return True
            elif isinstance(geom, Polygon):
                if geom.contains(point):
                    return True
        return False

    def timer_callback(self):
        self.publisher_.publish(self.current_state)
        if self.verbose_logging:
            self.get_logger().info(
                f"Mammal State: [{self.current_state.position.latitude}, "
                f"{self.current_state.position.longitude}], "
                f"heading={self.current_state.angle.heading}")

    def clock_callback(self, msg):
        temp = msg.clock.sec
        if temp > self.simulation_time:
            self.current_state = self.update_state(
                time_period=60 * (temp - self.simulation_time),
                new_time=float(temp))
            self.simulation_time = temp
            self._position_log[int(temp)] = {
                'latitude':  self.current_state.position.latitude,
                'longitude': self.current_state.position.longitude,
                'heading':   self.current_state.angle.heading,
                'speed_ms':  self.current_state.speed,
                'present':   int(temp) >= self.sighting_waypoint,
            }

            if not self.yaml_written:
                self.export_params_to_yaml()

            if self.ETA is not None and self.simulation_time <= self.ETA:
                local_simulation_time = self.simulation_time
                local_ship_state = self.ship_state
                local_mammal_state = self.current_state
                local_ship_spl = self.ship_spl

                thread = Thread(
                    target=self.compute_and_update_TL_msgs,
                    args=(local_simulation_time, local_ship_state,
                          local_mammal_state, local_ship_spl))
                thread.start()

                if self.simulation_time == self.ETA:
                    thread.join()
                    self.save_received_levels()
                    self.export_as_bagfile()
        else:
            self.get_logger().info(
                f"Not moving: msg={temp} < mammal_sim={self.simulation_time}")

    def compute_simple_transmission_loss(self, ship_state, mammal_state):
        src_lat = ship_state.position.latitude
        src_lon = ship_state.position.longitude
        src_z = ship_state.position.depth
        rec_lat = mammal_state.position.latitude
        rec_lon = mammal_state.position.longitude
        rec_z = mammal_state.position.depth
        _, _, horizontal_distance = GEODESIC.inv(src_lon, src_lat, rec_lon, rec_lat)
        vertical_distance = abs(rec_z - src_z)
        distance_3d = (horizontal_distance**2 + vertical_distance**2) ** 0.5
        if distance_3d == 0:
            return [0.0] * len(self.TL_freq)
        return [20 * math.log10(distance_3d)] * len(self.TL_freq)

    def compute_transmission_loss(self, ship_state, mammal_state):
        ship_loc = [ship_state.position.latitude, ship_state.position.longitude]
        mammal_loc = [mammal_state.position.latitude, mammal_state.position.longitude]
        model_input = np.hstack((ship_loc, mammal_loc)).reshape(1, -1)
        model_output = self.TL_model(model_input)
        last_column = model_output[:, -1].reshape(-1, 1)
        model_output = np.hstack((model_output, last_column))
        assert model_output.shape[1] == len(self.TL_freq)
        return model_output.flatten().tolist()

    def compute_and_update_TL_msgs(self, local_simulation_time, local_ship_state,
                                    local_mammal_state, local_ship_spl):
        if local_simulation_time < self.ETA and local_ship_state is not None:
            tl_values = self.compute_transmission_loss(local_ship_state, local_mammal_state)

            tl_msg = SPL()
            tl_msg.freq = [float(f) for f in self.TL_freq]
            tl_msg.spl = tl_values
            self.TL_msgs[local_simulation_time] = tl_msg

            # Compute received level if source SPL is available
            if local_ship_spl is not None and len(local_ship_spl.spl) == len(tl_values):
                rl_msg = SPL()
                rl_msg.freq = tl_msg.freq
                rl_msg.spl = [spl - tl for spl, tl in zip(local_ship_spl.spl, tl_values)]
                self.received_level_msgs[local_simulation_time] = rl_msg
        else:
            reasons = []
            if local_simulation_time >= self.ETA:
                reasons.append(f"sim time ({local_simulation_time}) >= ETA ({self.ETA})")
            if local_ship_state is None:
                reasons.append("no ship state")
            print(f"Skipping TL @ t={local_simulation_time}: {', '.join(reasons)}")

    def save_received_levels(self):
        if self.run_dir is None or self.received_level_msgs is None:
            self.get_logger().warn('No run directory or received level data — skipping CSV export.')
            return

        mammal_data_dir = Path(self.run_dir) / 'mammal_data'
        mammal_data_dir.mkdir(parents=True, exist_ok=True)

        topic_name = self.publisher_.topic
        filename = topic_name.replace('_state', '_received_level.csv')
        filepath = mammal_data_dir / filename

        rows = []
        for t, msg in enumerate(self.received_level_msgs):
            if isinstance(msg, SPL) and len(msg.spl) > 0:
                row = {'time_min': t}
                pos = self._position_log.get(t, {})
                row['latitude']  = pos.get('latitude',  float('nan'))
                row['longitude'] = pos.get('longitude', float('nan'))
                row['heading']   = pos.get('heading',   float('nan'))
                row['speed_ms']  = pos.get('speed_ms',  float('nan'))
                row['present']   = pos.get('present',   True)
                for f, rl in zip(msg.freq, msg.spl):
                    row[f'freq_{f}Hz'] = rl
                rows.append(row)

        if rows:
            pd.DataFrame(rows).to_csv(str(filepath), index=False)
            self.get_logger().info(f'Saved received levels to {filepath}')
        else:
            self.get_logger().warn('No received level data to save (source SPL may not have been available).')

    def export_as_bagfile(self):
        if self.bag_exported:
            return

        if self.run_dir is None:
            self.get_logger().warn('No run directory — skipping TL bag export.')
            return

        topic_name = self.publisher_.topic
        bag_dir = str(Path(self.run_dir) / 'mammal_data' / (topic_name + '_TL'))

        bag = SequentialWriter()
        storage_options = rosbag2_py._storage.StorageOptions(uri=bag_dir, storage_id='sqlite3')
        converter_options = rosbag2_py._storage.ConverterOptions('', '')
        bag.open(storage_options, converter_options)

        topic_info = rosbag2_py._storage.TopicMetadata(
            name='/mammal_TL_msg',
            type='custom_interfaces/msg/SPL',
            serialization_format='cdr'
        )
        bag.create_topic(topic_info)

        for t, msg in enumerate(self.TL_msgs):
            current_time = rclpy.clock.Clock().now().nanoseconds
            if isinstance(msg, SPL):
                serialized_msg = serialize_message(msg)
                bag.write('/mammal_TL_msg', serialized_msg, current_time)
            else:
                self.get_logger().warn(f"Invalid TL message at t={t}. Stopping export.")
                return

        self.get_logger().info(f"TL bag exported to {bag_dir}")
        self.bag_exported = True


def main(args=None):
    rclpy.init(args=args)
    node = Mammal()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
