from custom_interfaces.msg import State, HelperPosition, HeadingAngle, Path
from speed_optimization.py_util import calculate_path_length
import numpy as np
import csv as csv_mod
from pyproj import Geod
from shapely.geometry import Point, Polygon, MultiPolygon
from scipy.integrate import simpson as simps
from audiogram_func.audiog import audiogram_function
from models.jomopans_echo.model import jomopans_model_matrix
import matplotlib.pyplot as plt

# Define the geodesic object for WGS84
GEODESIC = Geod(ellps="WGS84")


# NOTE This is for multiple freq:
# from utils_rbf import RBFInterpolatorCustom


from noise_propagation_model.models.RBF.utils2 import RBFInterpolatorCustom

class SpeedOptimizationObjective():
        def __init__(self, timestep, waypoints: list[HelperPosition], mammal_states: list[State], shoreline_polygons: list[Polygon], freq: np.ndarray, ship_type: str, ship_length: float, n_var: int, min_v: float, max_v: float, TL_model_path: str, mammal_motion_configs=None, simulation_time_min=0.0, sel_max_weight=0.75):
                self.timestep = timestep
                self.waypoints = waypoints
                self.mammal_states = mammal_states
                self.path_dist_vec = self.compute_path_dist_vec(waypoints=waypoints)
                self.shoreline_polygons = shoreline_polygons
                self.verbose_logging = False
                self.freq = freq
                self.ship_type = ship_type
                self.ship_length = ship_length
                self.n_var = n_var
                self.min_v = min_v
                self.max_v = max_v
                self.TL_model = RBFInterpolatorCustom.import_model(TL_model_path)
                self.th = audiogram_function(freq)
                self.sel_max_weight = sel_max_weight  # blend weight on worst-case mammal SEL vs mean SEL (voyage_config.yaml)

                self.mammal_motion_configs = mammal_motion_configs or {}
                self.simulation_time_min   = simulation_time_min

                # Pre-extract waypoint arrays for vectorized ship trajectory
                self._waypoint_lats = np.array([w.latitude for w in waypoints])
                self._waypoint_lons = np.array([w.longitude for w in waypoints])

                # Load CSV data for any CSV-mode mammals (done once, not per GA evaluation)
                self._csv_data = {}   # {mammal_index: (times, lats, lons)}
                for j, cfg in self.mammal_motion_configs.items():
                        if cfg.get('motion') == 'csv':
                                path = cfg.get('csv_path', '')
                                if path:
                                        self._csv_data[j] = self._load_csv(path)

                # Mammal trajectory is independent of speed candidates — compute once
                self._cached_mammal_traj = self.compute_mammal_traj(
                        time_vec=np.ones((1, n_var)) * timestep,
                        mammal_states=mammal_states
                )  # Shape: (num_mammals, n_var, 2)



        def cost_function_noise(self, x):
                # Note: x is in knots and time is just repeated timesteps in hrs, not the time vector
                time_step_vec = np.ones(x.shape) * self.timestep

                ship_pos = self.compute_ship_traj(time_vec=time_step_vec, speed_profile=x)  # Shape: (num_gen, num_var, 2)
                mammal_poss = self._cached_mammal_traj  # Shape: (num_mammals, num_var, 2) — precomputed in __init__

                L_s_JE_decidecade, f_decidecade = jomopans_model_matrix(self.freq, self.ship_type, x, self.ship_length)  # Shape: (num_gen, num_var, num_freq)

                num_gen = ship_pos.shape[0]
                num_var = ship_pos.shape[1]
                num_mammals = mammal_poss.shape[0]
                num_freq = L_s_JE_decidecade.shape[2]

                # Expand ship_pos to shape (num_gen, num_var, num_mammals, 2)
                ship_pos_expanded = ship_pos[:, :, np.newaxis, :]  # Shape: (num_gen, num_var, 1, 2)
                ship_pos_broadcasted = np.broadcast_to(ship_pos_expanded, (num_gen, num_var, num_mammals, 2))

                # Expand mammal_poss to shape (num_gen, num_var, num_mammals, 2)
                # Transpose mammal_poss to align time steps
                mammal_poss_transposed = np.transpose(mammal_poss, (1, 0, 2))  # Shape: (num_var, num_mammals, 2)
                mammal_poss_expanded = mammal_poss_transposed[np.newaxis, :, :, :]  # Shape: (1, num_var, num_mammals, 2)
                mammal_pos_broadcasted = np.broadcast_to(mammal_poss_expanded, (num_gen, num_var, num_mammals, 2))

                # Reshape to (N, 2), where N = num_gen * num_var * num_mammals
                ship_loc_flat = ship_pos_broadcasted.reshape(-1, 2)
                mammal_loc_flat = mammal_pos_broadcasted.reshape(-1, 2)

                # Compute TL_flat TODO Change simple to real TL
                TL_flat = self.compute_tranmission_loss_single_freq(mammal_loc=mammal_loc_flat, ship_loc=ship_loc_flat)  # Output: (N, num_freq) 

                # Reshape TL_flat to (num_gen, num_var, num_mammals, num_freq)
                TL_matrix = TL_flat.reshape(num_gen, num_var, num_mammals, num_freq)
                # Transpose to get shape (num_gen, num_var, num_freq, num_mammals)
                TL_matrix = np.transpose(TL_matrix, (0, 1, 3, 2))

        

                # Expand SL_matrix to match dimensions
                SL_matrix = L_s_JE_decidecade[:, :, :, np.newaxis]  # Shape: (num_gen, num_var, num_freq, 1)
                SL_matrix = np.broadcast_to(SL_matrix, (num_gen, num_var, num_freq, num_mammals))

                # Compute NL_matrix
                NL_matrix = SL_matrix - TL_matrix  # Shape: (num_gen, num_var, num_freq, num_mammals)
                NL_matrix[NL_matrix < 0] = 0


                NL_exceeding_th = NL_matrix
                # NL_exceeding_th = NL_matrix - self.th[np.newaxis, np.newaxis, :, np.newaxis] # TODO Removed the thresold for testing
                # NL_exceeding_th[NL_exceeding_th < 0] = 0 # TODO the test_obj has zero as obj cause NL never exceeds audiogram

                # Integral:
                # area = simps(NL_exceeding_th, x=f_decidecade, axis=2)  # Shape: (num_gen, num_var, num_mammals) TODO Removed the integral

                # Peak SPL:
                NL_peaks = np.max(NL_exceeding_th, axis=2)

                # Sum over mammals TODO changed sum to mean
                # area_summed = np.mean(NL_peaks, axis=2)  # Shape: (num_gen, num_var)
                # cost = np.mean(area_summed, axis=1)  # Shape: (num_gen,)

                # SEL:
                SEL = self.compute_exposure_levels(NL_peaks) # Shape (num_gen, num_mammals)

                # Blend worst-case mammal exposure with the mean across mammals, so a
                # close/loud mammal isn't masked by averaging against far/quiet ones,
                # while still retaining gradient signal from non-worst mammals.
                w = self.sel_max_weight
                cost = w * np.max(SEL, axis=1) + (1 - w) * np.mean(SEL, axis=1) # Shape (num_gen, )

                return cost
        
        
        
        def compute_exposure_levels(self,NL_matrix):
                """ NL_matrix has shape (num_gen, num_var, num_mammals) and it exports SEL in dB ref uPa^2 h """
                Delta_t = self.timestep # NOTE The timestep is in hr hence exposure level is in dB ref uPa^2 h 

                E_i = Delta_t * np.power(10, NL_matrix / 10)
                E_total = np.sum(E_i, axis=1)  # Shape: (num_gen, num_mammals)
                SEL_total = 10 * np.log10(E_total)

                return SEL_total  # Shape: (num_gen, num_mammals)

        def compute_simple_transmission_loss(self, mammal_loc, ship_loc):
                """
                Compute the simple transmission loss (TL) using geodesic distance between ship and mammal locations.

                Args:
                        mammal_loc (numpy.ndarray): Array of shape (N, 2), where each row contains [mammal_lat, mammal_lon].
                        ship_loc (numpy.ndarray): Array of shape (N, 2), where each row contains [ship_lat, ship_lon].
                
                Returns:
                        numpy.ndarray: The transmission loss output, shape (N, num_freq).
                """
                assert mammal_loc.shape[1] == 2, "mammal_loc must have shape (N, 2) with columns [latitude, longitude]"
                assert ship_loc.shape == mammal_loc.shape, "ship_loc must have the same shape as mammal_loc"

                N = mammal_loc.shape[0]

                distances = np.zeros(N)
                for k in range(N):
                        _, _, distance = GEODESIC.inv(
                        ship_loc[k, 1], ship_loc[k, 0], mammal_loc[k, 1], mammal_loc[k, 0]
                        )
                        distances[k] = distance

                distances = np.where(distances == 0, 1e-10, distances)
                transmission_loss = 20 * np.log10(distances)
                model_output = np.tile(transmission_loss.reshape(-1, 1), (1, len(self.freq)))

                return model_output  # Shape: (N, num_freq)

        def compute_tranmission_loss_single_freq(self, mammal_loc, ship_loc):
                """
                Compute the model output for transmission loss (TL) given mammal and ship locations.

                Args:
                        mammal_loc (numpy.ndarray): Array of shape (N, 2), where each row contains [mammal_lat, mammal_lon].
                        ship_loc (numpy.ndarray): Array of shape (N, 2), where each row contains [ship_lat, ship_lon].
                
                Returns:
                        numpy.ndarray: The transmission loss output from the model, shape (N, num_freq)
                """
                assert mammal_loc.shape[1] == 2, "mammal_loc must have shape (N, 2) with columns [latitude, longitude]"
                assert ship_loc.shape == mammal_loc.shape, "ship_loc must have the same shape as mammal_loc"

                N = mammal_loc.shape[0]
                model_input = np.hstack((ship_loc, mammal_loc))  # Shape: (N, 4)

                assert model_input.shape == (N, 4), "model_input must have shape (N, 4)"
                model_output = self.TL_model(model_input)  # Output: (N, num_freq)
                assert model_output.shape[0] == N, "model_output must have the first dimension equal to N"

                # Repeating the single freq to match the shape
                model_output_repeated = np.repeat(model_output, len(self.freq), axis=1)


                return model_output_repeated  # Shape: (N, num_freq)
        

        # NOTE This func was used for multiple freq however was computationally expensive ofr multiple mammals
        # def compute_tranmission_loss(self, mammal_loc, ship_loc):
        #         """
        #         Compute the model output for transmission loss (TL) given mammal and ship locations.

        #         Args:
        #                 mammal_loc (numpy.ndarray): Array of shape (N, 2), where each row contains [mammal_lat, mammal_lon].
        #                 ship_loc (numpy.ndarray): Array of shape (N, 2), where each row contains [ship_lat, ship_lon].
                
        #         Returns:
        #                 numpy.ndarray: The transmission loss output from the model, shape (N, num_freq)
        #         """
        #         assert mammal_loc.shape[1] == 2, "mammal_loc must have shape (N, 2) with columns [latitude, longitude]"
        #         assert ship_loc.shape == mammal_loc.shape, "ship_loc must have the same shape as mammal_loc"

        #         N = mammal_loc.shape[0]
        #         model_input = np.hstack((ship_loc, mammal_loc))  # Shape: (N, 4)

        #         assert model_input.shape == (N, 4), "model_input must have shape (N, 4)"
        #         model_output = self.TL_model(model_input)  # Output: (N, num_freq)

        #         assert model_output.shape[0] == N, "model_output must have the first dimension equal to N"

        #         # Adding the last column to match frequency dimensions (optional based on your data) to match the freq for 10k Hz
        #         last_column = model_output[:, -1].reshape(-1, 1)
        #         model_output = np.hstack((model_output, last_column))

        #         return model_output  # Shape: (N, num_freq)



        def compute_path_dist_vec(self, waypoints: list[HelperPosition]) -> np.ndarray:
                dist_vec = []
                
                # Calculate distance between consecutive waypoints
                for i in range(len(waypoints) - 1):
                        waypoint1 = waypoints[i]
                        waypoint2 = waypoints[i + 1]
                        _, _, distance = GEODESIC.inv(waypoint1.longitude, waypoint1.latitude, waypoint2.longitude, waypoint2.latitude)
                        dist_vec.append(distance)
                
                # Convert meters to Nautical Miles (NM)
                dist_vec = np.array(dist_vec) * 0.000539957
                
                # Calculate cumulative distance and prepend zero
                cumulative_dist = np.cumsum(dist_vec)
                cumulative_dist_with_zero = np.insert(cumulative_dist, 0, 0)
                
                return cumulative_dist_with_zero

        def check_state(self, longitude, latitude):
                point = Point(longitude, latitude)
                for geom in self.shoreline_polygons['geometry']:
                        if isinstance(geom, MultiPolygon):
                                for polygon in geom.geoms:
                                        if polygon.contains(point):
                                                if self.verbose_logging:
                                                        self.get_logger().info(f"State {point} is inside polygon, reversing direction")
                                                return True

                        elif isinstance(geom, Polygon):
                                if geom.contains(point):
                                        if self.verbose_logging:
                                                self.get_logger().info(f"State {point} is inside polygon, reversing direction")
                                        return True
                        return False
                        

        
        def compute_ship_traj(self, time_vec, speed_profile):
                ship_dist_vec = np.cumsum(speed_profile * time_vec, axis=1)  # (num_gen, num_var)
                num_gen, num_var = ship_dist_vec.shape
                flat_dist = ship_dist_vec.ravel()  # (num_gen * num_var,)

                idx = np.searchsorted(self.path_dist_vec, flat_dist, side='right')
                at_start = idx == 0
                at_end = idx >= len(self.path_dist_vec)
                idx_safe = np.clip(idx, 1, len(self.path_dist_vec) - 1)

                x0 = self.path_dist_vec[idx_safe - 1]
                x1 = self.path_dist_vec[idx_safe]
                denom = x1 - x0
                safe_denom = np.where(denom > 0, denom, 1.0)
                w2 = np.clip((flat_dist - x0) / safe_denom, 0.0, 1.0)
                w1 = 1.0 - w2

                lat_vec = w1 * self._waypoint_lats[idx_safe - 1] + w2 * self._waypoint_lats[idx_safe]
                lon_vec = w1 * self._waypoint_lons[idx_safe - 1] + w2 * self._waypoint_lons[idx_safe]

                # Edge cases: before start or past end of route
                lat_vec = np.where(at_start, self._waypoint_lats[0],
                          np.where(at_end,   self._waypoint_lats[-1], lat_vec))
                lon_vec = np.where(at_start, self._waypoint_lons[0],
                          np.where(at_end,   self._waypoint_lons[-1], lon_vec))

                return np.dstack((lat_vec.reshape(num_gen, num_var), lon_vec.reshape(num_gen, num_var)))
    
    
        def _load_csv(self, path: str):
                """Load a layer2_path.csv into (times, lats, lons) numpy arrays."""
                times, lats, lons = [], [], []
                with open(path, newline='') as f:
                        for row in csv_mod.DictReader(f):
                                times.append(float(row['minute']))
                                lats.append(float(row['lat']))
                                lons.append(float(row['lon']))
                return np.array(times), np.array(lats), np.array(lons)

        def compute_mammal_traj(self, time_vec, mammal_states: list[State]):
                """
                Computes the trajectory for multiple mammals.

                For CSV-mode mammals the future positions are interpolated directly
                from layer2_path.csv using simulation_time_min as the time origin.
                For linear-mode mammals the original heading/speed extrapolation is used.

                Returns
                -------
                mammal_pos_vec : (num_mammals, num_var, 2)  — lat/lon per step
                """
                num_mammals = len(mammal_states)
                num_var     = np.shape(time_vec[0, :])[0]
                mammal_pos_vec = np.zeros((num_mammals, num_var, 2))

                for j, mammal_state in enumerate(mammal_states):
                        cfg    = self.mammal_motion_configs.get(j, {})
                        motion = cfg.get('motion', 'linear')

                        if motion == 'csv' and j in self._csv_data:
                                csv_times, csv_lats, csv_lons = self._csv_data[j]
                                # Future time for each optimizer step (minutes)
                                t_future = (self.simulation_time_min
                                            + np.arange(num_var) * self.timestep * 60.0)
                                mammal_pos_vec[j, :, 0] = np.interp(t_future, csv_times, csv_lats)
                                mammal_pos_vec[j, :, 1] = np.interp(t_future, csv_times, csv_lons)

                        else:
                                # Linear motion (original behaviour)
                                mammal_dist_vec = mammal_state.speed * np.ones(num_var) * self.timestep * 60
                                mammal_dist_vec = np.reshape(mammal_dist_vec, (num_var, 1))

                                latitude_vec  = np.zeros(mammal_dist_vec.shape[0])
                                longitude_vec = np.zeros(mammal_dist_vec.shape[0])
                                latitude_vec  = np.insert(latitude_vec,  0, mammal_state.position.latitude)
                                longitude_vec = np.insert(longitude_vec, 0, mammal_state.position.longitude)
                                angle = mammal_state.angle.heading

                                for i, dist in enumerate(mammal_dist_vec):
                                        dest_lon, dest_lat, _ = GEODESIC.fwd(
                                                longitude_vec[i], latitude_vec[i], angle, dist)
                                        if self.check_state(longitude=dest_lon, latitude=dest_lat):
                                                angle = (angle + 180) % 360
                                                dest_lon, dest_lat, _ = GEODESIC.fwd(
                                                        longitude_vec[i], latitude_vec[i], angle, dist)
                                        latitude_vec[i+1]  = dest_lat
                                        longitude_vec[i+1] = dest_lon

                                mammal_pos_vec[j, :, 0] = latitude_vec[1:]
                                mammal_pos_vec[j, :, 1] = longitude_vec[1:]

                return mammal_pos_vec
        

