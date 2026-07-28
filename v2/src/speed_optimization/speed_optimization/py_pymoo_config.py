from pymoo.core.problem import Problem

from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation

from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless — no display needed in container
from pymoo.util.display.output import Output
from custom_interfaces.msg import State, HelperPosition
from pyproj import Geod
import matplotlib.pyplot as plt
import os

from shapely.geometry import Polygon
import pandas as pd

from speed_optimization.py_objective2 import SpeedOptimizationObjective
# Define the geodesic object for WGS84
GEODESIC = Geod(ellps="WGS84")


class SpeedOptimizationProblem(Problem):
    """
    v2 — one decision variable per waypoint (target speed, kn). No distance
    constraint: the route is fixed, so any candidate covers the exact same
    distance by construction. Only the acceleration constraint remains, and
    it uses each candidate's own (variable) segment travel time rather than
    a fixed timestep — see py_objective2.py for the segment-time derivation.
    Compare with v1/src/speed_optimization's py_pymoo_config.py (v1), which has
    both a distance constraint (n_constr=2) and a fixed timestep.
    """

    def __init__(self, n_waypoints, n_obj, n_constr, xl, xu,
                 waypoints: list[HelperPosition], mammal_states: list[State],
                 shoreline_polygons, freq: np.ndarray, ship_type: str, ship_length: float,
                 TL_model_path: str, mammal_motion_configs=None, simulation_time_min=0.0,
                 acc_limit=9.0, sel_max_weight=0.75, time_penalty_weight=10.0,
                 nominal_time_hr=None):
        super().__init__(n_var=n_waypoints, n_obj=n_obj, n_constr=n_constr, xl=xl, xu=xu)
        self.waypoints = waypoints
        self.n_waypoints = n_waypoints
        self.acc_limit = acc_limit  # max |Δspeed| between adjacent waypoints, knots/hr
        self.speed_objective = SpeedOptimizationObjective(
            waypoints=waypoints, mammal_states=mammal_states,
            shoreline_polygons=shoreline_polygons, freq=freq,
            ship_type=ship_type, ship_length=ship_length,
            n_waypoints=n_waypoints, min_v=xl, max_v=xu, TL_model_path=TL_model_path,
            mammal_motion_configs=mammal_motion_configs,
            simulation_time_min=simulation_time_min,
            sel_max_weight=sel_max_weight,
            time_penalty_weight=time_penalty_weight,
            nominal_time_hr=nominal_time_hr,
        )

    def _evaluate(self, x, out, *args, **kwargs):
        # x shape: (gen_size, n_waypoints)
        out["F"] = self.speed_objective.cost_function_noise(x=x)

        # Acceleration constraint: |Δspeed between adjacent waypoints| / segment_time
        # must not exceed acc_limit. Segment time depends on the same avg-speed
        # approximation used in the objective (see py_objective2.py).
        if x.shape[1] >= 2:
            avg_speed = np.clip((x[:, :-1] + x[:, 1:]) / 2.0, 1e-3, None)
            segment_time_hr = (self.speed_objective.segment_distances_nm[np.newaxis, :]
                                / avg_speed)
            acc = np.abs(np.diff(x, axis=1)) / np.clip(segment_time_hr, 1e-6, None)
            acc_constr = np.max(acc, axis=1) - self.acc_limit  # violated (>0) if any leg exceeds acc_limit
        else:
            acc_constr = np.full(x.shape[0], -self.acc_limit)

        out["G"] = acc_constr.reshape(-1, 1)


class SpeedOptimizationCallback(Output):
    def __init__(self, export_path, every_n_gen=50, initial_gen=0, node=None, problem=None):
        super().__init__()
        self.every_n_gen = every_n_gen
        self.export_path = export_path
        self.initial_gen = initial_gen
        self.node = node
        self.problem = problem
        self.min_f_values = []
        self.progress_rows = []  # (generation, f_min, total_time_hr) for ga_progress.csv

    def update(self, algorithm):
        super().update(algorithm)
        F = algorithm.pop.get("F")
        min_f = np.min(F)
        min_f_index = np.argmin(F)
        population_data = algorithm.pop.get("X")
        best_x = population_data[min_f_index, :]
        total_time_hr = (self.problem.speed_objective.compute_total_time_hr(best_x)
                         if self.problem is not None else 0.0)

        if self.node is not None:
            self.node.current_gen = algorithm.n_gen

        self.progress_rows.append((algorithm.n_gen + self.initial_gen, min_f, total_time_hr))

        if algorithm.n_gen % self.every_n_gen == 0 or algorithm.n_gen == 1:
            self.min_f_values.append(min_f)

            if algorithm.n_gen == 1:
                self.print_header()
            self.print_text(algorithm.n_gen, min_f, total_time_hr)

            if self.node is not None:
                # Same "GA running: gen X / Y" format path_planning's route-opti
                # GA (and v1's speed optimizer) already log — lets Start_MUTE.sh's
                # progress bar (and simulator/sim.py's optimizer-progress monitor)
                # parse this GA's progress too, not just route optimization's.
                self.node.get_logger().info(
                    f'GA running: gen {algorithm.n_gen} / {self.node.num_gen}')

            columns = [f"Variable_{i+1}" for i in range(population_data.shape[1])]
            df_population = pd.DataFrame(population_data, columns=columns)
            output_file = f"{self.export_path}/optimal_population_{algorithm.n_gen + self.initial_gen}.csv"
            df_population.to_csv(output_file, index=False)

    def print_header(self):
        header = f"{'n_gen':>10} | {'F_min':>15} | {'Total time (hr)':>16}"
        print("=" * len(header))
        print(header)
        print("=" * len(header))

    def print_text(self, n_gen, min_f, total_time_hr):
        text = f"{n_gen:>10} | {min_f:>15.4f} | {total_time_hr:>16.4f}"
        print(text)


class AdaptiveMutation(Mutation):
    def __init__(self, initial_rate, final_rate, n_gen):
        super().__init__()
        self.initial_rate = initial_rate
        self.final_rate = final_rate
        self.n_gen = n_gen

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        current_gen = kwargs['algorithm'].n_gen
        rate = self.initial_rate + (self.final_rate - self.initial_rate) * (current_gen / self.n_gen)
        mutation = PolynomialMutation(prob=rate, eta=10)
        return mutation._do(problem, X, *args, random_state=random_state, **kwargs)


class AdaptiveCrossover(Crossover):
    def __init__(self, initial_rate, final_rate, n_gen):
        super().__init__(2, 2)
        self.initial_rate = initial_rate
        self.final_rate = final_rate
        self.n_gen = n_gen

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        current_gen = kwargs['algorithm'].n_gen
        rate = self.initial_rate + (self.final_rate - self.initial_rate) * (current_gen / self.n_gen)
        crossover = SBX(prob=rate, eta=15)
        return crossover._do(problem, X, *args, random_state=random_state, **kwargs)
