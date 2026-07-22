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

from speed_optimization.py_util import calculate_path_length
from speed_optimization.py_objective2 import SpeedOptimizationObjective
# Define the geodesic object for WGS84
GEODESIC = Geod(ellps="WGS84")

class SpeedOptimizationProblem(Problem):
    def __init__(self, n_var, n_obj, n_constr, xl, xu, timestep, waypoints: list[HelperPosition], mammal_states:list[State], shoreline_polygons: list[Polygon], freq: np.ndarray, ship_type: str, ship_length: float, extra_time: float, TL_model_path: str, mammal_motion_configs=None, simulation_time_min=0.0, acc_limit=1.5, sel_max_weight=0.75, dist_tolerance_nm=0.1):
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr, xl=xl, xu=xu)
        self.waypoints = waypoints
        self.path_length = calculate_path_length(waypoints)
        self.timestep = timestep
        self.acc_limit = acc_limit  # max |Δspeed| between consecutive timesteps, knots/hr (from voyage_config.yaml)
        self.dist_tolerance_nm = dist_tolerance_nm  # allowed |distance - path_length| slack, NM (from voyage_config.yaml)
        self.extra_time = extra_time  # Extra time due to divisiblity(hrs)
        self.speed_objective = SpeedOptimizationObjective(timestep=timestep, waypoints=waypoints, mammal_states=mammal_states,
                                                           shoreline_polygons=shoreline_polygons, freq=freq,
                                                           ship_type=ship_type, ship_length=ship_length, n_var=n_var, min_v=xl, max_v=xu, TL_model_path=TL_model_path,
                                                           mammal_motion_configs=mammal_motion_configs,
                                                           simulation_time_min=simulation_time_min,
                                                           sel_max_weight=sel_max_weight)


    def _evaluate(self, x, out, *args, **kwargs):
        # Note that x has shape of (gen_size,n_decision_vars)
        # out["F"] must have shape (gen_size,)
        travelled_distance = np.sum(x * self.timestep, axis=1)  # Shape: (gen_size,)
        extra_travelled_distance = self.extra_time * self.timestep * x[:, -1]  # Shape: (gen_size,)
        total_travelled_distance = travelled_distance + extra_travelled_distance

        out["F"] = self.speed_objective.cost_function_noise(x=x)

        dist_constr = np.abs(total_travelled_distance - self.path_length) - self.dist_tolerance_nm

        if x.shape[1] >= 2:
            acc = self.calculate_acc(x, self.timestep)  # Shape: (gen_size, n_var-1)
            acc_constr = np.max(np.abs(acc), axis=1) - self.acc_limit  # violated (>0) if any leg exceeds acc_limit
        else:
            # Single-timestep problem (e.g. near end of voyage): no consecutive legs to constrain
            acc_constr = np.full(x.shape[0], -self.acc_limit)

        out["G"] = np.column_stack([dist_constr, acc_constr])

    def calculate_acc(self, x: np.ndarray, timestep: float):
        """
        Calculates the difference of consecutive columns for each row in a matrix.

        Parameters:
            x (numpy.ndarray): Input matrix of size (n, m).

        Returns:
            numpy.ndarray: Output matrix of size (n, m-1)which is the acc of each sailing leg in NM/h^2 or knots/h
        """
        if x.shape[1] < 2:
            raise ValueError("Input matrix must have at least two columns.")

        # Compute the difference along columns (axis=1)
        acc = np.diff(x, axis=1) / timestep
        return acc

class SpeedOptimizationCallback(Output):
    def __init__(self, export_path, every_n_gen=50, initial_gen=0, node=None):
        super().__init__()
        self.every_n_gen = every_n_gen
        self.export_path = export_path
        self.initial_gen = initial_gen
        self.node = node
        self.min_f_values = []
        self.progress_rows = []  # (generation, f_min, path_diff) for ga_progress.csv

    def update(self, algorithm):
        super().update(algorithm)
        F = algorithm.pop.get("F")
        min_f = np.min(F)
        min_f_index = np.argmin(F)
        population_data = algorithm.pop.get("X")
        total_travelled_distance = np.sum(population_data[min_f_index, :] * algorithm.problem.timestep)
        path_diff = np.abs(total_travelled_distance - algorithm.problem.path_length).min()

        # Update node's current_gen so the ROS callback can report progress
        if self.node is not None:
            self.node.current_gen = algorithm.n_gen

        # Buffer every generation for the CSV
        self.progress_rows.append((algorithm.n_gen + self.initial_gen, min_f, path_diff))

        if algorithm.n_gen % self.every_n_gen == 0 or algorithm.n_gen == 1:
            self.min_f_values.append(min_f)

            if algorithm.n_gen == 1:
                self.print_header()
            self.print_text(algorithm.n_gen, min_f, path_diff)

            columns = [f"Variable_{i+1}" for i in range(population_data.shape[1])]
            df_population = pd.DataFrame(population_data, columns=columns)
            output_file = f"{self.export_path}/optimal_population_{algorithm.n_gen + self.initial_gen}.csv"
            df_population.to_csv(output_file, index=False)
            
            # self.plot_and_export(algorithm.n_gen, X, min_f) # NOTE This plotting is to view the intermediate solutions

    def print_header(self):
        header = f"{'n_gen':>10} | {'F_min':>15} | {'Path_diff':>15}"
        print("=" * len(header))
        print(header)
        print("=" * len(header))

    def print_text(self, n_gen, min_f, path_diff):
        text = f"{n_gen:>10} | {min_f:>15.4f} | {path_diff:>15.4f}"
        print(text)

    def plot_and_export(self, n_gen, X, min_f):

        
        # Plot X values
        plt.figure(figsize=(8, 6))
        plt.plot(X, label='Design Variables', marker='o', linestyle='-')
        plt.title(f"Generation: {n_gen}, F_min: {min_f:.4f}", fontsize=14)
        plt.xlabel("Design Variable Index", fontsize=12)
        plt.ylabel("Value", fontsize=12)
        plt.grid(True)

        # Define output directory and filename
        output_dir = "/workspaces/MUTE_v1/imgs"
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.join(output_dir, f"X_plot_gen_{n_gen}.png")

        # Save plot as PNG
        plt.savefig(filename, dpi=300)
        plt.close()

        print(f"Plot for generation {n_gen} exported to {filename}")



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