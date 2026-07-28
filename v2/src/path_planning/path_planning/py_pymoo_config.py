"""
Adaptive mutation/crossover rate schedules for path_planning's route GA.

Same classes/rates as v2's speed_optimization/py_pymoo_config.py (duplicated
rather than imported — path_planning and speed_optimization are separate
ROS packages with no shared-utility package between them today). Both anneal
linearly from a high initial rate (exploration) to a low final rate
(exploitation) over the run, keyed off the algorithm's current generation.

Necessary here for the same reason it was necessary there: pymoo's plain,
non-annealed default operators let a population of this dimensionality
(route_optimization.num_control_points free lateral-offset variables) collapse to
near-zero diversity within roughly the first 20% of a run, well before
convergence — validated against this exact GA in sandbox/route_ga_test.
"""
from __future__ import annotations

from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation


class AdaptiveMutation(Mutation):
    def __init__(self, initial_rate, final_rate, n_gen):
        super().__init__()
        self.initial_rate = initial_rate
        self.final_rate = final_rate
        self.n_gen = n_gen

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        current_gen = kwargs["algorithm"].n_gen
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
        current_gen = kwargs["algorithm"].n_gen
        rate = self.initial_rate + (self.final_rate - self.initial_rate) * (current_gen / self.n_gen)
        crossover = SBX(prob=rate, eta=15)
        return crossover._do(problem, X, *args, random_state=random_state, **kwargs)
