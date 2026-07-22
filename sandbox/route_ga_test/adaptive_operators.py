"""
Adaptive mutation/crossover rate schedules, copied (not imported) from
v1/v2's speed_optimization/py_pymoo_config.py — identical logic and default
rates. Copied rather than imported because that module's top-level imports
pull in custom_interfaces.msg (a ROS2 package), which would break this
sandbox's no-ROS-dependency guarantee even though these two classes
themselves have no ROS involvement at all.

Both anneal linearly from a high initial rate (favoring exploration) to a
low final rate (favoring exploitation) over the run, keyed off the
algorithm's current generation. Production adopted this specifically to
keep the population from losing diversity too fast. This sandbox's GA hit
exactly that failure mode running pymoo's plain, non-annealed default
operators once search dimensionality went from 6 to 22 free control points:
population diversity (offset spread across individuals) collapsed to
near-zero by generation 100 of a 500-generation run, and every per-mammal
TL trace flatlined by ~generation 150 — 70%+ of the run produced no further
improvement.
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
