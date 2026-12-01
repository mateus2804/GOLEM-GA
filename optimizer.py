import numpy as np
from golem import GOLEM_GA

from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM

from pymoo.optimize import minimize


def run_golem_ga(problem, pop_size=100, crossover_prob=0.7, mutation_prob=0.01, n_gen=1000, seed=42):
    algorithm = GA(pop_size=pop_size,
                        crossover=SBX(
                        prob=crossover_prob,
                        eta=20),
                   mutation=PM(
                        prob=mutation_prob,
                        prob_var=1/(problem.dim**2),
                        eta=15),
                   eliminate_duplicates=True)

    res = minimize(problem, algorithm, termination=("n_gen", n_gen), seed=seed, verbose=False)

    return res.X

    