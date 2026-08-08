"""Monte Carlo experiments for numerical stability in least squares."""

import numpy as np

from .data import generate_data
from .solvers import cgls, normal_equations


DEFAULT_DIMENSIONS = [(100, 100), (101, 100), (400, 100)]
DEFAULT_SIGMAS = [0.5, 0.1]
DEFAULT_CGLS_ITERATIONS = [5, 50]
DEFAULT_TRIALS = 1000


def error_generator(
    sigma,
    dimensions=DEFAULT_DIMENSIONS,
    trials=DEFAULT_TRIALS,
    iterations=None,
    distribution="gaussian",
    return_condition_numbers=False,
):
    errors = {}
    condition_numbers = {}

    for m, n in dimensions:
        errors[(m, n)] = []
        condition_numbers[(m, n)] = []

        for trial in range(trials):
            np.random.seed(trial)
            X, y, w_true = generate_data(
                m, n, sigma, distribution=distribution
            )

            if return_condition_numbers:
                condition_numbers[(m, n)].append(float(np.linalg.cond(X)))

            if iterations is None:
                w = normal_equations(X, y)
            else:
                w = cgls(X, y, iterations)

            error = float(np.linalg.norm(w - w_true) ** 2)
            errors[(m, n)].append(error)

    if return_condition_numbers:
        return errors, condition_numbers
    return errors
