"""Synthetic data generation used in the least-squares experiments."""

import numpy as np


def generate_data(m, n, sigma, distribution="gaussian"):
    X = np.random.normal(0, 1, (m, n))
    w_true = np.ones(n)

    distribution = distribution.lower()
    if distribution == "gaussian":
        noise = np.random.normal(0, sigma, size=m)
    elif distribution == "cauchy":
        noise = sigma * np.random.standard_cauchy(size=m)
    else:
        raise ValueError("distribution must be 'gaussian' or 'cauchy'")

    y = X @ w_true + noise
    return X, y, w_true
