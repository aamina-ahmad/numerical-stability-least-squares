"""Least-squares solvers used in the numerical-stability comparison."""

import numpy as np


def normal_equations(X, y):
    """Explicit Normal Equations solver retained for stability analysis."""
    XtX = X.T @ X
    Xty = X.T @ y
    XtX_inv = np.linalg.inv(XtX)
    return XtX_inv @ Xty


def cgls(X, y, iterations):
    """Conjugate Gradient for Least Squares."""
    n = X.shape[1]
    w = np.zeros(n)
    r = y - X @ w
    s = X.T @ r
    p = s.copy()

    for _ in range(iterations):
        q = X @ p
        sTs = s.T @ s
        qTq = q.T @ q

        if qTq == 0:
            break

        alpha = sTs / qTq
        w = w + alpha * p
        r = r - alpha * q

        s_new = X.T @ r
        sTs_new = s_new.T @ s_new

        if sTs == 0:
            break

        beta = sTs_new / sTs
        p = s_new + beta * p
        s = s_new

    return w
