"""Plotting utilities for the numerical-stability experiments."""

import matplotlib.pyplot as plt
import numpy as np


def plot_error_histogram(
    errors,
    m,
    n,
    sigma,
    method,
    distribution,
    output_path,
    iterations=None,
):
    values = np.asarray(errors[(m, n)])
    errors_max = np.clip(values, None, 50)

    bins = np.concatenate([
        np.arange(0, 5.1, 0.1),
        [50.0, 50.000000000001],
    ])
    counts, edges = np.histogram(errors_max, bins=bins)

    labels = [str(round(edges[i], 1)) for i in range(len(edges) - 3)]
    labels.append("(5,50]")
    labels.append(">50")

    if iterations is None:
        title = (
            f"Squared error — {method} "
            f"(m={m}, N={n}, sigma={sigma}, {distribution} noise)"
        )
    else:
        title = (
            f"Squared error — {method} "
            f"(m={m}, N={n}, sigma={sigma}, K={iterations}, "
            f"{distribution} noise)"
        )

    plt.figure(figsize=(14, 4))
    x = np.arange(len(counts))
    plt.bar(x, counts)
    plt.xticks(x, labels, rotation=90)
    plt.xlabel("Squared recovery error")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_condition_number_comparison(
    condition_numbers,
    normal_errors,
    cgls_errors,
    m,
    n,
    output_path,
):
    plt.figure(figsize=(8, 5))
    plt.scatter(
        condition_numbers[(m, n)],
        normal_errors[(m, n)],
        alpha=0.5,
        label="Normal Equations",
        marker="o",
        s=8,
    )
    plt.scatter(
        condition_numbers[(m, n)],
        cgls_errors[(m, n)],
        alpha=0.7,
        label="CGLS",
        marker="+",
        s=12,
    )
    plt.xlabel("Condition number")
    plt.ylabel("Squared recovery error")
    plt.xscale("log")
    plt.yscale("log")
    plt.title(f"Condition number vs squared error (m={m}, N={n})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
