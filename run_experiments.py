"""Reproduce the numerical-stability experiments and save figures."""

import argparse
from pathlib import Path

from src.experiments import (
    DEFAULT_CGLS_ITERATIONS,
    DEFAULT_DIMENSIONS,
    DEFAULT_SIGMAS,
    error_generator,
)
from src.plots import (
    plot_condition_number_comparison,
    plot_error_histogram,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run least-squares numerical-stability experiments."
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1000,
        help="Monte Carlo trials per configuration (default: 1000).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="Directory where generated figures are saved.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Running experiments with {args.trials} trials per configuration...")

    for sigma in DEFAULT_SIGMAS:
        errors = error_generator(
            sigma=sigma,
            trials=args.trials,
            distribution="gaussian",
        )
        for m, n in DEFAULT_DIMENSIONS:
            output = args.output / f"gaussian_normal_m{m}_n{n}_sigma{sigma}.png"
            plot_error_histogram(
                errors, m, n, sigma,
                "Normal Equations", "Gaussian", output
            )
            print(f"Saved {output}")

    for sigma in DEFAULT_SIGMAS:
        for k in DEFAULT_CGLS_ITERATIONS:
            errors = error_generator(
                sigma=sigma,
                trials=args.trials,
                iterations=k,
                distribution="gaussian",
            )
            for m, n in DEFAULT_DIMENSIONS:
                output = args.output / (
                    f"gaussian_cgls_m{m}_n{n}_sigma{sigma}_k{k}.png"
                )
                plot_error_histogram(
                    errors, m, n, sigma,
                    "CGLS", "Gaussian", output,
                    iterations=k,
                )
                print(f"Saved {output}")

    normal_errors, condition_numbers = error_generator(
        sigma=0.5,
        trials=args.trials,
        distribution="gaussian",
        return_condition_numbers=True,
    )
    cgls_errors = error_generator(
        sigma=0.5,
        trials=args.trials,
        iterations=50,
        distribution="gaussian",
    )

    for m, n in DEFAULT_DIMENSIONS:
        output = args.output / f"condition_number_m{m}_n{n}.png"
        plot_condition_number_comparison(
            condition_numbers,
            normal_errors,
            cgls_errors,
            m,
            n,
            output,
        )
        print(f"Saved {output}")

    normal_cauchy = error_generator(
        sigma=0.5,
        trials=args.trials,
        distribution="cauchy",
    )
    cgls_cauchy = error_generator(
        sigma=0.5,
        trials=args.trials,
        iterations=50,
        distribution="cauchy",
    )

    for m, n in DEFAULT_DIMENSIONS:
        normal_output = args.output / f"cauchy_normal_m{m}_n{n}.png"
        cgls_output = args.output / f"cauchy_cgls_m{m}_n{n}_k50.png"

        plot_error_histogram(
            normal_cauchy, m, n, 0.5,
            "Normal Equations", "Cauchy", normal_output
        )
        plot_error_histogram(
            cgls_cauchy, m, n, 0.5,
            "CGLS", "Cauchy", cgls_output,
            iterations=50,
        )

        print(f"Saved {normal_output}")
        print(f"Saved {cgls_output}")


if __name__ == "__main__":
    main()
