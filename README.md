# Numerical Stability in Least Squares

A numerical experiment comparing the **Normal Equations** with **Conjugate Gradient for Least Squares (CGLS)** under changing matrix dimensions, conditioning, iteration counts and noise distributions.

The project studies a practical numerical-analysis question:

> When does a mathematically valid least-squares formulation become numerically unreliable, and how much can an iterative method improve the solution?

The experiments use repeated synthetic least-squares problems to analyse recovery error under both **Gaussian** and **heavy-tailed Cauchy noise**.

---

## Overview

For a linear model

\[
y = Xw_{\text{true}} + \varepsilon,
\]

the goal is to recover the true parameter vector \(w_{\text{true}}\) from noisy observations.

In the experiments:

- \(X\) has iid standard Gaussian entries
- \(w_{\text{true}}\) is the all-ones vector
- recovery quality is measured using squared parameter error
- each configuration is repeated across **1,000 Monte Carlo trials**
- the matrix dimensions are varied to move from poorly conditioned to better-conditioned systems

The two solvers compared are:

1. **Normal Equations**
2. **Conjugate Gradient for Least Squares (CGLS)**

---

## Why Numerical Stability Matters

The Normal Equations solve

\[
X^T X w = X^T y
\]

through the explicit expression

\[
w = (X^T X)^{-1}X^T y.
\]

This formulation is mathematically correct, but forming \(X^T X\) can worsen numerical conditioning.

A key relationship is approximately

\[
\kappa(X^T X) = \kappa(X)^2,
\]

so an already ill-conditioned design matrix can become substantially more sensitive when the Normal Equations are formed.

CGLS instead works through iterative matrix-vector operations involving \(X\) and \(X^T\), avoiding the explicit formation and inversion of \(X^T X\).

---

## Experiment Design

The main problem dimensions are:

| Observations \(m\) | Parameters \(N\) | Interpretation |
|---:|---:|---|
| 100 | 100 | Square system |
| 101 | 100 | Nearly square, slightly overdetermined |
| 400 | 100 | Strongly overdetermined |

Gaussian noise is tested at:

```text
sigma = 0.5
sigma = 0.1
```

CGLS is tested using:

```text
K = 5
K = 50
```

where \(K\) is the number of CGLS iterations.

Each configuration is evaluated across:

```text
1,000 trials
```

The same trial seed is used for the two solution methods so that solver comparisons are made on the same generated systems.

---

## Project Workflow

```mermaid
flowchart LR
    A[Generate Gaussian matrix X] --> B[Set true parameter vector]
    B --> C[Add Gaussian or Cauchy noise]
    C --> D[Construct y = Xw + noise]

    D --> E1[Normal Equations]
    D --> E2[CGLS]

    E1 --> F[Recover parameter vector]
    E2 --> F

    F --> G[Squared recovery error]
    G --> H1[Error histograms]
    G --> H2[Condition-number analysis]

    H1 --> I[Compare dimensions, noise and iterations]
    H2 --> I
```

---

## Solver 1: Normal Equations

The implementation intentionally follows the explicit Normal Equations formulation:

```python
def normal_equations(X, y):
    XtX = X.T @ X
    Xty = X.T @ y
    XtX_inv = np.linalg.inv(XtX)
    return XtX_inv @ Xty
```

Using the explicit inverse is deliberate here because the objective of the project is to examine the numerical behaviour of this formulation rather than replace it with a more stable production solver.

---

## Solver 2: CGLS

CGLS starts from a zero parameter vector and iteratively updates the residual and search direction.

At each iteration it performs matrix-vector operations with \(X\) and \(X^T\), producing an increasingly refined approximation to the least-squares solution.

The experiments compare:

```text
K = 5
K = 50
```

to study the trade-off between incomplete convergence and additional computation.

---

## Recovery Metric

For every trial, solver accuracy is measured using:

\[
\|w - w_{\text{true}}\|_2^2.
\]

A value close to zero means that the true parameter vector has been accurately recovered.

The project uses categorical error histograms with fine bins between 0 and 5, a `(5,50]` category and a final `>50` category to make catastrophic solver failures visible.

---

## Main Findings

### 1. Conditioning dominates the difficult cases

For the square \(100 \times 100\) system, the Normal Equations frequently produce very large recovery errors.

Reducing the Gaussian noise level helps only modestly because the main source of instability is the conditioning of the system rather than the noise magnitude alone.

As the system becomes more overdetermined, the matrix becomes substantially better conditioned and both solvers become more reliable.

### 2. CGLS is more robust in poorly conditioned systems

CGLS shows a meaningful improvement over the Normal Equations in the difficult near-square cases.

The improvement is especially clear when increasing the iteration count from \(K=5\) to \(K=50\).

This illustrates the numerical advantage of avoiding the direct formation and inversion of \(X^T X\).

### 3. Additional iterations matter most when the problem is difficult

When the system is already well-conditioned, both \(K=5\) and \(K=50\) can recover the true parameter vector accurately.

In poorly conditioned systems, however, too few CGLS iterations leave the approximation under-converged.

### 4. Condition number predicts numerical difficulty

The project directly compares

\[
\kappa(X)
\]

with squared recovery error.

In the poorly conditioned systems, larger condition numbers are associated with substantially larger Normal Equations error, while CGLS tends to remain lower.

As the system becomes strongly overdetermined, condition numbers fall sharply and the two methods behave similarly.

---

## Heavy-Tailed Noise Experiment

The experiment is repeated using Cauchy noise:

```python
noise = sigma * np.random.standard_cauchy(size=m)
```

Unlike Gaussian noise, the Cauchy distribution has heavy tails and can generate extreme observations frequently.

The results show that even when the matrix is well-conditioned, least squares can perform poorly under Cauchy noise.

This separates two different sources of failure:

- **numerical instability**, driven by matrix conditioning and the solver
- **statistical sensitivity**, driven by the squared-error objective under extreme heavy-tailed observations

Improving the numerical solver cannot by itself make ordinary least squares robust to a noise distribution dominated by large outliers.

---

## Repository Structure

```text
numerical-stability-least-squares/
│
├── README.md
├── requirements.txt
├── .gitignore
├── run_experiments.py
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── solvers.py
│   ├── experiments.py
│   └── plots.py
│
└── results/
    └── README.md
```

### `src/data.py`

Generates Gaussian design matrices, the true parameter vector and either Gaussian or Cauchy noise.

### `src/solvers.py`

Contains the two least-squares methods being compared:

- explicit Normal Equations
- CGLS

### `src/experiments.py`

Runs the repeated Monte Carlo recovery experiments and optionally records matrix condition numbers.

### `src/plots.py`

Contains the error-distribution and condition-number visualisations.

### `run_experiments.py`

Reproduces the full experiment suite and saves the generated figures.

---

## Running the Project

Clone the repository:

```bash
git clone https://github.com/aamina-ahmad/numerical-stability-least-squares.git
```

Move into the project directory:

```bash
cd numerical-stability-least-squares
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the original 1,000-trial experiment design:

```bash
python run_experiments.py
```

On Windows:

```bash
py -m pip install -r requirements.txt
py run_experiments.py
```

The generated figures will be written to:

```text
results/
```

---

## Faster Test Run

The full experiment is computationally intensive because the solvers are repeatedly evaluated across multiple dimensions and parameter settings.

To verify the code quickly before running all 1,000 trials:

```bash
python run_experiments.py --trials 100
```

or on Windows:

```bash
py run_experiments.py --trials 100
```

This changes only the number of Monte Carlo repetitions, not the solver definitions or experiment structure.

---

## Technologies

- Python
- NumPy
- Matplotlib
- Monte Carlo simulation
- Numerical linear algebra

---

## Quantitative Relevance

Although the experiment is framed around least-squares recovery, the underlying issues appear throughout quantitative modelling.

Ill-conditioned matrices can arise in:

- regression with highly correlated predictors
- covariance estimation
- factor models
- portfolio optimisation
- inverse problems
- calibration procedures
- high-dimensional statistical estimation

The project demonstrates why choosing a mathematically valid formulation is not enough: the numerical properties of the algorithm can materially affect the reliability of the result.

---

## Potential Extensions

Possible extensions include:

- comparison with `numpy.linalg.lstsq`
- QR decomposition
- SVD-based least squares
- regularised regression
- preconditioned CGLS
- convergence diagnostics
- runtime benchmarking
- larger high-dimensional systems
- robust regression under heavy-tailed noise

These would extend the project from a two-method stability study into a broader benchmark of numerical and statistical robustness.

---

## Disclaimer

This repository is an educational and portfolio project focused on numerical methods and statistical modelling.

All experiment data is synthetically generated.
