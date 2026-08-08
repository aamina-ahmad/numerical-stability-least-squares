# Numerical Stability in Least Squares

A numerical experiment comparing the **Normal Equations** with **Conjugate Gradient for Least Squares (CGLS)** under changing matrix dimensions, conditioning, iteration counts and noise distributions.

The project investigates a practical numerical-analysis question:

> When does a mathematically valid least-squares formulation become numerically unreliable, and how much can an iterative method improve the solution?

The experiments use repeated synthetic least-squares problems to analyse recovery error under both **Gaussian** and **heavy-tailed Cauchy noise**.

---

## Overview

For a linear model

$$
y = Xw_{\text{true}} + \varepsilon
$$

the goal is to recover the true parameter vector $w_{\text{true}}$ from noisy observations.

In the experiments:

- $X$ has iid standard Gaussian entries
- $w_{\text{true}}$ is the all-ones vector
- recovery quality is measured using squared parameter error
- each configuration is repeated across **1,000 independent trials**
- the matrix dimensions are varied to move from poorly conditioned to better-conditioned systems

The two solvers compared are:

1. **Normal Equations**
2. **Conjugate Gradient for Least Squares (CGLS)**

---

## Why Numerical Stability Matters

The Normal Equations solve

$$
X^T X w = X^T y
$$

through the explicit expression

$$
w = (X^T X)^{-1} X^T y
$$

This formulation is mathematically correct, but forming $X^T X$ can worsen numerical conditioning.

A key relationship is

$$
\kappa(X^T X) = \kappa(X)^2
$$

so an already ill-conditioned design matrix can become substantially more sensitive when the Normal Equations are formed.

CGLS instead works through iterative matrix-vector operations involving $X$ and $X^T$, avoiding the explicit formation and inversion of $X^T X$.

---

## Experiment Design

The main problem dimensions are:

| Observations $m$ | Parameters $N$ | Interpretation |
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

where $K$ is the number of CGLS iterations.

Each configuration is evaluated across:

```text
1,000 independent trials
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

Using the explicit inverse is deliberate because the purpose of the project is to examine the numerical behaviour of this formulation rather than replace it with a more numerically stable production solver.

The key issue is that the condition number is effectively squared when $X^T X$ is formed.

As a result, errors and perturbations can be amplified substantially when $X$ is already poorly conditioned.

---

## Solver 2: CGLS

Conjugate Gradient for Least Squares is an iterative alternative.

CGLS starts from a zero parameter vector and repeatedly updates:

- the residual
- the transformed residual
- the search direction
- the parameter estimate

Rather than explicitly forming and inverting $X^T X$, the method uses repeated matrix-vector operations involving $X$ and $X^T$.

The experiments compare:

```text
K = 5
K = 50
```

to study how the number of iterations affects recovery accuracy.

A small value of $K$ can leave the solution under-converged, while a larger value can improve recovery at the cost of additional computation.

---

## Recovery Metric

For every trial, solver accuracy is measured using:

$$
\|w - w_{\text{true}}\|_2^2
$$

A value close to zero means that the true parameter vector has been accurately recovered.

The error distributions are displayed using categorical histograms with:

- fine bins between 0 and 5
- a `(5,50]` category
- a final `>50` category

This makes severe solver failures easy to identify.

---

## Main Findings

### 1. Conditioning dominates the difficult cases

For the square $100 \times 100$ system, the Normal Equations frequently produce very large recovery errors.

Reducing the Gaussian noise level improves the results only slightly because the main source of instability is the conditioning of the system rather than the noise magnitude alone.

As the system becomes more overdetermined, the matrix becomes better conditioned and recovery improves considerably.

---

### 2. CGLS is more stable in poorly conditioned systems

CGLS performs better than the Normal Equations in the difficult square and near-square systems.

The improvement is especially visible when increasing the number of CGLS iterations from:

```text
K = 5
```

to:

```text
K = 50
```

This reflects the advantage of avoiding the explicit formation and inversion of $X^T X$.

---

### 3. Additional iterations matter most when the system is difficult

When the system is already well-conditioned, CGLS converges quickly and the choice of $K$ has relatively little impact.

For poorly conditioned systems, however, too few iterations can leave the approximation under-converged.

This produces a trade-off between numerical accuracy and computational cost.

---

### 4. Condition number predicts numerical difficulty

The project also directly compares the condition number

$$
\kappa(X)
$$

with squared recovery error.

For poorly conditioned systems, larger condition numbers are associated with much larger Normal Equations errors.

CGLS generally produces lower errors across the same range of condition numbers.

For the strongly overdetermined system, condition numbers are much smaller and both methods perform similarly.

---

## Condition Number Analysis

The condition number measures the sensitivity of the system to perturbations in the input data.

A large value of

$$
\kappa(X)
$$

indicates that relatively small changes in $X$ or $y$ may produce large changes in the estimated parameter vector.

The project plots:

$$
\kappa(X)
$$

against:

$$
\|w - w_{\text{true}}\|_2^2
$$

for both Normal Equations and CGLS.

The resulting scatter plots show that the Normal Equations become increasingly unreliable as conditioning worsens.

CGLS is less sensitive to this deterioration.

---

## Heavy-Tailed Noise Experiment

The experiment is repeated using Cauchy noise:

```python
noise = sigma * np.random.standard_cauchy(size=m)
```

Unlike Gaussian noise, the Cauchy distribution is heavy-tailed and produces extreme observations much more frequently.

This experiment highlights an important distinction between **numerical stability** and **statistical robustness**.

Even when the matrix is reasonably well-conditioned, ordinary least squares can perform poorly under Cauchy noise because the squared-error objective is highly sensitive to extreme observations.

This produces two separate sources of failure:

- **numerical instability**, driven by matrix conditioning and the solver
- **statistical sensitivity**, driven by the least-squares objective under heavy-tailed noise

Improving the numerical solver does not automatically make ordinary least squares robust to extreme outliers.

---

## Gaussian vs Cauchy Noise

Under Gaussian noise, least squares is well suited to the assumed error structure and performs increasingly well as conditioning improves.

Under Cauchy noise, extreme deviations are much more common.

Because least squares squares the residuals, large deviations receive disproportionately large weight.

This can lead to poor parameter recovery even when the numerical conditioning of the system itself is not the main issue.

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

Generates:

- Gaussian design matrices
- the true parameter vector
- Gaussian noise
- Cauchy noise

### `src/solvers.py`

Contains the two least-squares methods:

- Normal Equations
- CGLS

### `src/experiments.py`

Runs the repeated numerical experiments and records:

- recovery errors
- condition numbers
- results across different problem dimensions
- results across different noise levels
- results across different CGLS iteration counts

### `src/plots.py`

Contains the visualisation functions for:

- squared-error histograms
- condition-number scatter plots

### `run_experiments.py`

Runs the full experiment suite and saves the generated figures.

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

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the full experiment:

```bash
python run_experiments.py
```

On Windows:

```bash
py -m pip install -r requirements.txt
py run_experiments.py
```

The generated figures will be saved in:

```text
results/
```

---

## Faster Test Run

The full experiment uses 1,000 trials for each configuration and can therefore take some time to run.

A smaller test run can be used to verify that everything is working:

```bash
python run_experiments.py --trials 100
```

On Windows:

```bash
py run_experiments.py --trials 100
```

This changes only the number of repeated trials.

The numerical methods and experiment structure remain unchanged.

---

## Technologies

The project uses:

- Python
- NumPy
- Matplotlib
- numerical linear algebra
- repeated simulation experiments

---

## Quantitative Relevance

The numerical issues explored in this project appear throughout quantitative modelling.

Poorly conditioned matrices can arise in:

- regression with highly correlated predictors
- factor models
- covariance estimation
- portfolio optimisation
- calibration problems
- inverse problems
- high-dimensional statistical estimation

The project demonstrates that a mathematically correct solution method is not necessarily a numerically reliable one.

The implementation used to solve a model can therefore materially affect the quality of the final result.

---

## Numerical Stability vs Statistical Robustness

One of the main conclusions of the project is that numerical stability and statistical robustness are separate issues.

CGLS can improve numerical behaviour when the least-squares system is poorly conditioned.

However, replacing the Normal Equations with a more stable numerical method does not solve the sensitivity of least squares to extreme heavy-tailed observations.

This distinction is important in practical modelling:

```text
Poor conditioning
        ↓
Numerical instability
        ↓
Choice of numerical solver matters
```

while:

```text
Extreme heavy-tailed observations
        ↓
Statistical sensitivity
        ↓
Choice of loss function / estimator matters
```

---

## Potential Extensions

Possible extensions to the project include:

- comparison with `numpy.linalg.lstsq`
- QR decomposition
- SVD-based least squares
- regularised least squares
- ridge regression
- preconditioned CGLS
- convergence diagnostics
- runtime benchmarking
- larger high-dimensional systems
- robust regression under heavy-tailed noise

These would extend the project from a comparison of two least-squares methods into a broader study of numerical and statistical robustness.

---

## Key Takeaways

The main conclusions are:

1. **Conditioning is a major determinant of least-squares numerical stability.**
2. **Forming $X^T X$ can substantially worsen an already ill-conditioned problem.**
3. **CGLS is more stable than the explicit Normal Equations formulation in difficult systems.**
4. **The number of CGLS iterations affects recovery when the system is poorly conditioned.**
5. **Both methods perform well when the system is sufficiently well-conditioned.**
6. **Heavy-tailed Cauchy noise exposes a separate limitation of least squares that cannot be solved purely by changing the numerical algorithm.**

---

## Disclaimer

This repository is an educational and portfolio project focused on numerical methods and statistical modelling.

All experiment data is synthetically generated.