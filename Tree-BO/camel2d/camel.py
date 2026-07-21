"""Six-Hump Camel 2-D benchmark, negated so we maximise.

Raw six-hump camel (minimised):

    f(x1, x2) = (4 − 2.1·x1² + x1⁴/3)·x1² + x1·x2 + (−4 + 4·x2²)·x2²

on the standard domain x1 ∈ [−3, 3], x2 ∈ [−2, 2].  It has two global
minima f = −1.0316285 at (±0.0898, ∓0.7126).  We negate it so the tree BO
loop maximises: two global maxima u = +1.0316285 at the same locations.

Shape contract: accepts (..., 2) and returns (...).  Unlike the 1-D Forrester
benchmarks it must NOT squeeze the last axis — the two inputs are read as
x[..., 0] and x[..., 1].
"""

from __future__ import annotations

import torch
from torch import Tensor

# Domain as a (2, d) bounds tensor: row 0 = lower, row 1 = upper.
BOUNDS: Tensor = torch.tensor([[-3.0, -2.0], [3.0, 2.0]], dtype=torch.float64)

PARAM_NAMES: list[str] = ["x1", "x2"]

# Both global optima of the negated function (utility maxima).
X_OPTIMA: tuple[tuple[float, float], tuple[float, float]] = (
    (0.0898, -0.7126),
    (-0.0898, 0.7126),
)
X_GLOBAL: tuple[float, float] = X_OPTIMA[0]


def six_hump_camel(x: Tensor) -> Tensor:
    """Negated six-hump camel utility (maximise).

    Accepts shape (..., 2); always returns shape (...).
    Compatible with make_probit_oracle / run_simulation in baseline.py.
    """
    x = torch.as_tensor(x, dtype=torch.float64)
    x1 = x[..., 0]
    x2 = x[..., 1]
    term1 = (4.0 - 2.1 * x1**2 + x1**4 / 3.0) * x1**2
    term2 = x1 * x2
    term3 = (-4.0 + 4.0 * x2**2) * x2**2
    return -(term1 + term2 + term3)


# Ground-truth optimum value — computed from the function, never hardcoded.
F_GLOBAL: float = float(
    six_hump_camel(torch.tensor(X_GLOBAL, dtype=torch.float64))
)


def dense_grid(n: int = 200) -> tuple[Tensor, Tensor, Tensor]:
    """Return (X0, X1, U): meshgrid coords and true utility for plotting.

    X0, X1, U are each (n, n) float64.  Uses "xy" indexing so U[i, j]
    corresponds to (X0[i, j], X1[i, j]).
    """
    xs = torch.linspace(BOUNDS[0, 0], BOUNDS[1, 0], n, dtype=torch.float64)
    ys = torch.linspace(BOUNDS[0, 1], BOUNDS[1, 1], n, dtype=torch.float64)
    X0, X1 = torch.meshgrid(xs, ys, indexing="xy")
    grid = torch.stack([X0.reshape(-1), X1.reshape(-1)], dim=-1)
    U = six_hump_camel(grid).reshape(X0.shape)
    return X0, X1, U
