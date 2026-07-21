"""Piecewise mirrored Forrester benchmark (1-D, maximise).

  u(x) = g(2x)                  for x ≤ 0.5   [left basin]
  u(x) = SCALE_RIGHT·g(2(1−x))  for x > 0.5   [right basin]

where g(t) = −(6t−2)²·sin(12t−4) is the standard negated Forrester function.
SCALE_RIGHT = 0.97 breaks the mirror symmetry so the left basin contains the
unique global optimum.

Valley at x = 0.5: u ≈ −15.8.  Both peaks ≈ 6.0.  The 3 % gap is deliberately
small so a chain trajectory has a non-trivial chance of converging to the wrong
basin — exactly the condition that makes backtracking useful.
"""

from __future__ import annotations

import torch
from torch import Tensor

from bench.forrester import forrester as _g, X_GLOBAL as _XG

SCALE_RIGHT: float = 0.97

# True peak locations derived from the standard Forrester global max location.
X_PEAK_LEFT:  float = _XG / 2.0        # ≈ 0.3786  (global optimum)
X_PEAK_RIGHT: float = 1.0 - _XG / 2.0  # ≈ 0.6214  (secondary peak)

PEAKS: tuple[float, float] = (X_PEAK_LEFT, X_PEAK_RIGHT)


def mirrored_forrester(x: Tensor) -> Tensor:
    """Piecewise mirrored Forrester utility.

    Accepts shape (n,) or (n, 1); always returns (n,).
    """
    v = x.squeeze(-1) if x.ndim == 2 else x
    left  = _g(2.0 * v)
    right = SCALE_RIGHT * _g(2.0 * (1.0 - v))
    return torch.where(v <= 0.5, left, right)


# Ground-truth peak values — computed once, never hardcoded.
F_GLOBAL:     float = float(mirrored_forrester(torch.tensor([X_PEAK_LEFT],  dtype=torch.float64)))
F_PEAK_RIGHT: float = float(mirrored_forrester(torch.tensor([X_PEAK_RIGHT], dtype=torch.float64)))

F_PEAKS: tuple[float, float] = (F_GLOBAL, F_PEAK_RIGHT)


def basin_of(x: float | Tensor) -> int:
    """Return 0 for the left basin (x ≤ 0.5) or 1 for the right basin."""
    v = float(x.squeeze()) if isinstance(x, Tensor) else float(x)
    return 0 if v <= 0.5 else 1


def dense_grid(n: int = 512) -> tuple[Tensor, Tensor]:
    """Return (X, u_true): X is (n, 1) float64, u_true is (n,) float64."""
    X = torch.linspace(0.0, 1.0, n, dtype=torch.float64).unsqueeze(1)
    return X, mirrored_forrester(X)
