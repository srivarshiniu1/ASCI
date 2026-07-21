"""Forrester (2008) 1-D benchmark, negated so we maximise.

  utility(x) = −(6x − 2)² · sin(12x − 4)   on  x ∈ [0, 1]

Global maximum at X_GLOBAL ≈ 0.7572 (utility ≈ 6.02).
Interior local maximum at X_LOCAL ≈ 0.1460 (utility ≈ 0.98).
"""

import torch
from torch import Tensor

X_GLOBAL: float = 0.7572
X_LOCAL: float = 0.1460


def forrester(x: Tensor) -> Tensor:
    """Negated Forrester utility.

    Accepts shape (n,) or (n, 1); always returns (n,).
    Compatible with make_oracle(forrester) in baseline.py.
    """
    v = x.squeeze(-1) if x.ndim == 2 else x
    return -((6 * v - 2) ** 2 * torch.sin(12 * v - 4))


# Scalar ground-truth values derived from the function (never hardcoded).
F_GLOBAL: float = float(forrester(torch.tensor([X_GLOBAL], dtype=torch.float64)))
F_LOCAL: float = float(forrester(torch.tensor([X_LOCAL], dtype=torch.float64)))


def dense_grid(n: int = 512) -> tuple[Tensor, Tensor]:
    """Return (X, u_true): X is (n, 1) float64, u_true is (n,) float64."""
    X = torch.linspace(0.0, 1.0, n, dtype=torch.float64).unsqueeze(1)
    u_true = forrester(X)
    return X, u_true
