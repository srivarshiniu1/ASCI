"""SignFlippedRidge benchmark — foreign preference edges are *actively wrong*.

Motivation
----------
The per-edge weighting layer can only ever help on a latent where evidence
gathered in one region becomes *misleading* elsewhere. On the six-hump camel
foreign evidence never goes stale — the same monotone trends hold across the
whole domain — so downweighting a foreign edge can only discard information and
the weighted arm loses. This latent is built to be the opposite case: a
preference learned in one basin points the wrong way in the other.

Construction (maximise)
-----------------------
    u*(x) = M(x) + rho * s(x) * tanh(g * (w . x))

  M(x)   two equal-height isotropic Gaussian basins, centred at x0 = -sep and
         x0 = +sep (all other coordinates 0), amplitude 1.0, width basin_w.
  s(x)   (1 - flip) + flip * (-tanh(k * x0))
             flip = 0  ->  s == +1   (ridge consistent across both basins)
             flip = 1  ->  a tanh-softened sign reversal across x0 = 0
  w      unit ridge direction, default e_1 — *orthogonal* to the basin
         separation axis (x0), so w . x = x1.
  g      ridge saturation. The ridge is *bounded* (tanh) rather than linear so
         it perturbs each basin instead of dominating it — a linear rho*(w.x)
         is unbounded and, at any rho strong enough to make foreign edges
         robustly wrong, shoves the per-basin optimum onto the domain boundary.
         With the bounded ridge the optima stay interior, near the basin
         centres, tilted to opposite sides of the ridge axis by the sign flip.

At flip = 1 the ridge tilts *up* toward +w inside basin A but *down* toward +w
inside basin B: the preference "more w is better", correct in A, is exactly
wrong in B. The two basin centres stay at equal height, so no chain baseline
can win merely by walking to a taller global optimum.

Why the ridge is orthogonal to the basin axis
----------------------------------------------
The natural first guess — ridge along e_0, the same axis that separates the
basins — is self-defeating. ``foreign_edge_accuracy`` trains on basin A and
predicts basin B, which are mirror images across x0 = 0, so it rewards the
ridge's *even* (mirror-symmetric) component and punishes its *odd* one. On e_0,
"foreign edges actively wrong" (sub-0.5 accuracy) needs an odd ridge, but "equal
mode heights" needs an even one — the same antisymmetric component, so the two
requirements are mutually exclusive and the gate cannot pass. Placing the ridge
on e_1 makes ``w . x = x1 = 0`` at *both* centres, so the modes stay equal for
any flip/rho, decoupling mode-equality from foreign-edge-wrongness. rho is then
the free knob that drives flip=1 foreign accuracy below 0.5.

Domain & normalisation
----------------------
The declared physical domain is [LO, HI]^dim = [-2, 2]^dim. The public callable
takes inputs in the normalised loop space [0, 1]^dim (matching Forrester and
mirrored-Forrester) and maps them to physical coordinates against these
*declared* endpoints only — never a data-driven min/max (project spec).
"""

from __future__ import annotations

import torch
from torch import Tensor

# Declared physical domain endpoints. Normalisation uses ONLY these.
LO: float = -2.0
HI: float = 2.0

# Default latent parameters.
DIM: int = 2
SEP: float = 1.1
BASIN_W: float = 0.42
RHO: float = 0.8
K: float = 3.0
G: float = 3.0          # ridge saturation (tanh); keeps the per-basin optima interior
FLIP: float = 1.0
AMPLITUDE: float = 1.0

# Ridge axis: index of the coordinate the ridge runs along. Must differ from the
# basin-separation axis (0) — see the module docstring on why it is orthogonal.
RIDGE_AXIS: int = 1


def _to_physical(X: Tensor) -> Tensor:
    """Map normalised [0, 1]^dim to declared physical [LO, HI]^dim."""
    return LO + (HI - LO) * torch.as_tensor(X, dtype=torch.float64)


def _ridge_direction(dim: int, w) -> Tensor:
    """Unit ridge direction; default e_1 — orthogonal to the basin axis (x0)."""
    if w is None:
        if dim <= RIDGE_AXIS:
            raise ValueError(
                f"dim={dim} has no ridge axis {RIDGE_AXIS} orthogonal to the "
                "basin-separation axis; SignFlippedRidge needs dim >= 2"
            )
        e = torch.zeros(dim, dtype=torch.float64)
        e[RIDGE_AXIS] = 1.0
        return e
    w = torch.as_tensor(w, dtype=torch.float64).reshape(-1)
    if w.shape[0] != dim:
        raise ValueError(f"ridge direction w has dim {w.shape[0]}, expected {dim}")
    norm = torch.linalg.vector_norm(w)
    if float(norm) == 0.0:
        raise ValueError("ridge direction w must be non-zero")
    return w / norm


def ridge_sign(X: Tensor, *, flip: float = FLIP, k: float = K) -> Tensor:
    """s(x) = (1 - flip) + flip * (-tanh(k * x0)), x0 in physical coords.

    Accepts (..., dim) in normalised [0, 1]; always returns (...).
    """
    x0 = _to_physical(X)[..., 0]
    return (1.0 - flip) + flip * (-torch.tanh(k * x0))


def sign_flipped_ridge(
    X: Tensor,
    *,
    flip: float = FLIP,
    rho: float = RHO,
    sep: float = SEP,
    basin_w: float = BASIN_W,
    k: float = K,
    g: float = G,
    w=None,
) -> Tensor:
    """SignFlippedRidge utility to *maximise*.

    Accepts shape (..., dim) in normalised [0, 1]; always returns (...).
    Compatible with make_probit_oracle / run_simulation in baseline.py.
    """
    Xp = _to_physical(X)
    dim = Xp.shape[-1]
    wdir = _ridge_direction(dim, w)

    cA = torch.zeros(dim, dtype=torch.float64)
    cA[0] = -sep
    cB = torch.zeros(dim, dtype=torch.float64)
    cB[0] = sep
    r2A = ((Xp - cA) ** 2).sum(dim=-1)
    r2B = ((Xp - cB) ** 2).sum(dim=-1)
    M = AMPLITUDE * (
        torch.exp(-r2A / (2.0 * basin_w ** 2))
        + torch.exp(-r2B / (2.0 * basin_w ** 2))
    )

    x0 = Xp[..., 0]
    s = (1.0 - flip) + flip * (-torch.tanh(k * x0))
    ridge = rho * s * torch.tanh(g * (Xp @ wdir))
    return M + ridge


def region(X: Tensor) -> Tensor:
    """Basin membership: 0 if x0 < 0 (basin A), 1 if x0 > 0 (basin B).

    Accepts (..., dim) in normalised [0, 1]; returns an integer tensor (...).
    """
    return (_to_physical(X)[..., 0] > 0).long()


def _center01(sign: float, *, dim: int = DIM, sep: float = SEP) -> Tensor:
    """Basin centre in normalised [0, 1]^dim (off-ridge coords sit at 0.5)."""
    c = torch.full((dim,), 0.5, dtype=torch.float64)
    c[0] = (sign * sep - LO) / (HI - LO)
    return c


# Basin centres (normalised) and their ground-truth heights — computed, never
# hardcoded — at the default parameters.
CENTER_A: Tensor = _center01(-1.0)
CENTER_B: Tensor = _center01(1.0)
F_CENTER_A: float = float(sign_flipped_ridge(CENTER_A.unsqueeze(0)))
F_CENTER_B: float = float(sign_flipped_ridge(CENTER_B.unsqueeze(0)))
