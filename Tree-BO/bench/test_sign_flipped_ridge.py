"""Validity tests for the SignFlippedRidge benchmark.

These test the BENCHMARK, not the method: they must pass before any arm runs.
Each guards a way the latent could silently become inert — a benchmark that
answers nothing about whether the weighting layer helps.
"""

from __future__ import annotations

import torch

from bench.sign_flipped_ridge import (
    CENTER_A,
    CENTER_B,
    DIM,
    RIDGE_AXIS,
    region,
    ridge_sign,
    sign_flipped_ridge,
)


def _slope_along_w(center: torch.Tensor, flip: float, h: float = 1e-3) -> float:
    """Central finite-difference slope of u* along the ridge axis (e_1)."""
    e = torch.zeros(DIM, dtype=torch.float64)
    e[RIDGE_AXIS] = 1.0
    plus = sign_flipped_ridge((center + h * e).unsqueeze(0), flip=flip)
    minus = sign_flipped_ridge((center - h * e).unsqueeze(0), flip=flip)
    return float((plus - minus) / (2.0 * h))


def test_flip1_slopes_have_opposite_sign():
    # The defining property: at flip=1 a preference learned in A is wrong in B.
    sA = _slope_along_w(CENTER_A, flip=1.0)
    sB = _slope_along_w(CENTER_B, flip=1.0)
    assert sA * sB < 0.0, (
        f"ridge slopes agree at flip=1 (sA={sA:.4f}, sB={sB:.4f}) -> "
        "benchmark is inert; foreign edges would not be actively wrong"
    )


def test_flip0_slopes_have_same_sign():
    # Control: with no flip the ridge is consistent across both basins.
    sA = _slope_along_w(CENTER_A, flip=0.0)
    sB = _slope_along_w(CENTER_B, flip=0.0)
    assert sA * sB > 0.0, f"slopes should agree at flip=0 (sA={sA:.4f}, sB={sB:.4f})"


def test_flip1_modes_near_equal():
    # Unequal heights would let a chain baseline win by walking to the taller
    # optimum, which makes the benchmark answer nothing about the mechanism.
    uA = float(sign_flipped_ridge(CENTER_A.unsqueeze(0), flip=1.0))
    uB = float(sign_flipped_ridge(CENTER_B.unsqueeze(0), flip=1.0))
    assert abs(uA - uB) < 0.05, f"basin heights differ by {abs(uA - uB):.4f} at flip=1"


def test_flip1_sign_field_saturated_at_centers():
    # The tanh transition (width ~1/k) must sit inside the inter-basin gap, so
    # arms compete on the flip and not on a non-stationarity artifact bleeding
    # into a basin.
    sA = float(ridge_sign(CENTER_A.unsqueeze(0), flip=1.0))
    sB = float(ridge_sign(CENTER_B.unsqueeze(0), flip=1.0))
    assert abs(sA) > 0.9 and abs(sB) > 0.9, f"|s| not saturated: sA={sA:.3f}, sB={sB:.3f}"


def test_basin_maxima_interior():
    # Each basin's GLOBAL optimum (over the whole basin half-domain, not a local
    # window) must sit strictly inside [0, 1]^dim. This is what the bounded tanh
    # ridge buys: a linear ridge at rho=0.8 would push these onto the corners.
    assert DIM == 2, "interior-maxima test is written for the default dim=2"
    n = 251
    xs = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    u = sign_flipped_ridge(grid, flip=1.0)
    reg = region(grid)
    for b in (0, 1):
        mask = reg == b
        best = grid[mask][int(u[mask].argmax())]
        assert torch.all(best > 0.0) and torch.all(best < 1.0), (
            f"basin {b} global maximum at {best.tolist()} is not interior to [0,1]^2"
        )


def test_region_labels():
    assert int(region(CENTER_A.unsqueeze(0))) == 0
    assert int(region(CENTER_B.unsqueeze(0))) == 1


def test_shape_contract():
    X = torch.rand(7, DIM, dtype=torch.float64)
    assert sign_flipped_ridge(X).shape == (7,)
    assert ridge_sign(X).shape == (7,)
    assert region(X).shape == (7,)
