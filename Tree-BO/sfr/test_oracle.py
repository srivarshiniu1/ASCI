"""Tests for the SFR loop adapter (sfr/oracle.py).

These guard the adapter contract the staged loop and the regret analysis rely
on: a correct loop-facing utility, a normalised [0, 1] domain, and per-basin
optima that are interior, in the right basin, and equal-height at flip=1.
"""

from __future__ import annotations

import torch

from bench.sign_flipped_ridge import DIM, region, sign_flipped_ridge
from sfr.oracle import BOUNDS, basin_optima, f_star_global, utility


def test_bounds_are_unit_cube():
    assert BOUNDS.shape == (2, DIM)
    assert torch.all(BOUNDS[0] == 0.0) and torch.all(BOUNDS[1] == 1.0)


def test_utility_matches_latent_with_flip():
    fn = utility(flip=1.0)
    X = torch.rand(9, DIM, dtype=torch.float64)
    assert torch.allclose(fn(X), sign_flipped_ridge(X, flip=1.0))
    assert fn(X).shape == (9,)


def test_utility_flip_is_baked_in():
    X = torch.rand(9, DIM, dtype=torch.float64)
    # flip actually changes the utility, so the two partials must differ.
    assert not torch.allclose(utility(flip=0.0)(X), utility(flip=1.0)(X))


def test_basin_optima_equal_height_at_flip1():
    opt = basin_optima(flip=1.0)
    assert abs(opt[0][1] - opt[1][1]) < 0.05


def test_basin_optima_interior_and_correct_basin():
    opt = basin_optima(flip=1.0)
    for b in (0, 1):
        x_star, _ = opt[b]
        assert torch.all(x_star > 0.0) and torch.all(x_star < 1.0), (
            f"basin {b} optimum {x_star.tolist()} not interior to [0,1]^2"
        )
        assert int(region(x_star.unsqueeze(0))) == b


def test_f_star_global_is_basin_max():
    opt = basin_optima(flip=1.0)
    assert f_star_global(flip=1.0) == max(opt[0][1], opt[1][1])
