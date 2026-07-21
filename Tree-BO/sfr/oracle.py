

from __future__ import annotations

import functools
from typing import Callable

import torch
from torch import Tensor

from bench.sign_flipped_ridge import DIM, FLIP, region, sign_flipped_ridge

# The loop's working domain: normalised [0, 1]^dim (lower row, upper row).
BOUNDS: Tensor = torch.stack(
    [torch.zeros(DIM, dtype=torch.float64), torch.ones(DIM, dtype=torch.float64)]
)


def utility(flip: float = FLIP) -> Callable[[Tensor], Tensor]:

    return functools.partial(sign_flipped_ridge, flip=flip)


def basin_optima(flip: float = FLIP, per_axis: int = 401) -> dict[int, tuple[Tensor, float]]:

    if DIM != 2:
        raise NotImplementedError("basin_optima is written for the default dim=2")
    xs = torch.linspace(0.0, 1.0, per_axis, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (P, 2)
    u = sign_flipped_ridge(grid, flip=flip)
    reg = region(grid)

    out: dict[int, tuple[Tensor, float]] = {}
    for b in (0, 1):
        mask = reg == b
        u_b = u[mask]
        pts_b = grid[mask]
        idx = int(u_b.argmax())
        out[b] = (pts_b[idx], float(u_b[idx]))
    return out


def f_star_global(flip: float = FLIP, per_axis: int = 401) -> float:
    """Global optimum value = max over both basins (used for overall regret)."""
    opt = basin_optima(flip, per_axis)
    return max(opt[0][1], opt[1][1])
