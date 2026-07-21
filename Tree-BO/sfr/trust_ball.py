"""L2-ball trust region for the SFR loop — sampled/optimised without clipping.

The shared loop uses an L-inf *box* trust region: ``clamp(active_x ± r, 0, 1)``.
A box reaches ``sqrt(d)*r`` along its diagonals, so a monotone ridge (SFR at
flip=1) drags both the random draws and the qNEI optimiser straight into a box
corner — the ridge-corner attractor behind the SFR regret plateau. Clipping the
overshoot back onto the boundary faces only concentrates mass there further.

This module replaces that with an isotropic **ball** of radius ``r`` centred at
the active node, intersected with the feasible box (``[0,1]^d`` already narrowed
to the active basin by the caller). Both consumers respect the ball:

  random path   ``ball_candidates`` — rejection sampling. Points are drawn
                uniformly in the ball∩box by proposing in the tight bounding box
                and rejecting anything outside the ball. No projection, so the
                density stays uniform on the feasible intersection.
  qNEI path     ``propose_candidates_ball`` — ``optimize_acqf`` with the ball as
                an intra-point nonlinear constraint (``r^2 - ||x-c||^2 >= 0``)
                and rejection-sampled feasible initial conditions.

Everything is SFR-local by design: the shared ``baseline`` box helpers are left
untouched (per project guidance, d-general variants live beside the experiment
that needs them, not in the shared loop).
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from botorch.exceptions.errors import CandidateGenerationError
from botorch.optim import optimize_acqf_discrete

from baseline import MIN_CANDIDATE_SEP, qLogNoisyExpectedImprovement, optimize_acqf


_MAX_REJECT_BATCHES = 2000

_FALLBACK_POOL = 1024


def _feasible_bbox(active_x: Tensor, radius: float, bounds: Tensor) -> tuple[Tensor, Tensor]:
    """Tight bounding box of ball(active_x, radius) ∩ ``bounds`` (the box)."""
    lo = torch.maximum(active_x - radius, bounds[0])
    hi = torch.minimum(active_x + radius, bounds[1])
    return lo, hi


def _sample_in_ball(
    active_x: Tensor,
    radius: float,
    bounds: Tensor,
    n: int,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """``n`` points drawn uniformly from ball(active_x, radius) ∩ ``bounds``.


    """
    d = active_x.shape[0]
    lo, hi = _feasible_bbox(active_x, radius, bounds)
    span = hi - lo
    r2 = radius * radius
    kept: list[Tensor] = []
    total = 0
    for _ in range(_MAX_REJECT_BATCHES):

        m = max(4 * (n - total), 8)
        u = torch.rand(m, d, dtype=active_x.dtype, generator=generator)
        pts = lo + span * u
        good = pts[((pts - active_x) ** 2).sum(dim=-1) <= r2]
        if good.shape[0]:
            kept.append(good)
            total += good.shape[0]
        if total >= n:
            return torch.cat(kept)[:n]

    pad = active_x.expand(n - total, d)
    return torch.cat(kept + [pad])[:n] if kept else pad.clone()


def ball_candidates(
    active_x: Tensor,
    radius: float,
    bounds: Tensor,
    n: int = 3,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """``n`` uniform random candidates in the ball∩box (drop-in for warm-up)."""
    return _sample_in_ball(active_x, radius, bounds, n, generator)



_CONSTRAINT_SLACK = 1e-3


def _ball_constraint(center: Tensor, radius: float):
    """Intra-point constraint ``r^2 - ||x - center||^2 + slack >= 0``."""
    c = center.detach().clone()
    r2 = radius * radius

    def constraint(x: Tensor) -> Tensor:  # x: (d,), returns scalar
        return r2 - ((x - c) ** 2).sum() + _CONSTRAINT_SLACK

    return constraint


def _pull_into_ball(candidates: Tensor, center: Tensor, radius: float) -> Tensor:
    """Radially clamp any candidate with ||x-c|| > r back onto the sphere.

    Moves the point along the segment toward ``center`` (which lies in the
    feasible box), so the result stays inside the convex box — this is *not* a
    projection onto a boundary face, only a correction of SLSQP's sub-1e-3
    overshoot on the trust boundary.
    """
    delta = candidates - center
    dist = delta.norm(dim=-1, keepdim=True)
    scale = torch.clamp(radius / dist.clamp_min(1e-12), max=1.0)
    return center + delta * scale


def _dedup_ball(
    candidates: Tensor,
    active_x: Tensor,
    radius: float,
    bounds: Tensor,
    min_sep: float = MIN_CANDIDATE_SEP,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Enforce min pairwise L-inf separation, replacing collisions by fresh ball
    draws (never by a clamped push — the replacement must also lie in the ball)."""
    kept = [candidates[0]]
    for c in candidates[1:]:
        if all((c - k).abs().max() > min_sep for k in kept):
            kept.append(c)
            continue
        repl = c
        for _ in range(50):
            cand = _sample_in_ball(active_x, radius, bounds, 1, generator)[0]
            if all((cand - k).abs().max() > min_sep for k in kept):
                repl = cand
                break
        kept.append(repl)
    return torch.stack(kept)


def propose_candidates_ball(
    model,
    bounds: Tensor,
    active_x: Tensor,
    radius: float,
    q: int = 3,
    num_restarts: int = 5,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """qNEI (q candidates) optimised inside the ball trust region.

    ``bounds`` is the feasible box ([0,1]^d narrowed to the active basin). The
    ball is imposed as an intra-point nonlinear constraint; feasible initial
    conditions are rejection-sampled from the ball so the constrained solver has
    a valid start (required by optimize_acqf when nonlinear constraints are set).
    """
    acqf = qLogNoisyExpectedImprovement(model, X_baseline=model.datapoints)
    ics = torch.stack([
        _sample_in_ball(active_x, radius, bounds, q, generator)
        for _ in range(num_restarts)
    ])  # (num_restarts, q, d)
    try:
        candidates, _ = optimize_acqf(
            acqf,
            bounds=bounds,
            q=q,
            num_restarts=num_restarts,
            nonlinear_inequality_constraints=[(_ball_constraint(active_x, radius), True)],
            batch_initial_conditions=ics,
        )
        candidates = _pull_into_ball(candidates.detach(), active_x, radius)
    except (CandidateGenerationError, RuntimeError):
        # SLSQP occasionally fails to converge; botorch then regenerates ICs
        # *ignoring* the nonlinear constraint and declares the batch infeasible.
        # Fall back to greedy qNEI over a rejection-sampled in-ball pool — no
        # SLSQP, every choice already inside the trust ball, still no clipping.
        candidates = _discrete_ball_qnei(acqf, active_x, radius, bounds, q, generator)
    return _dedup_ball(candidates, active_x, radius, bounds, generator=generator)


def _discrete_ball_qnei(acqf, active_x, radius, bounds, q, generator) -> Tensor:
    """Sequential-greedy qNEI over a rejection-sampled in-ball candidate pool."""
    choices = _sample_in_ball(active_x, radius, bounds, _FALLBACK_POOL, generator)
    candidates, _ = optimize_acqf_discrete(acqf, q=q, choices=choices, unique=True)
    return candidates.detach()
