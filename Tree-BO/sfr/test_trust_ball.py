"""Invariants for the SFR L2-ball trust region (rejection-sampled, never clipped)."""

from __future__ import annotations

import warnings

import torch

warnings.filterwarnings("ignore")

from sfr.trust_ball import (
    _pull_into_ball,
    _sample_in_ball,
    ball_candidates,
    propose_candidates_ball,
)


def _bounds(lo, hi):
    return torch.tensor([lo, hi], dtype=torch.float64)


def test_samples_lie_in_ball_and_bounds():
    torch.manual_seed(0)
    active = torch.tensor([0.775, 0.05], dtype=torch.float64)   # near basin-B box corner
    r = 0.25
    bounds = _bounds([0.5, 0.0], [1.0, 1.0])
    pts = _sample_in_ball(active, r, bounds, 3000)
    assert (((pts - active) ** 2).sum(-1) <= r * r + 1e-9).all()
    assert (pts >= bounds[0] - 1e-9).all() and (pts <= bounds[1] + 1e-9).all()


def test_no_pileup_on_boundary_face():
    """Clipping would dump the below-floor half-disc onto x1=0; rejection must not."""
    torch.manual_seed(1)
    active = torch.tensor([0.775, 0.05], dtype=torch.float64)
    bounds = _bounds([0.5, 0.0], [1.0, 1.0])
    pts = _sample_in_ball(active, 0.25, bounds, 5000)
    frac_on_face = (pts[:, 1] < 1e-6).float().mean().item()
    assert frac_on_face == 0.0


def test_ball_candidates_shape():
    torch.manual_seed(2)
    active = torch.tensor([0.3, 0.5], dtype=torch.float64)
    cand = ball_candidates(active, 0.25, _bounds([0.0, 0.0], [0.5, 1.0]), n=3)
    assert cand.shape == (3, 2)
    assert (((cand - active) ** 2).sum(-1) <= 0.25 ** 2 + 1e-9).all()


def test_degenerate_sliver_returns_active():
    """Zero-radius ball collapses to the active point; must not hang or clip."""
    active = torch.tensor([0.4, 0.6], dtype=torch.float64)
    pts = _sample_in_ball(active, 0.0, _bounds([0.0, 0.0], [1.0, 1.0]), 3)
    assert pts.shape == (3, 2)
    assert torch.allclose(pts, active.expand(3, 2))


def test_pull_into_ball_corrects_overshoot_only():
    active = torch.tensor([0.5, 0.5], dtype=torch.float64)
    r = 0.2
    inside = torch.tensor([[0.55, 0.55]], dtype=torch.float64)      # within r
    outside = torch.tensor([[0.9, 0.5]], dtype=torch.float64)       # dist 0.4 > r
    assert torch.allclose(_pull_into_ball(inside, active, r), inside)
    pulled = _pull_into_ball(outside, active, r)
    assert abs(float((pulled - active).norm()) - r) < 1e-9


def test_propose_candidates_ball_respects_ball():
    """End-to-end: qNEI proposals (continuous or discrete fallback) stay in-ball."""
    from baseline import _tree_to_model_inputs
    from bench.sign_flipped_ridge import CENTER_A, CENTER_B
    from sfr.oracle import BOUNDS, utility
    from sfr.scripted_loop import run_scripted_sfr
    from weights import ExpProductWeight

    tree, log = run_scripted_sfr(
        6, BOUNDS, utility(1.0), CENTER_A, CENTER_B,
        fork_round=3, weight_fn=ExpProductWeight(beta=1.0, ell_trust=0.25),
        warmup_rounds=2, trust_radius=0.25, noise_scale=0.1, seed=3,
        capture_models=True,
    )
    model = log[-1].model
    active = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
    prop = torch.stack([BOUNDS[0].clone(), BOUNDS[1].clone()])
    prop[0, 0] = 0.5  # basin-B half
    cand = propose_candidates_ball(model, prop, active, 0.25)
    assert cand.shape[0] == 3
    assert (((cand - active) ** 2).sum(-1) <= 0.25 ** 2 + 1e-6).all()
    assert (cand[:, 0] >= 0.5 - 1e-9).all()   # stayed in basin B
