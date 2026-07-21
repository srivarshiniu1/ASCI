"""Regression tests for the scripted A->B designer.

These lock the orchestration invariants the experiment relies on: the chain arm
never leaves basin A, a forked arm ends up in basin B, and — the mechanism —
the fork makes the basin-A edges *foreign* (d_topo >= 1) once the active node is
in basin B, so the weighting has something to downweight. Marked slow because
each round runs a real GP fit.
"""

from __future__ import annotations

import pytest
import torch

from bench.sign_flipped_ridge import CENTER_A, CENTER_B, region
from sfr.oracle import BOUNDS, utility
from sfr.scripted_loop import run_scripted_sfr
from weights import ExpProductWeight

pytestmark = pytest.mark.slow

_N = 8
_FORK = 4
_WARMUP = 2
_TR = 0.25


def _run(**cfg):
    return run_scripted_sfr(
        _N, BOUNDS, utility(1.0), CENTER_A, CENTER_B,
        warmup_rounds=_WARMUP, trust_radius=_TR, seed=3, **cfg,
    )


def test_chain_never_leaves_basin_a():
    _, log = _run(fork_round=None)
    assert all(rec.active_basin == 0 for rec in log)


def test_fork_moves_active_to_basin_b():
    _, log = _run(fork_round=_FORK)
    assert sum(rec.forked for rec in log) == 1
    assert all(rec.active_basin == 0 for rec in log[:_FORK])
    assert log[-1].active_basin == 1


def test_fork_makes_basin_a_edges_foreign():
    # With the active node in basin B, at least one basin-A edge must cross a
    # genuine fork (d_topo >= 1); basin-B edges stay on the active lineage (0).
    tree, _ = _run(fork_round=_FORK, weight_fn=ExpProductWeight(beta=1.0, ell_trust=0.25))
    a_dtopo, b_dtopo = [], []
    for e in tree.edges:
        wx = torch.tensor(tree.node(e.winner).x, dtype=torch.float64)
        (a_dtopo if int(region(wx.unsqueeze(0))) == 0 else b_dtopo).append(tree.d_topo(e))
    assert a_dtopo and max(a_dtopo) >= 1, "basin-A edges never became foreign after the fork"
    assert b_dtopo and max(b_dtopo) == 0, "basin-B (active-lineage) edges should have d_topo 0"
