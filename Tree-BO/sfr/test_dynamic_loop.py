"""Regression tests for the dynamically-branching SFR designer.

These lock the invariants that replace the scripted fork's guarantees. The
scripted loop could promise "the active node is in basin B after round FORK";
a policy-driven loop cannot, so what is locked instead is the *mechanism*:
tau=inf never branches, a live trigger can branch, jumps are recorded with the
decision behind them, and the basin lock means only a jump moves the run across
x0 = 0.5. Marked slow because each round runs a real GP fit.
"""

from __future__ import annotations

import math

import pytest
import torch

from backtrack.policy import BacktrackPolicy
from baseline import WARMUP_ROUNDS
from bench.sign_flipped_ridge import CENTER_A, region
from sfr.dynamic_loop import build_bt_grid, run_dynamic_sfr
from sfr.oracle import BOUNDS, utility
from weights import ExpProductWeight

pytestmark = pytest.mark.slow

_N = 10
_TR = 0.25
_SEED = 3


def _run(tau, *, kg_m=0, weight_fn=None, seed=_SEED, n_rounds=_N, basin_lock=True):
    policy = BacktrackPolicy(tau=tau, warm_rounds=2, forced_rounds=2, kg_m=kg_m)
    return run_dynamic_sfr(
        n_rounds, BOUNDS, utility(1.0), CENTER_A,
        policy=policy, weight_fn=weight_fn,
        warmup_rounds=WARMUP_ROUNDS, trust_radius=_TR,
        seed=seed, basin_lock=basin_lock,
    )


def test_bt_grid_covers_domain():
    grid = build_bt_grid(BOUNDS, per_axis=8)
    assert grid.shape == (64, 2)
    assert torch.allclose(grid.min(0).values, BOUNDS[0])
    assert torch.allclose(grid.max(0).values, BOUNDS[1])


def test_tau_inf_never_branches():
    _, log = _run(float("inf"))
    assert all(rec.jump_target is None for rec in log)
    assert all(not rec.forked for rec in log)


def test_policy_none_never_branches():
    _, log = run_dynamic_sfr(
        _N, BOUNDS, utility(1.0), CENTER_A,
        policy=None, warmup_rounds=WARMUP_ROUNDS, trust_radius=_TR, seed=_SEED,
    )
    assert all(rec.jump_target is None for rec in log)


def test_trigger_never_fires_during_warmup():
    # tau=0 makes the ratio test pass on any positive foreign score, so this is
    # the strictest available check that the warm-up gate holds.
    _, log = _run(0.0)
    assert all(rec.jump_target is None for rec in log[:WARMUP_ROUNDS])
    assert any(rec.jump_target is not None for rec in log), "tau=0 should branch"


def test_jump_records_carry_the_decision():
    _, log = _run(0.0)
    jumps = [rec for rec in log if rec.jump_target is not None]
    assert jumps, "expected at least one jump at tau=0"
    for rec in jumps:
        assert rec.forked
        assert rec.jump_from is not None and rec.jump_from != rec.jump_target
        assert rec.jump_criterion == "EI"
        assert rec.jump_scores["target_ei"] >= rec.jump_scores["runner_up_ei"] or \
            rec.jump_scores["runner_up_ei"] is None


def test_kg_arm_reports_kg_criterion():
    _, log = _run(0.0, kg_m=3)
    jumps = [rec for rec in log if rec.jump_target is not None]
    assert jumps, "expected at least one jump at tau=0"
    # KG only overrides when kg_judge returns results; when it does, the record
    # must say so rather than silently keeping the EI label.
    assert all(rec.jump_criterion in ("EI", "KG") for rec in jumps)
    assert any(rec.jump_criterion == "KG" for rec in jumps)


def test_basin_changes_only_on_jump_rounds():
    # With the basin lock on, a branch cannot drift across x0 = 0.5: after the
    # global warm-up, the active basin may only change on a jump round.
    _, log = _run(0.0)
    for prev, rec in zip(log[WARMUP_ROUNDS - 1:], log[WARMUP_ROUNDS:]):
        if rec.active_basin != prev.active_basin:
            assert rec.jump_target is not None, (
                f"round {rec.round} changed basin without a jump")


def test_jump_makes_the_abandoned_basin_foreign():
    # The mechanism the weighting layer needs: once the trigger moves the active
    # node into the other basin, the edges left behind are foreign (d_topo >= 1).
    tree, log = _run(0.0, weight_fn=ExpProductWeight(beta=1.0, ell_trust=0.25))
    if not any(rec.active_basin == 1 for rec in log):
        pytest.skip("this seed never reached basin B")
    active_basin = int(region(
        torch.tensor(tree.node(tree.active).x, dtype=torch.float64).unsqueeze(0)))
    foreign = [
        tree.d_topo(e) for e in tree.edges
        if int(region(torch.tensor(tree.node(e.winner).x,
                                   dtype=torch.float64).unsqueeze(0))) != active_basin
    ]
    assert foreign and max(foreign) >= 1, "no edge became foreign after the jump"
