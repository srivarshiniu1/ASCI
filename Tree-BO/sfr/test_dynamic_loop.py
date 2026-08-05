"""Regression tests for the dynamically-branching SFR designer.

These lock the invariants that replace the scripted fork's guarantees. The
scripted loop could promise "the active node is in basin B after round FORK";
a policy-driven loop cannot, so what is locked instead is the *mechanism*:
tau=inf never branches, a live trigger can branch, jumps are recorded with the
decision behind them, and proposals are unconfined — no trust region and no
basin clip, so x0 = 0.5 does not bound where a round may propose. Marked slow
because each round runs a real GP fit.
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


def _run(tau, *, kg_m=0, weight_fn=None, seed=_SEED, n_rounds=_N):
    policy = BacktrackPolicy(tau=tau, warm_rounds=2, forced_rounds=2, kg_m=kg_m)
    return run_dynamic_sfr(
        n_rounds, BOUNDS, utility(1.0), CENTER_A,
        policy=policy, weight_fn=weight_fn,
        warmup_rounds=WARMUP_ROUNDS, trust_radius=_TR,
        seed=seed,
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


def test_kg_never_runs_even_when_the_policy_is_configured_for_it():
    # Replaces test_kg_arm_reports_kg_criterion, which asserted the opposite.
    # Target selection is EI-only: the loop passes eval_grid=None, so the shared
    # policy cannot run its KG refinement no matter what kg_m the caller set.
    # Asserted with kg_m=3 precisely because that is the configuration that
    # *would* have produced KG decisions before — a run with kg_m=0 could not
    # tell "KG is disabled here" apart from "KG was not requested".
    _, log = _run(0.0, kg_m=3)
    jumps = [rec for rec in log if rec.jump_target is not None]
    assert jumps, "expected at least one jump at tau=0"
    assert all(rec.jump_criterion == "EI" for rec in jumps)
    assert all("target_kg" not in (rec.jump_scores or {}) for rec in jumps)


def test_proposals_are_not_confined_to_the_active_basin():
    # Replaces test_basin_changes_only_on_jump_rounds, which locked the opposite
    # invariant. Proposals are no longer clipped to the active node's basin, so
    # a round may put a candidate on either side of x0 = 0.5 regardless of where
    # the run currently stands — and the active basin may therefore change
    # without a jump. Asserted on the *candidates* (via the tree) rather than on
    # active_basin, because whether a cross-split candidate happens to win the
    # comparison is up to the oracle and would make this seed-fragile.
    tree, log = _run(float("inf"))   # trigger off: any crossing is proposal-only
    post_warmup = {
        nid for e in tree.edges if e.round >= WARMUP_ROUNDS
        for nid in (e.winner, e.loser)
    }
    sides = {tree.node(nid).x[0] > 0.5 for nid in post_warmup}
    assert len(sides) == 2, (
        "every post-warm-up candidate landed on one side of the split — "
        "proposals still look basin-confined")


def test_jump_makes_the_abandoned_basin_foreign():
    # The mechanism the weighting layer needs: once the trigger moves the active
    # node into the other basin, the edges left behind are foreign (d_topo >= 1).
    tree, log = _run(0.0, weight_fn=ExpProductWeight(beta=1.0, gamma=1.0))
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
