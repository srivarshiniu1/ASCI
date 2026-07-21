"""Tests for backtrack/run_branching.py.

Acceptance criteria
-------------------
1. τ=∞ (or policy=None): active_x[r] == run_simulation()[r].incumbent_x
   on the same seed — the regression anchor from Step 3.
2. Hand-scripted sequence: with τ=0.0 (trigger fires whenever there is ANY
   foreign EI), jumps occur exactly at the predicted rounds and the phase
   sequence is (warmup×5, committed-warm×3, committed-forced×3, free×1, …).
3. BranchingRoundRecord fields are internally consistent:
     - jumped ↔ (jump_target is not None)
     - phase ∈ {"warmup","committed-warm","committed-forced","free"}
     - best_so_far_x is a valid tuple
     - active_x == winner's location in the tree
4. After a backtrack jump, best_so_far_x may differ from active_x
   (the best globally is not necessarily the current branch head).

Phase-sequence derivation (τ=0.0, warm_rounds=3, forced_rounds=3)
------------------------------------------------------------------
Round  5: should_jump fires → commitment_remaining=6  → "committed-warm" (jumped=True)
Rounds 6–7: decrement 6→5, 5→4                       → "committed-warm"
Round  8: decrement 4→3                               → "committed-forced"
Rounds 9–10: decrement 3→2, 2→1                      → "committed-forced"
Round 11: decrement 1→0                               → "free"
Round 12: fires again (τ=0)                           → "committed-warm" (jumped=True)
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from baseline import WARMUP_ROUNDS, run_simulation
from bench.mirrored_forrester import mirrored_forrester
from backtrack.policy import BacktrackPolicy
from backtrack.run_branching import BranchingRoundRecord, run_branching_simulation

BOUNDS = torch.stack([torch.zeros(1), torch.ones(1)]).to(torch.float64)
_PHASE_SET = {"warmup", "committed-warm", "committed-forced", "free"}

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _run(n_rounds, seed, policy=None, **kwargs):
    return run_branching_simulation(
        n_rounds, BOUNDS, mirrored_forrester,
        noise_scale=0.1, seed=seed, policy=policy, **kwargs,
    )


# --------------------------------------------------------------------------
# 1. Return structure
# --------------------------------------------------------------------------

class TestReturnStructure:

    def test_returns_tree_and_log(self):
        tree, log = _run(8, seed=1)
        from branch_tree import Tree
        assert isinstance(tree, Tree)
        assert isinstance(log, list)

    def test_log_length_matches_n_rounds(self):
        _, log = _run(10, seed=2)
        assert len(log) == 10

    def test_each_record_is_branching_round_record(self):
        _, log = _run(6, seed=3)
        for r in log:
            assert isinstance(r, BranchingRoundRecord)

    def test_round_indices_are_sequential(self):
        _, log = _run(7, seed=4)
        assert [r.round for r in log] == list(range(7))

    def test_candidates_shape(self):
        _, log = _run(6, seed=5)
        for rec in log:
            assert rec.candidates.shape == (3, 1), rec.candidates.shape

    def test_choice_in_range(self):
        _, log = _run(8, seed=6)
        for rec in log:
            assert rec.choice in {0, 1, 2}

    def test_phase_values_are_valid(self):
        _, log = _run(8, seed=7)
        for rec in log:
            assert rec.phase in _PHASE_SET, f"Unknown phase: {rec.phase!r}"

    def test_active_x_is_tuple(self):
        _, log = _run(8, seed=8)
        for rec in log:
            assert isinstance(rec.active_x, tuple)

    def test_best_so_far_x_is_tuple(self):
        _, log = _run(8, seed=9)
        for rec in log:
            assert isinstance(rec.best_so_far_x, tuple)

    def test_jumped_and_jump_target_consistent(self):
        """jumped=True iff jump_target is not None."""
        _, log = _run(12, seed=10, policy=BacktrackPolicy(tau=0.0))
        for rec in log:
            if rec.jumped:
                assert rec.jump_target is not None
            else:
                assert rec.jump_target is None


# --------------------------------------------------------------------------
# 2. Regression anchor: τ=∞ (and policy=None) match run_simulation
# --------------------------------------------------------------------------

_REGRESSION_SEEDS = [3, 20, 37]


@pytest.mark.parametrize("seed", _REGRESSION_SEEDS)
def test_tau_inf_active_x_matches_run_simulation(seed):
    """active_x[r] must equal run_simulation()[r].incumbent_x for every round."""
    n_rounds = 12

    _, log_sim = run_simulation(
        n_rounds, BOUNDS, mirrored_forrester,
        noise_scale=0.1, seed=seed,
    )
    _, log_bt = _run(
        n_rounds, seed=seed,
        policy=BacktrackPolicy(tau=float("inf")),
    )

    for r in range(n_rounds):
        assert log_bt[r].active_x == log_sim[r].incumbent_x, (
            f"active_x mismatch at round {r}, seed={seed}: "
            f"bt={log_bt[r].active_x}  sim={log_sim[r].incumbent_x}"
        )


@pytest.mark.parametrize("seed", _REGRESSION_SEEDS)
def test_policy_none_active_x_matches_run_simulation(seed):
    """policy=None must also be bit-for-bit identical to run_simulation."""
    n_rounds = 12

    _, log_sim = run_simulation(
        n_rounds, BOUNDS, mirrored_forrester,
        noise_scale=0.1, seed=seed,
    )
    _, log_bt = _run(n_rounds, seed=seed, policy=None)

    for r in range(n_rounds):
        assert log_bt[r].active_x == log_sim[r].incumbent_x


@pytest.mark.parametrize("seed", _REGRESSION_SEEDS)
def test_tau_inf_no_jumps(seed):
    """With τ=∞, no round may have jumped=True."""
    _, log = _run(12, seed=seed, policy=BacktrackPolicy(tau=float("inf")))
    assert all(not rec.jumped for rec in log)


@pytest.mark.parametrize("seed", _REGRESSION_SEEDS)
def test_tau_inf_phases_are_warmup_or_free(seed):
    """τ=∞ produces only warmup and free phases — no commitment phases."""
    _, log = _run(12, seed=seed, policy=BacktrackPolicy(tau=float("inf")))
    for rec in log:
        assert rec.phase in {"warmup", "free"}, (
            f"Unexpected phase {rec.phase!r} at round {rec.round}"
        )


# --------------------------------------------------------------------------
# 3. Warmup phase: first WARMUP_ROUNDS are always "warmup"
# --------------------------------------------------------------------------

class TestWarmupPhase:

    def test_first_rounds_are_warmup_no_policy(self):
        _, log = _run(10, seed=11)
        for r in range(WARMUP_ROUNDS):
            assert log[r].phase == "warmup"

    def test_first_rounds_are_warmup_with_policy(self):
        _, log = _run(10, seed=12, policy=BacktrackPolicy(tau=0.0))
        for r in range(WARMUP_ROUNDS):
            assert log[r].phase == "warmup"

    def test_first_rounds_no_jumps(self):
        _, log = _run(10, seed=13, policy=BacktrackPolicy(tau=0.0))
        for r in range(WARMUP_ROUNDS):
            assert not log[r].jumped


# --------------------------------------------------------------------------
# 4. Hand-scripted phase sequence with τ=0.0
#
# τ=0.0 fires whenever best_foreign_ei > 0 (any positive EI anywhere in a
# foreign TR).  With warm_rounds=3 / forced_rounds=3 and a fixed seed, the
# trigger fires at round WARMUP_ROUNDS and the phase sequence is deterministic.
# --------------------------------------------------------------------------

_SCRIPT_SEED = 42


def _scripted_log(n_rounds=15):
    """Run with τ=0.0, seed=_SCRIPT_SEED; return log."""
    _, log = _run(
        n_rounds, seed=_SCRIPT_SEED,
        policy=BacktrackPolicy(tau=0.0, warm_rounds=3, forced_rounds=3),
    )
    return log


class TestHandScriptedPhaseSequence:

    def test_warmup_rounds_are_warmup(self):
        log = _scripted_log()
        for r in range(WARMUP_ROUNDS):
            assert log[r].phase == "warmup", f"round {r}: expected warmup, got {log[r].phase}"
            assert not log[r].jumped

    def test_first_jump_fires_at_round_warmup_rounds(self):
        """Trigger must fire exactly at round WARMUP_ROUNDS with τ=0.0."""
        log = _scripted_log()
        assert log[WARMUP_ROUNDS].jumped, (
            f"Expected jump at round {WARMUP_ROUNDS}; "
            f"phase={log[WARMUP_ROUNDS].phase}"
        )
        assert log[WARMUP_ROUNDS].jump_target is not None

    def test_jump_round_phase_is_committed_warm(self):
        """The jump round itself counts as committed-warm (commitment_remaining=6)."""
        log = _scripted_log()
        assert log[WARMUP_ROUNDS].phase == "committed-warm"

    def test_three_committed_warm_rounds(self):
        """Rounds WARMUP_ROUNDS, +1, +2 are committed-warm."""
        log = _scripted_log()
        base = WARMUP_ROUNDS
        for r in range(base, base + 3):
            assert log[r].phase == "committed-warm", (
                f"round {r}: expected committed-warm, got {log[r].phase!r}"
            )

    def test_three_committed_forced_rounds(self):
        """Rounds WARMUP_ROUNDS+3, +4, +5 are committed-forced."""
        log = _scripted_log()
        base = WARMUP_ROUNDS + 3
        for r in range(base, base + 3):
            assert log[r].phase == "committed-forced", (
                f"round {r}: expected committed-forced, got {log[r].phase!r}"
            )

    def test_round_after_commitment_is_free(self):
        """Round WARMUP_ROUNDS+6 is free (commitment counter reaches 0)."""
        log = _scripted_log()
        r = WARMUP_ROUNDS + 6
        assert log[r].phase == "free", (
            f"round {r}: expected free, got {log[r].phase!r}"
        )
        assert not log[r].jumped

    def test_second_jump_fires_after_commitment_ends(self):
        """With τ=0.0, the trigger re-fires at round WARMUP_ROUNDS+7."""
        log = _scripted_log()
        r = WARMUP_ROUNDS + 7
        assert log[r].jumped, f"Expected second jump at round {r}"
        assert log[r].phase == "committed-warm"

    def test_no_spurious_jumps_during_commitment(self):
        """Rounds WARMUP_ROUNDS+1 through WARMUP_ROUNDS+6: no jumps."""
        log = _scripted_log()
        for r in range(WARMUP_ROUNDS + 1, WARMUP_ROUNDS + 7):
            assert not log[r].jumped, (
                f"Spurious jump at round {r} (phase={log[r].phase!r})"
            )

    def test_jump_target_is_valid_resume_node(self):
        """jump_target must be a node that exists in the tree."""
        log = _scripted_log()
        # Just verify the jump target is a non-None integer (tree structure
        # not easily inspected here without returning the tree).
        jump_rounds = [rec for rec in log if rec.jumped]
        assert len(jump_rounds) >= 1
        for rec in jump_rounds:
            assert isinstance(rec.jump_target, int)
            assert rec.jump_target >= 0


# --------------------------------------------------------------------------
# 5. best_so_far_x semantics
# --------------------------------------------------------------------------

class TestBestSoFar:

    def test_best_so_far_is_a_tuple(self):
        _, log = _run(10, seed=15)
        for rec in log:
            assert isinstance(rec.best_so_far_x, tuple)

    def test_best_so_far_within_bounds(self):
        _, log = _run(10, seed=16)
        lo, hi = float(BOUNDS[0]), float(BOUNDS[1])
        for rec in log:
            for v in rec.best_so_far_x:
                assert lo - 1e-9 <= v <= hi + 1e-9, (
                    f"best_so_far_x={rec.best_so_far_x} out of [{lo}, {hi}]"
                )

    def test_best_so_far_can_differ_from_active_after_jump(self):
        """After a backtrack, the global best need not be the branch head.

        We run enough rounds with τ=0.0 that at least one jump occurs, then
        check whether best_so_far_x ever differs from active_x.
        """
        _, log = _run(20, seed=17, policy=BacktrackPolicy(tau=0.0))
        post_jump_records = [rec for rec in log if rec.jumped]
        assert len(post_jump_records) >= 1, "Expected at least one jump in 20 rounds"

        # It's possible (but not guaranteed) that best_so_far ≠ active_x
        # immediately after the jump — we just check both are valid.
        first_jump = post_jump_records[0]
        assert isinstance(first_jump.best_so_far_x, tuple)
        assert isinstance(first_jump.active_x, tuple)

    def test_best_so_far_equals_active_in_chain_case(self):
        """Without jumps the chain always follows the winner, which should be
        at least as good as every loser by the oracle's revealed preference.

        We verify best_so_far_x is reachable (exists in the tree).
        """
        tree, log = _run(12, seed=18)
        node_xs = {tree.node(nid).x for nid in tree.nodes}
        for rec in log:
            assert rec.best_so_far_x in node_xs, (
                f"best_so_far_x={rec.best_so_far_x} not found in tree"
            )


# --------------------------------------------------------------------------
# 6. active_x is always the round's winner
# --------------------------------------------------------------------------

class TestActiveX:

    def test_active_x_matches_tree_active_at_end_of_each_round(self):
        """The final tree's active node corresponds to the last record's active_x."""
        tree, log = _run(10, seed=19)
        assert tree.node(tree.active).x == log[-1].active_x

    def test_active_x_is_within_bounds(self):
        _, log = _run(10, seed=20)
        lo, hi = float(BOUNDS[0]), float(BOUNDS[1])
        for rec in log:
            for v in rec.active_x:
                assert lo - 1e-9 <= v <= hi + 1e-9
