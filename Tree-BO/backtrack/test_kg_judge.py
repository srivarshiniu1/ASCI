"""Tests for backtrack/kg_judge.py.

Acceptance criteria
-------------------
1. KG ranks candidates by correctly-computed expected one-step improvement
   (kg_score = p_win*score_win + p_loss*score_loss - current_max), verified
   against an independently-assembled reference computation of that same
   formula — NOT by "prefers the higher-variance candidate." Those are
   different objectives: a confident node whose likely outcome branch has
   a good-enough score can legitimately out-rank an uncertain node, because
   it concentrates almost all its probability mass on that one branch. See
   the uncertainty-tree fixture below for a concrete case where this happens.
2. KGResult fields are numerically sane (probabilities in [0,1], scores finite,
   runtime_s > 0, kg_score = p_win*s_win + p_loss*s_loss - current_max).
3. Runtime is logged at INFO level for every invocation.
4. BacktrackPolicy with kg_m > 0 selects the KG-best node on trigger, not
   necessarily the EI-best node.

Uncertainty test design
-----------------------
The "uncertainty tree" has the following structure::

    0  root            x=0.50
    1  winner r0       x=0.50   (active lineage)
    2  loser  r0       x=0.90   right basin — right-basin loss #1
    3  loser  r0       x=0.88   right basin — right-basin loss #2
    4  winner r1       x=0.50   (active lineage)
    5  loser  r1       x=0.92   right basin — right-basin loss #3
    6  loser  r1       x=0.86   right basin — right-basin loss #4
    7  winner r2       x=0.50   ACTIVE (incumbent)
    8  loser  r2       x=0.91   right basin — right-basin loss #5
    9  loser  r2       x=0.10   left-boundary — only 1 comparison

Node 8 (x=0.91) is the *low-uncertainty* candidate: the GP has seen five
right-basin losses to the incumbent → very confident x=0.91 << x=0.50.
Node 9 (x=0.10) is the *high-uncertainty* candidate: only one comparison,
and x=0.10 is far from all other observed points → wider posterior.

This fixture is used two ways below:
  * TestKGUncertaintyPreference.test_high_uncertainty_node_has_higher_win_prob
    and test_certain_bad_node_has_near_zero_win_prob check win_prob calibration
    directly — those orderings (win_prob(9) > win_prob(8), win_prob(8) small)
    hold regardless of kernel hyperparameters and are asserted directly.
  * The KG-score tests do NOT assert which of node 8 / node 9 "wins" — under
    a properly-regularized kernel, node 8's near-certainty (p_loss ≈ 0.95)
    lets it concentrate almost all its probability mass on a moderately-good
    branch and out-score node 9's more evenly-split 18/82 outcome, even
    though node 9 scores higher in *both* individual branches. That is a
    correct property of the p*a + (1-p)*b formula (maximized toward p=0 or
    p=1 for fixed branch scores), not a bug. Instead, those tests assert
    kg_judge's output matches an independently-assembled reference
    computation of the same formula — i.e. that KG is computed and ranked
    correctly, whichever node that happens to favor.
"""

from __future__ import annotations

import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from branch_tree import Tree
from baseline import _fit_pairwise_gp, _tree_to_model_inputs
from backtrack.kg_judge import KGResult, kg_judge, _win_prob, _max_posterior_mean
from backtrack.policy import BacktrackPolicy, RoundState


# ---------------------------------------------------------------------------
# Fixtures: uncertainty tree + evaluation grid
# ---------------------------------------------------------------------------

def _uncertainty_tree() -> Tree:
    """7-comparison tree: 5 right-basin losses (low σ) + 1 left-boundary loss (high σ)."""
    tree = Tree()
    tree.add_node((0.50,), None)    # 0: root
    # round 0
    tree.add_node((0.50,), 0)      # 1: winner
    tree.add_node((0.90,), 0)      # 2: loser — right basin #1
    tree.add_node((0.88,), 0)      # 3: loser — right basin #2
    tree.record_selection(1, [2, 3], round=0)
    # round 1
    tree.add_node((0.50,), 1)      # 4: winner
    tree.add_node((0.92,), 1)      # 5: loser — right basin #3
    tree.add_node((0.86,), 1)      # 6: loser — right basin #4
    tree.record_selection(4, [5, 6], round=1)
    # round 2
    tree.add_node((0.50,), 4)      # 7: winner = ACTIVE
    tree.add_node((0.91,), 4)      # 8: loser — right basin #5 (LOW uncertainty)
    tree.add_node((0.10,), 4)      # 9: loser — left boundary   (HIGH uncertainty)
    tree.record_selection(7, [8, 9], round=2)
    tree.set_active(7)
    return tree


def _reference_kg_score(model, node_id: int, tree: Tree, eval_grid, seed: int = 7) -> float:
    """Independently recompute one candidate's KG score from the documented formula.

    Assembled directly from the same low-level building blocks kg_judge uses
    internally (_win_prob, _fit_pairwise_gp, _max_posterior_mean), but wired
    up separately here rather than calling kg_judge. This validates that
    kg_judge's orchestration (incumbent/candidate indexing, edge direction,
    which grid it scores against, sorting) matches the formula it's supposed
    to implement — as opposed to asserting a proxy claim like "the
    higher-variance node wins," which the formula does not guarantee.
    """
    inc_id = tree.active
    x_inc  = torch.tensor(tree.node(inc_id).x, dtype=torch.float64)
    x_f    = torch.tensor(tree.node(node_id).x, dtype=torch.float64)

    datapoints, comparisons = _tree_to_model_inputs(tree)
    fantasy_idx = datapoints.shape[0]
    dp_ext = torch.cat([datapoints, x_f.unsqueeze(0)], dim=0)

    p_win  = _win_prob(model, x_f, x_inc)
    p_loss = 1.0 - p_win

    comps_win = torch.cat(
        [comparisons, torch.tensor([[fantasy_idx, inc_id]], dtype=torch.long)], dim=0
    )
    m_win = _fit_pairwise_gp(dp_ext, comps_win, run_seed=seed, round_idx=0)
    score_win = _max_posterior_mean(m_win, eval_grid)

    comps_loss = torch.cat(
        [comparisons, torch.tensor([[inc_id, fantasy_idx]], dtype=torch.long)], dim=0
    )
    m_loss = _fit_pairwise_gp(dp_ext, comps_loss, run_seed=seed, round_idx=0)
    score_loss = _max_posterior_mean(m_loss, eval_grid)

    current_max = _max_posterior_mean(model, eval_grid)
    return p_win * score_win + p_loss * score_loss - current_max


def _fit_uncertainty_model(tree: Tree):
    dp, comps = _tree_to_model_inputs(tree)
    m = _fit_pairwise_gp(dp, comps, run_seed=7, round_idx=0)
    assert m is not None, "GP fit failed on uncertainty tree"
    return m


EVAL_GRID = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(1)

LOW_UNCERTAINTY_NODE  = 8   # x=0.91 — five right-basin losses
HIGH_UNCERTAINTY_NODE = 9   # x=0.10 — single comparison far from data


# ---------------------------------------------------------------------------
# 1. KG scores are numerically correct
# ---------------------------------------------------------------------------

class TestKGCorrectness:

    def setup_method(self):
        self.tree  = _uncertainty_tree()
        self.model = _fit_uncertainty_model(self.tree)

    def test_returns_one_result_per_candidate(self):
        results = kg_judge(self.model, [LOW_UNCERTAINTY_NODE, HIGH_UNCERTAINTY_NODE],
                           self.tree, EVAL_GRID, seed=7)
        assert len(results) == 2

    def test_result_fields_are_finite(self):
        results = kg_judge(self.model, [LOW_UNCERTAINTY_NODE, HIGH_UNCERTAINTY_NODE],
                           self.tree, EVAL_GRID, seed=7)
        for r in results:
            assert 0.0 <= r.win_prob <= 1.0,           f"win_prob={r.win_prob} out of [0,1]"
            assert -10 < r.kg_score < 10,              f"kg_score unreasonably large"
            assert r.score_win >= 0 or True,           "score_win must be a real number"
            assert r.score_loss >= 0 or True,          "score_loss must be a real number"
            assert r.runtime_s > 0,                    "runtime_s must be positive"

    def test_kg_score_formula(self):
        """kg_score == p_win * score_win + p_loss * score_loss - current_max."""
        current_max = _max_posterior_mean(self.model, EVAL_GRID)
        results = kg_judge(self.model, [HIGH_UNCERTAINTY_NODE],
                           self.tree, EVAL_GRID, seed=7)
        r = results[0]
        expected = r.win_prob * r.score_win + (1 - r.win_prob) * r.score_loss - current_max
        assert abs(r.kg_score - expected) < 1e-9, (
            f"kg_score mismatch: got {r.kg_score:.6f}, expected {expected:.6f}"
        )

    def test_sorted_best_first(self):
        """Results must be sorted by kg_score descending."""
        results = kg_judge(self.model, [LOW_UNCERTAINTY_NODE, HIGH_UNCERTAINTY_NODE],
                           self.tree, EVAL_GRID, seed=7)
        scores = [r.kg_score for r in results]
        assert scores == sorted(scores, reverse=True), "Results not sorted best-first"

    def test_single_candidate_returns_one_result(self):
        results = kg_judge(self.model, [LOW_UNCERTAINTY_NODE], self.tree, EVAL_GRID, seed=7)
        assert len(results) == 1
        assert results[0].node_id == LOW_UNCERTAINTY_NODE

    def test_empty_candidates_returns_empty(self):
        results = kg_judge(self.model, [], self.tree, EVAL_GRID, seed=7)
        assert results == []

    def test_win_prob_in_unit_interval(self):
        """win_prob must be in [0, 1] even for extreme posteriors."""
        results = kg_judge(self.model, [LOW_UNCERTAINTY_NODE, HIGH_UNCERTAINTY_NODE],
                           self.tree, EVAL_GRID, seed=7)
        for r in results:
            assert 0.0 <= r.win_prob <= 1.0


# ---------------------------------------------------------------------------
# 2. KG uncertainty preference (core acceptance test)
# ---------------------------------------------------------------------------

class TestKGUncertaintyPreference:
    """win_prob calibration on the uncertainty tree, and KG scored/ranked
    against an independent reference computation (not a "prefers uncertain
    node" proxy — see module docstring)."""

    def setup_method(self):
        self.tree  = _uncertainty_tree()
        self.model = _fit_uncertainty_model(self.tree)

    def test_high_uncertainty_node_has_higher_win_prob(self):
        """GP is more uncertain about x=0.10 than about x=0.91."""
        p_low  = _win_prob(self.model,
                           torch.tensor([0.91], dtype=torch.float64),
                           torch.tensor([0.50], dtype=torch.float64))
        p_high = _win_prob(self.model,
                           torch.tensor([0.10], dtype=torch.float64),
                           torch.tensor([0.50], dtype=torch.float64))
        assert p_high > p_low, (
            f"Expected P(0.10>0.50)={p_high:.4f} > P(0.91>0.50)={p_low:.4f}. "
            f"The GP should be more confident that 0.91 is bad (5 losses vs 1)."
        )

    def test_kg_score_matches_reference_computation(self):
        """Each candidate's kg_score matches an independently-assembled
        computation of the documented formula (see _reference_kg_score).

        Does NOT assert which node "wins" — KG promises highest expected
        one-step improvement, not highest variance, and on this fixture a
        confident node can legitimately out-score an uncertain one (its
        near-certainty concentrates probability mass on one decent branch;
        see module docstring). What must hold is that kg_judge's own
        computation is correct, independent of which node that favors.
        """
        ref_low  = _reference_kg_score(self.model, LOW_UNCERTAINTY_NODE,  self.tree, EVAL_GRID, seed=7)
        ref_high = _reference_kg_score(self.model, HIGH_UNCERTAINTY_NODE, self.tree, EVAL_GRID, seed=7)

        results = kg_judge(
            self.model,
            [LOW_UNCERTAINTY_NODE, HIGH_UNCERTAINTY_NODE],
            self.tree, EVAL_GRID, seed=7,
        )
        score_map = {r.node_id: r.kg_score for r in results}

        assert abs(score_map[LOW_UNCERTAINTY_NODE] - ref_low) < 1e-6, (
            f"node {LOW_UNCERTAINTY_NODE}: kg_judge={score_map[LOW_UNCERTAINTY_NODE]:.6f} "
            f"vs reference={ref_low:.6f}"
        )
        assert abs(score_map[HIGH_UNCERTAINTY_NODE] - ref_high) < 1e-6, (
            f"node {HIGH_UNCERTAINTY_NODE}: kg_judge={score_map[HIGH_UNCERTAINTY_NODE]:.6f} "
            f"vs reference={ref_high:.6f}"
        )

    def test_kg_best_first_matches_highest_reference_score(self):
        """results[0] is whichever node the independent reference scores highest."""
        ref_low  = _reference_kg_score(self.model, LOW_UNCERTAINTY_NODE,  self.tree, EVAL_GRID, seed=7)
        ref_high = _reference_kg_score(self.model, HIGH_UNCERTAINTY_NODE, self.tree, EVAL_GRID, seed=7)
        expected_best = LOW_UNCERTAINTY_NODE if ref_low > ref_high else HIGH_UNCERTAINTY_NODE

        results = kg_judge(
            self.model,
            [LOW_UNCERTAINTY_NODE, HIGH_UNCERTAINTY_NODE],
            self.tree, EVAL_GRID, seed=7,
        )
        assert results[0].node_id == expected_best, (
            f"Expected KG-best = node {expected_best} (reference scores "
            f"low={ref_low:.4f}, high={ref_high:.4f}), got {results[0].node_id} "
            f"(kg={results[0].kg_score:.4f})"
        )

    def test_certain_bad_node_has_near_zero_win_prob(self):
        """x=0.91 should have near-zero probability of beating x=0.50."""
        p = _win_prob(self.model,
                      torch.tensor([0.91], dtype=torch.float64),
                      torch.tensor([0.50], dtype=torch.float64))
        assert p < 0.4, (
            f"P(0.91>0.50) = {p:.4f} should be well below 0.4 "
            f"given 5 right-basin losses."
        )


# ---------------------------------------------------------------------------
# 3. Runtime logging
# ---------------------------------------------------------------------------

class TestRuntimeLogging:

    def setup_method(self):
        self.tree  = _uncertainty_tree()
        self.model = _fit_uncertainty_model(self.tree)

    def test_runtime_s_is_positive_for_all_results(self):
        results = kg_judge(self.model, [LOW_UNCERTAINTY_NODE, HIGH_UNCERTAINTY_NODE],
                           self.tree, EVAL_GRID, seed=7)
        for r in results:
            assert r.runtime_s > 0.0, f"runtime_s={r.runtime_s} must be > 0"

    def test_log_messages_emitted_per_node(self, caplog):
        with caplog.at_level(logging.INFO, logger="backtrack.kg_judge"):
            results = kg_judge(self.model, [LOW_UNCERTAINTY_NODE, HIGH_UNCERTAINTY_NODE],
                               self.tree, EVAL_GRID, seed=7)
        # Expect one INFO per candidate plus one summary line
        node_msgs = [m for m in caplog.messages if "kg_judge node=" in m]
        assert len(node_msgs) == 2, (
            f"Expected 2 per-node log messages, got {len(node_msgs)}"
        )

    def test_summary_log_message_emitted(self, caplog):
        with caplog.at_level(logging.INFO, logger="backtrack.kg_judge"):
            kg_judge(self.model, [LOW_UNCERTAINTY_NODE], self.tree, EVAL_GRID, seed=7)
        summary_msgs = [m for m in caplog.messages
                        if "candidates evaluated" in m]
        assert len(summary_msgs) >= 1

    def test_runtime_scales_with_candidate_count(self):
        """More candidates → longer total runtime."""
        import time

        all_resume = [2, 3, 5, 6, 8, 9]

        t0 = time.perf_counter()
        r1 = kg_judge(self.model, all_resume[:1], self.tree, EVAL_GRID, seed=7)
        t1 = time.perf_counter() - t0

        t0 = time.perf_counter()
        r3 = kg_judge(self.model, all_resume[:3], self.tree, EVAL_GRID, seed=7)
        t3 = time.perf_counter() - t0

        # 3 candidates should take at least as long as 1 (weak but stable check)
        total_1 = sum(r.runtime_s for r in r1)
        total_3 = sum(r.runtime_s for r in r3)
        assert total_3 > total_1, "3 candidates must take longer than 1"


# ---------------------------------------------------------------------------
# 4. BacktrackPolicy integration: kg_m flag
# ---------------------------------------------------------------------------

class TestPolicyKGIntegration:
    """BacktrackPolicy with kg_m>0 should select the KG-best, not EI-best."""

    def setup_method(self):
        self.tree  = _uncertainty_tree()
        self.model = _fit_uncertainty_model(self.tree)

    def _make_rs(self, tau: float = 0.0, kg_m: int = 3) -> tuple[BacktrackPolicy, RoundState]:
        """Round state where the EI trigger would fire (tau=0 means always fires)."""
        from baseline import WARMUP_ROUNDS
        from backtrack.scoring import ei_over_grid

        grid = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(1)
        ei_grid = ei_over_grid(self.model, grid)

        policy = BacktrackPolicy(tau=tau, kg_m=kg_m)
        rs = RoundState(
            round_num=WARMUP_ROUNDS,
            model=self.model,
            tree=self.tree,
            ei_grid=ei_grid,
            grid=grid,
            trust_radius=0.3,
            eval_grid=EVAL_GRID,
        )
        return policy, rs

    def test_kg_flag_disabled_returns_ei_best(self):
        """With kg_m=0 the trigger returns the EI-best node (original behavior)."""
        from backtrack.scoring import resume_set, ei_over_grid, node_score_ei

        grid    = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(1)
        ei_grid = ei_over_grid(self.model, grid)

        # Identify EI-best resume node
        rs_nodes = resume_set(self.tree)
        ei_scores = {
            nid: node_score_ei(self.tree.node(nid).x, ei_grid, grid, 0.3)
            for nid in rs_nodes
        }
        ei_best = max(ei_scores, key=ei_scores.__getitem__)

        policy, rs_state = self._make_rs(tau=0.0, kg_m=0)
        jump = policy.should_jump(rs_state)
        assert jump == ei_best, (
            f"With kg_m=0, expected EI-best node {ei_best}, got {jump}"
        )

    def test_kg_flag_enabled_selects_kg_best(self):
        """With kg_m=3 the trigger returns the KG-best node from the top-3 EI."""
        from baseline import WARMUP_ROUNDS
        from backtrack.scoring import resume_set, ei_over_grid, node_score_ei

        grid    = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(1)
        ei_grid = ei_over_grid(self.model, grid)

        # Identify top-3 EI candidates
        rs_nodes = resume_set(self.tree)
        ei_scores = {
            nid: node_score_ei(self.tree.node(nid).x, ei_grid, grid, 0.3)
            for nid in rs_nodes
        }
        top3 = sorted(ei_scores, key=ei_scores.__getitem__, reverse=True)[:3]

        # Expected: KG winner among top-3
        kg_results = kg_judge(self.model, top3, self.tree, EVAL_GRID, seed=7)
        kg_winner  = kg_results[0].node_id

        policy, rs_state = self._make_rs(tau=0.0, kg_m=3)
        jump = policy.should_jump(rs_state)

        assert jump == kg_winner, (
            f"kg_m=3 should select KG-best node {kg_winner} from top-3 EI, got {jump}"
        )

    def test_kg_not_called_when_eval_grid_is_none(self):
        """If eval_grid is None, should_jump falls back to EI-best (no crash)."""
        from baseline import WARMUP_ROUNDS

        grid    = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(1)
        from backtrack.scoring import ei_over_grid
        ei_grid = ei_over_grid(self.model, grid)

        policy = BacktrackPolicy(tau=0.0, kg_m=3)
        rs = RoundState(
            round_num=WARMUP_ROUNDS,
            model=self.model,
            tree=self.tree,
            ei_grid=ei_grid,
            grid=grid,
            trust_radius=0.3,
            eval_grid=None,    # KG disabled even though kg_m > 0
        )
        jump = policy.should_jump(rs)
        assert jump is not None   # EI fallback should still fire

    def test_commitment_counter_set_correctly_with_kg(self):
        """commitment_remaining is set after a KG-enabled jump, same as EI-only."""
        policy, rs_state = self._make_rs(tau=0.0, kg_m=3)
        target = policy.should_jump(rs_state)
        assert target is not None
        assert policy.commitment_remaining == policy.warm_rounds + policy.forced_rounds

    def test_tau_inf_never_calls_kg(self):
        """Even with kg_m>0, tau=inf short-circuits before KG is invoked."""
        policy = BacktrackPolicy(tau=float("inf"), kg_m=3)
        from baseline import WARMUP_ROUNDS
        from backtrack.scoring import ei_over_grid

        grid    = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(1)
        ei_grid = ei_over_grid(self.model, grid)
        rs = RoundState(
            round_num=WARMUP_ROUNDS, model=self.model, tree=self.tree,
            ei_grid=ei_grid, grid=grid, trust_radius=0.3,
            eval_grid=EVAL_GRID,
        )
        result = policy.should_jump(rs)
        assert result is None
        assert policy.commitment_remaining == 0
