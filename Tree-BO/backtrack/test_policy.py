"""Tests for backtrack/policy.py.

Acceptance criteria
-------------------
1. Trigger fires exactly when ratio crosses τ (tested at τ-ε, τ, τ+ε).
2. Trigger provably cannot fire during all 6 commitment rounds.
3. τ=∞ reproduces the chain designer bit-for-bit (regression anchor).

Synthetic EI grid layout (reused across ratio tests)
------------------------------------------------------
grid  = linspace(0, 1, 101)
spike_A at index 10 (x = 0.10): falls in the active node's TR
spike_B at index 65 (x = 0.65): falls in right-basin nodes' TRs

Hand-built tree (same layout as test_scoring.py):
  0  root      x=0.50
  1  winner r0 x=0.08  ← on lineage
  2  loser  r0 x=0.12  ← resume; window [0, 0.42]  → captures spike_A
  3  loser  r0 x=0.80  ← resume; window [0.50, 1.0] → captures spike_B
  4  winner r1 x=0.06  ← ACTIVE; window [0, 0.36]   → captures spike_A
  5  loser  r1 x=0.85  ← resume; window [0.55, 1.0] → captures spike_B
  6  loser  r1 x=0.90  ← resume; window [0.60, 1.0] → captures spike_B

With spike_A = 1.0:
  active_score   = 1.0   (max in [0, 0.36]  includes index 10)
  node 2 score   = 1.0   (max in [0, 0.42]  includes index 10)
  nodes 3, 5, 6  = spike_B

best_foreign = max(1.0, spike_B, spike_B, spike_B) = spike_B  (when spike_B > 1.0)
ratio = spike_B / 1.0 = spike_B
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from branch_tree import Tree
from baseline import _fit_pairwise_gp, _tree_to_model_inputs, run_simulation, WARMUP_ROUNDS
from backtrack.policy import BacktrackPolicy, RoundState, run_simulation_with_backtrack
from bench.mirrored_forrester import mirrored_forrester

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _hand_built_tree() -> Tree:
    tree = Tree()
    tree.add_node((0.50,), None)   # 0: root
    tree.add_node((0.08,), 0)      # 1: winner r0
    tree.add_node((0.12,), 0)      # 2: loser r0
    tree.add_node((0.80,), 0)      # 3: loser r0
    tree.add_node((0.06,), 1)      # 4: winner r1, ACTIVE
    tree.add_node((0.85,), 1)      # 5: loser r1
    tree.add_node((0.90,), 1)      # 6: loser r1
    tree.record_selection(1, [2, 3], round=0)
    tree.record_selection(4, [5, 6], round=1)
    tree.set_active(4)
    return tree


def _fit_model(tree: Tree):
    dp, comps = _tree_to_model_inputs(tree)
    m = _fit_pairwise_gp(dp, comps, run_seed=42, round_idx=0)
    assert m is not None
    return m


def _synthetic_grid(spike_b: float, spike_a: float = 1.0):
    """101-point grid with spike_A at x=0.10 and spike_B at x=0.65."""
    grid    = torch.linspace(0.0, 1.0, 101, dtype=torch.float64).unsqueeze(1)
    ei_grid = torch.zeros(101, dtype=torch.float64)
    ei_grid[10] = spike_a   # x=0.10  active TR [0, 0.36] ✓
    ei_grid[65] = spike_b   # x=0.65  right-basin TRs [0.5+, 1.0] ✓
    return grid, ei_grid


def _make_rs(tree, model, spike_b: float, spike_a: float = 1.0,
             round_num: int = WARMUP_ROUNDS) -> RoundState:
    grid, ei_grid = _synthetic_grid(spike_b, spike_a)
    return RoundState(
        round_num=round_num,
        model=model,
        tree=tree,
        ei_grid=ei_grid,
        grid=grid,
        trust_radius=0.3,
    )


# ---------------------------------------------------------------------------
# 1. Ratio crossing — trigger fires exactly when ratio > τ
# ---------------------------------------------------------------------------

class TestRatioCrossing:
    """Systematic sweep: τ=2.0, active_score=1.0, foreign_score=spike_B."""

    def setup_method(self):
        self.tree  = _hand_built_tree()
        self.model = _fit_model(self.tree)

    def test_fires_strictly_above_threshold(self):
        """spike_B = τ + ε → fires."""
        policy = BacktrackPolicy(tau=2.0)
        rs = _make_rs(self.tree, self.model, spike_b=2.1)
        target = policy.should_jump(rs)
        assert target is not None, "Expected trigger to fire at ratio 2.1 > τ=2.0"
        assert target in {3, 5, 6}   # high-scoring right-basin nodes

    def test_does_not_fire_strictly_below_threshold(self):
        """spike_B = τ - ε → does not fire."""
        policy = BacktrackPolicy(tau=2.0)
        rs = _make_rs(self.tree, self.model, spike_b=1.9)
        target = policy.should_jump(rs)
        assert target is None, "Trigger must not fire at ratio 1.9 < τ=2.0"

    def test_does_not_fire_at_exact_threshold(self):
        """spike_B = τ exactly → strict inequality; does not fire."""
        policy = BacktrackPolicy(tau=2.0)
        rs = _make_rs(self.tree, self.model, spike_b=2.0)
        target = policy.should_jump(rs)
        assert target is None, "Trigger must not fire at ratio 2.0 == τ=2.0 (strict >)"

    def test_fires_at_high_ratio(self):
        """spike_B ≫ τ → always fires."""
        policy = BacktrackPolicy(tau=2.0)
        rs = _make_rs(self.tree, self.model, spike_b=100.0)
        target = policy.should_jump(rs)
        assert target is not None

    def test_does_not_fire_when_foreign_is_zero(self):
        """All EI is zero outside the active TR: no foreign improvement."""
        policy = BacktrackPolicy(tau=2.0)
        grid    = torch.linspace(0.0, 1.0, 101, dtype=torch.float64).unsqueeze(1)
        ei_grid = torch.zeros(101, dtype=torch.float64)
        ei_grid[10] = 1.0   # only in active TR, not in any foreign window
        # Wait — index 10 (x=0.10) is also in node 2's window [0, 0.42].
        # Node 2 score = 1.0 == active_score → ratio = 1 ≤ τ=2. No fire.
        rs = RoundState(WARMUP_ROUNDS, self.model, self.tree, ei_grid, grid, 0.3)
        target = policy.should_jump(rs)
        assert target is None

    def test_fires_returns_valid_resume_node(self):
        """Returned node must be in the resume set."""
        from backtrack.scoring import resume_set
        policy = BacktrackPolicy(tau=2.0)
        rs = _make_rs(self.tree, self.model, spike_b=5.0)
        target = policy.should_jump(rs)
        assert target in resume_set(self.tree)

    def test_commitment_counter_set_on_fire(self):
        """On fire: commitment_remaining = warm_rounds + forced_rounds."""
        policy = BacktrackPolicy(tau=2.0, warm_rounds=3, forced_rounds=3)
        rs = _make_rs(self.tree, self.model, spike_b=2.1)
        policy.should_jump(rs)
        assert policy.commitment_remaining == 6

    def test_commitment_counter_unchanged_on_no_fire(self):
        policy = BacktrackPolicy(tau=2.0, warm_rounds=3, forced_rounds=3)
        rs = _make_rs(self.tree, self.model, spike_b=1.9)
        policy.should_jump(rs)
        assert policy.commitment_remaining == 0


# ---------------------------------------------------------------------------
# 2. Commitment blocks exactly 6 rounds
# ---------------------------------------------------------------------------

class TestCommitmentPeriod:
    """Trigger provably cannot fire during warm_rounds + forced_rounds rounds."""

    def setup_method(self):
        self.tree  = _hand_built_tree()
        self.model = _fit_model(self.tree)

    def _high_ratio_rs(self):
        """Round state where the trigger WOULD fire if not suppressed."""
        return _make_rs(self.tree, self.model, spike_b=99.0)

    def test_6_commitment_rounds_after_fire(self):
        """After a fire, next 6 calls all return None despite high ratio."""
        policy = BacktrackPolicy(tau=2.0, warm_rounds=3, forced_rounds=3)

        # Initial fire
        target = policy.should_jump(self._high_ratio_rs())
        assert target is not None, "Setup: initial fire must succeed"
        assert policy.commitment_remaining == 6

        # 6 suppressed rounds
        for i in range(6):
            result = policy.should_jump(self._high_ratio_rs())
            assert result is None, (
                f"Trigger must not fire during commitment round {i + 1}/6"
            )

        assert policy.commitment_remaining == 0, "Counter must reach 0 after 6 rounds"

    def test_trigger_re_enables_after_commitment(self):
        """Round 7 after a fire can trigger again."""
        policy = BacktrackPolicy(tau=2.0, warm_rounds=3, forced_rounds=3)
        policy.should_jump(self._high_ratio_rs())  # fire
        for _ in range(6):
            policy.should_jump(self._high_ratio_rs())  # commitment
        # 7th call — commitment over
        result = policy.should_jump(self._high_ratio_rs())
        assert result is not None, "Trigger must re-enable after commitment ends"

    def test_phase_queries_during_commitment(self):
        """in_warm_phase and in_forced_phase reflect the counter correctly."""
        policy = BacktrackPolicy(tau=2.0, warm_rounds=3, forced_rounds=3)
        policy.should_jump(self._high_ratio_rs())   # fire → commitment_remaining = 6

        # commitment_remaining 6,5,4 → warm phase
        for _ in range(3):
            assert policy.in_warm_phase
            assert not policy.in_forced_phase
            policy.should_jump(self._high_ratio_rs())   # decrement

        # commitment_remaining 3,2,1 → forced phase
        for _ in range(3):
            assert not policy.in_warm_phase
            assert policy.in_forced_phase
            policy.should_jump(self._high_ratio_rs())   # decrement

        # commitment_remaining 0 → free
        assert not policy.is_committed

    def test_commitment_suppresses_even_at_ratio_1000(self):
        """No ratio is large enough to break commitment suppression."""
        policy = BacktrackPolicy(tau=2.0, warm_rounds=3, forced_rounds=3)
        policy.should_jump(self._high_ratio_rs())   # fire
        extreme_rs = _make_rs(self.tree, self.model, spike_b=1_000_000.0)
        for i in range(6):
            result = policy.should_jump(extreme_rs)
            assert result is None, f"Commitment failed on round {i+1} even at ratio 1e6"

    def test_custom_commitment_length(self):
        """warm=2, forced=2 → 4 suppressed rounds after fire."""
        policy = BacktrackPolicy(tau=2.0, warm_rounds=2, forced_rounds=2)
        policy.should_jump(self._high_ratio_rs())   # fire → commitment = 4
        for i in range(4):
            result = policy.should_jump(self._high_ratio_rs())
            assert result is None, f"Round {i+1}/4 must be suppressed"
        result = policy.should_jump(self._high_ratio_rs())
        assert result is not None, "Round 5 must be free"


# ---------------------------------------------------------------------------
# 3. Warm-up / guard checks
# ---------------------------------------------------------------------------

class TestGuards:

    def setup_method(self):
        self.tree  = _hand_built_tree()
        self.model = _fit_model(self.tree)

    def test_suppressed_during_global_warmup(self):
        """round_num < WARMUP_ROUNDS → always None even with high ratio."""
        policy = BacktrackPolicy(tau=0.0)   # fires at any positive ratio
        for r in range(WARMUP_ROUNDS):
            rs = _make_rs(self.tree, self.model, spike_b=99.0, round_num=r)
            assert policy.should_jump(rs) is None, f"Fired during warm-up round {r}"

    def test_suppressed_when_model_is_none(self):
        policy = BacktrackPolicy(tau=0.0)
        grid, ei_grid = _synthetic_grid(spike_b=99.0)
        rs = RoundState(WARMUP_ROUNDS, model=None, tree=self.tree,
                        ei_grid=ei_grid, grid=grid, trust_radius=0.3)
        assert policy.should_jump(rs) is None

    def test_suppressed_when_ei_grid_is_none(self):
        policy = BacktrackPolicy(tau=0.0)
        rs = RoundState(WARMUP_ROUNDS, self.model, self.tree,
                        ei_grid=None, grid=None, trust_radius=0.3)
        assert policy.should_jump(rs) is None

    def test_tau_inf_never_fires(self):
        """τ=∞ is the regression anchor: trigger permanently disabled."""
        policy = BacktrackPolicy(tau=float("inf"))
        rs = _make_rs(self.tree, self.model, spike_b=1e12)
        for _ in range(20):
            assert policy.should_jump(rs) is None
        assert policy.commitment_remaining == 0

    def test_suppressed_when_resume_set_empty(self):
        """No foreign nodes → cannot fire."""
        # Build a tree where every node is on the active lineage
        single = Tree()
        single.add_node((0.5,), None)  # root only — resume set is empty
        policy = BacktrackPolicy(tau=0.0)
        grid, ei_grid = _synthetic_grid(spike_b=99.0)
        rs = RoundState(WARMUP_ROUNDS, self.model, single,
                        ei_grid=ei_grid, grid=grid, trust_radius=0.3)
        assert policy.should_jump(rs) is None


# ---------------------------------------------------------------------------
# 4. τ=∞ regression anchor — bit-for-bit match with run_simulation
# ---------------------------------------------------------------------------

BOUNDS = torch.stack([torch.zeros(1), torch.ones(1)]).to(torch.float64)
_REGRESSION_SEEDS = [3, 20, 37]


@pytest.mark.parametrize("seed", _REGRESSION_SEEDS)
def test_tau_inf_matches_run_simulation(seed: int):
    """run_simulation_with_backtrack(tau=∞) must reproduce run_simulation
    exactly: same incumbent_x at every round, for all tested seeds."""
    n_rounds = 12

    tree_chain, log_chain = run_simulation(
        n_rounds, BOUNDS, mirrored_forrester,
        noise_scale=0.1, seed=seed,
    )

    policy = BacktrackPolicy(tau=float("inf"))
    tree_bt, log_bt = run_simulation_with_backtrack(
        n_rounds, BOUNDS, mirrored_forrester,
        noise_scale=0.1, seed=seed, policy=policy,
    )

    chain_xs = [rec.incumbent_x for rec in log_chain]
    bt_xs    = [rec.incumbent_x for rec in log_bt]

    assert chain_xs == bt_xs, (
        f"Trajectory mismatch at seed={seed}\n"
        f"  chain (last 3): {chain_xs[-3:]}\n"
        f"  bt    (last 3): {bt_xs[-3:]}"
    )


@pytest.mark.parametrize("seed", _REGRESSION_SEEDS)
def test_tau_inf_final_incumbent_matches(seed: int):
    """Final active node location must also match (not just the round log)."""
    n_rounds = 12

    tree_chain, _ = run_simulation(
        n_rounds, BOUNDS, mirrored_forrester,
        noise_scale=0.1, seed=seed,
    )

    policy = BacktrackPolicy(tau=float("inf"))
    tree_bt, _ = run_simulation_with_backtrack(
        n_rounds, BOUNDS, mirrored_forrester,
        noise_scale=0.1, seed=seed, policy=policy,
    )

    chain_x = tree_chain.node(tree_chain.active).x
    bt_x    = tree_bt.node(tree_bt.active).x
    assert chain_x == bt_x, (
        f"Final active mismatch seed={seed}: chain={chain_x}  bt={bt_x}"
    )


def test_tau_inf_with_no_policy_also_matches():
    """policy=None must also be bit-for-bit identical (extra null-safety check)."""
    n_rounds, seed = 12, 3

    _, log_chain = run_simulation(
        n_rounds, BOUNDS, mirrored_forrester,
        noise_scale=0.1, seed=seed,
    )

    _, log_none = run_simulation_with_backtrack(
        n_rounds, BOUNDS, mirrored_forrester,
        noise_scale=0.1, seed=seed, policy=None,
    )

    assert [r.incumbent_x for r in log_chain] == [r.incumbent_x for r in log_none]
