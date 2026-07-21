"""Tests for backtrack/scoring.py.

Hand-built tree
---------------
Structure (all nodes added in id order 0..6):

  0  root         x=0.50  (virtual, never compared)
  1  winner r0    x=0.08  ← left basin, strong winner
  2  loser  r0    x=0.12  ← near left basin (intended backtrack winner)
  3  loser  r0    x=0.80  ← right basin
  4  winner r1    x=0.06  ← ACTIVE (left basin)
  5  loser  r1    x=0.85  ← right basin
  6  loser  r1    x=0.90  ← right basin

Comparisons:  1 > 2,  1 > 3,  4 > 5,  4 > 6

Active lineage:  {0, 1, 4}
Resume set:      {2, 3, 5, 6}

GP signal: left basin (x≈0.06–0.08) clearly preferred over right basin.
Node 2 (x=0.12) has trust window [0, 0.42] covering the unexplored left
basin where EI is high.  Nodes 3/5/6 have windows ⊂ [0.5, 1.0] where the
GP has observed only losers — EI is much lower there.
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from branch_tree import Tree
from baseline import _fit_pairwise_gp, _tree_to_model_inputs
from backtrack.scoring import ei_over_grid, node_score_ei, resume_set


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _hand_built_tree() -> Tree:
    """See module docstring for the full tree layout."""
    tree = Tree()
    tree.add_node((0.50,), None)   # 0: virtual root
    tree.add_node((0.08,), 0)      # 1: winner round 0
    tree.add_node((0.12,), 0)      # 2: loser round 0  ← resume candidate (near left peak)
    tree.add_node((0.80,), 0)      # 3: loser round 0  ← right basin
    tree.add_node((0.06,), 1)      # 4: winner round 1, ACTIVE
    tree.add_node((0.85,), 1)      # 5: loser round 1  ← right basin
    tree.add_node((0.90,), 1)      # 6: loser round 1  ← right basin

    tree.record_selection(1, [2, 3], round=0)   # 1 > 2, 1 > 3
    tree.record_selection(4, [5, 6], round=1)   # 4 > 5, 4 > 6
    tree.set_active(4)
    return tree


def _fit_model(tree: Tree):
    datapoints, comparisons = _tree_to_model_inputs(tree)
    model = _fit_pairwise_gp(datapoints, comparisons, run_seed=42, round_idx=0)
    assert model is not None, "GP fit failed on hand-built tree"
    return model


# ---------------------------------------------------------------------------
# resume_set
# ---------------------------------------------------------------------------

def test_resume_set_exact():
    """Resume set is exactly the nodes off the active lineage."""
    tree = _hand_built_tree()
    assert resume_set(tree) == {2, 3, 5, 6}


def test_resume_set_excludes_root():
    """Virtual root is never a backtrack target."""
    tree = _hand_built_tree()
    assert 0 not in resume_set(tree)


def test_resume_set_excludes_all_lineage_nodes():
    """No node on the active path appears in the resume set."""
    tree = _hand_built_tree()
    lineage = set(tree.ancestors(tree.active))   # {0, 1, 4}
    assert resume_set(tree).isdisjoint(lineage)


def test_resume_set_covers_all_losers():
    """All loser nodes (2, 3, 5, 6) are in the resume set."""
    tree = _hand_built_tree()
    rs = resume_set(tree)
    for loser_id in (2, 3, 5, 6):
        assert loser_id in rs, f"loser node {loser_id} missing from resume set"


def test_resume_set_empty_for_root_only_tree():
    """A tree with only the virtual root has no resume candidates."""
    tree = Tree()
    tree.add_node((0.5,), None)
    assert resume_set(tree) == set()


def test_resume_set_changes_after_backtrack():
    """Backtracking (set_active to a loser) changes the active lineage and
    therefore the resume set — old winners may become eligible."""
    tree = _hand_built_tree()
    # Original: active=4, lineage={0,1,4}, resume={2,3,5,6}
    assert 1 not in resume_set(tree)   # 1 is on lineage

    # Backtrack: move active pointer to node 3 (a former loser)
    tree.set_active(3)
    # New lineage: {0, 3} (3's ancestors)
    new_rs = resume_set(tree)
    assert 1 in new_rs   # 1 (past winner) is now a resume candidate
    assert 3 not in new_rs   # 3 is the new active


# ---------------------------------------------------------------------------
# ei_over_grid
# ---------------------------------------------------------------------------

def test_ei_over_grid_shape_and_dtype():
    tree = _hand_built_tree()
    model = _fit_model(tree)
    grid = torch.linspace(0.0, 1.0, 128, dtype=torch.float64).unsqueeze(1)
    ei = ei_over_grid(model, grid)
    assert ei.shape == (128,), f"Expected (128,), got {ei.shape}"
    assert ei.dtype == torch.float64


def test_ei_over_grid_non_negative():
    """NEI = exp(logNEI) is always ≥ 0."""
    tree = _hand_built_tree()
    model = _fit_model(tree)
    grid = torch.linspace(0.0, 1.0, 64, dtype=torch.float64).unsqueeze(1)
    ei = ei_over_grid(model, grid)
    assert (ei >= 0).all(), "NEI values must be non-negative"


def test_ei_over_grid_does_not_mutate_rng():
    """ei_over_grid saves/restores RNG state so the outer loop is unaffected."""
    tree = _hand_built_tree()
    model = _fit_model(tree)
    grid = torch.linspace(0.0, 1.0, 32, dtype=torch.float64).unsqueeze(1)

    torch.manual_seed(999)
    ref = torch.rand(5)

    torch.manual_seed(999)
    ei_over_grid(model, grid)   # should consume no random numbers net
    after = torch.rand(5)

    assert torch.allclose(ref, after), "ei_over_grid mutated the RNG state"


# ---------------------------------------------------------------------------
# node_score_ei — synthetic grid (fully deterministic, no GP)
# ---------------------------------------------------------------------------

def _synthetic_setup():
    """Grid with a single EI spike at x=0.35 (index 35)."""
    grid = torch.linspace(0.0, 1.0, 101, dtype=torch.float64).unsqueeze(1)
    ei_grid = torch.zeros(101, dtype=torch.float64)
    ei_grid[35] = 10.0   # spike at x = 0.35
    return grid, ei_grid


def test_node_score_ei_captures_spike_in_window():
    grid, ei_grid = _synthetic_setup()
    # Node at x=0.35, radius=0.3: window [0.05, 0.65] → contains spike
    score = node_score_ei((0.35,), ei_grid, grid, radius=0.3)
    assert score == pytest.approx(10.0)


def test_node_score_ei_misses_spike_outside_window():
    grid, ei_grid = _synthetic_setup()
    # Node at x=0.80, radius=0.3: window [0.50, 1.10] → no spike
    score = node_score_ei((0.80,), ei_grid, grid, radius=0.3)
    assert score == pytest.approx(0.0)


def test_node_score_ei_intended_node_wins_synthetic():
    """With a known EI spike, the node whose window contains it scores highest."""
    grid, ei_grid = _synthetic_setup()
    radius = 0.3

    # Resume nodes at x=0.35, 0.80, 0.85, 0.90
    node_xs = {2: (0.35,), 3: (0.80,), 5: (0.85,), 6: (0.90,)}
    scores = {nid: node_score_ei(nx, ei_grid, grid, radius) for nid, nx in node_xs.items()}

    best = max(scores, key=scores.__getitem__)
    assert best == 2, f"Node 2 should win (window covers EI spike). Scores: {scores}"


def test_node_score_ei_empty_window_returns_zero():
    """Window entirely outside grid range returns 0.0 without error."""
    grid = torch.linspace(0.5, 1.0, 50, dtype=torch.float64).unsqueeze(1)
    ei_grid = torch.ones(50, dtype=torch.float64)
    # Node at x=0.0, radius=0.1 → window [-0.1, 0.1], grid starts at 0.5
    score = node_score_ei((0.0,), ei_grid, grid, radius=0.1)
    assert score == pytest.approx(0.0)


def test_node_score_ei_accepts_tensor_input():
    grid, ei_grid = _synthetic_setup()
    x_tensor = torch.tensor([0.35], dtype=torch.float64)
    score = node_score_ei(x_tensor, ei_grid, grid, radius=0.3)
    assert score == pytest.approx(10.0)


def test_node_score_ei_boundary_inclusive():
    """Grid point exactly at window boundary (distance == radius) is included."""
    grid = torch.tensor([[0.0], [0.3], [0.6], [1.0]], dtype=torch.float64)
    ei_grid = torch.tensor([0.0, 9.0, 0.0, 0.0], dtype=torch.float64)
    # Node at x=0.0, radius=0.3: window [−0.3, 0.3] → x=0.3 is at exactly the edge
    score = node_score_ei((0.0,), ei_grid, grid, radius=0.3)
    assert score == pytest.approx(9.0)


# ---------------------------------------------------------------------------
# Intended node wins — real GP posterior
# ---------------------------------------------------------------------------

def test_intended_node_wins_real_gp():
    """Node 2 (x=0.12, near left basin) should score higher than right-basin nodes.

    GP has learned: left basin (x≈0.06–0.08) >> right basin (x≈0.80–0.90).

    Node 2's trust window [0, 0.42] covers the unexplored left basin where
    the GP's posterior mean is high → high EI there.
    Right-basin nodes (3, 5, 6) have windows ⊂ [0.5, 1.0] where the GP has
    seen only losers → EI is dominated by low-posterior uncertainty.
    """
    tree = _hand_built_tree()
    model = _fit_model(tree)

    grid = torch.linspace(0.0, 1.0, 256, dtype=torch.float64).unsqueeze(1)
    ei_grid = ei_over_grid(model, grid)

    rs = resume_set(tree)   # {2, 3, 5, 6}
    node_xs = {nid: tree.node(nid).x for nid in rs}
    scores = {nid: node_score_ei(node_xs[nid], ei_grid, grid, radius=0.3) for nid in rs}

    best_node = max(scores, key=scores.__getitem__)
    assert best_node == 2, (
        f"Expected node 2 (x={node_xs[2]}) to win backtrack scoring.\n"
        f"Scores: { {nid: f'{v:.4f}' for nid, v in scores.items()} }\n"
        f"GP comparisons: left basin (x≈0.06–0.08) beat right basin (x≈0.80–0.90).\n"
        f"Node 2 window [0, 0.42] should cover the high-EI left-basin region."
    )
