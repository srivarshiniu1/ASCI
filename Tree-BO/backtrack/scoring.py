"""Node-scoring utilities for backtracking.

The core idea: instead of evaluating the acquisition function separately for
each candidate resume node, we compute qLogNEI *once* over the dense grid at
the start of every round, then score every resume node by the maximum EI value
within its trust window.  For 1-D this is a O(n_nodes × n_grid) lookup with
zero extra acquisition-function calls — negligibly cheap.

Public API
----------
ei_over_grid(model, grid)          → (n,) NEI values over the prebuilt grid
node_score_ei(node_x, ei_grid, grid, radius) → scalar max-NEI in trust window
resume_set(tree)                   → set[int] of backtrack-eligible node IDs
"""

from __future__ import annotations

import torch
from torch import Tensor
from botorch.models import PairwiseGP
from botorch.acquisition import qLogNoisyExpectedImprovement

from branch_tree import Tree


def ei_over_grid(model: PairwiseGP, grid: Tensor) -> Tensor:
    """Compute NEI (= exp qLogNEI) over every point of a prebuilt grid.

    A single forward pass evaluates all n grid points simultaneously by
    treating them as a batch of q=1 candidates: shape (n, 1, d).  The RNG
    state is saved and restored so that MC samples inside qLogNEI do not
    consume random numbers that would alter the outer optimisation trajectory.

    Args:
        model: Fitted PairwiseGP in eval mode.
        grid:  (n, d) float64 tensor of evaluation points.

    Returns:
        (n,) float64 tensor of NEI values (non-negative).
    """
    rng_state = torch.get_rng_state()
    acqf = qLogNoisyExpectedImprovement(model, X_baseline=model.datapoints)
    with torch.no_grad():
        log_ei = acqf(grid.unsqueeze(1))   # (n, 1, d) → (n,) log-scaled
    torch.set_rng_state(rng_state)
    return log_ei.exp()


def node_score_ei(
    node_x: tuple | Tensor,
    ei_grid: Tensor,
    grid: Tensor,
    radius: float,
) -> float:
    """Maximum NEI within the trust window centred at node_x.

    The trust window is the l∞-ball around node_x with half-width `radius`:
    every dimension must satisfy |x_i − node_x_i| ≤ radius.  For 1-D this
    reduces to a contiguous slice of the sorted grid, computed via a boolean
    mask in O(n_grid) with no extra acquisition calls.

    Scoring all resume nodes per round therefore costs one acquisition
    evaluation (ei_over_grid) plus O(n_nodes × n_grid) mask operations.

    Args:
        node_x:  Node's design location — tuple, list, or Tensor.
        ei_grid: (n,) NEI values from ei_over_grid, aligned with grid rows.
        grid:    (n, d) grid of evaluation points.
        radius:  Trust-window half-width in each dimension.

    Returns:
        Maximum NEI in the window, or 0.0 if the window contains no grid points.
    """
    nx = torch.as_tensor(node_x, dtype=torch.float64).reshape(-1)   # (d,)
    in_window = ((grid - nx).abs() <= radius).all(dim=-1)            # (n,) bool
    if not in_window.any():
        return 0.0
    return float(ei_grid[in_window].max())


def resume_set(tree: Tree) -> set[int]:
    """All node IDs eligible for backtracking.

    A node is eligible if it is NOT on the path from the current active node
    to the root.  The virtual root (the node with parent=None, always on the
    active lineage) is automatically excluded.

    In a chain trajectory this is the set of all losers.  After a backtrack
    event it also includes previously-visited winners that are no longer on
    the active path — 'abandoned past winners'.  Either way the set is
    computed in O(depth) time via tree.ancestors().

    Returns:
        Set of integer node IDs (empty if every node is on the active lineage,
        e.g. immediately after tree initialisation with only the root).
    """
    lineage = set(tree.ancestors(tree.active))
    return {nid for nid in tree.nodes if nid not in lineage}
