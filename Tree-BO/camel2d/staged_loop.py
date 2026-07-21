"""d-general staged tree-BO loop for the 2-D camel experiments.

This is a dimension-general re-implementation of
``backtrack.run_branching.run_branching_simulation``.  It is kept separate on
purpose: run_branching.py hardcodes a 1-D [0,1] scoring grid and 1-D debug
prints, and must stay bit-for-bit backwards compatible for the Forrester
tests, so we do NOT touch it.  Here we instead take an explicit ``bt_grid``
(any dimension) and omit the 1-D-only prints.

Everything algorithmic is reused unchanged from the shared modules — the
BacktrackPolicy state machine, EI scoring, weight function, and weighted GP
refit are all already dimension-general.  Only the orchestration is copied,
so behaviour matches run_branching_simulation on the same seed/grid.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
import torch
from torch import Tensor

from branch_tree import Tree
from baseline import (
    TRUST_RADIUS, WARMUP_ROUNDS,
    _random_candidates, _local_bounds, _propose_candidates,
    _fit_pairwise_gp, _tree_to_model_inputs, make_probit_oracle,
)
from backtrack.policy import BacktrackPolicy, RoundState
from backtrack.scoring import ei_over_grid
from backtrack.run_branching import (
    BranchingRoundRecord, _best_so_far, _round_phase,
)
from weights import WeightFunction
from weighted_gp import fit_weighted_pairwise_gp, sigma_from_weights


def run_staged_nd(
    n_rounds:       int,
    bounds:         Tensor,
    true_fn:        Callable[[Tensor], Tensor],
    bt_grid:        Tensor,
    noise_scale:    float                     = 0.1,
    trust_radius:   float                     = TRUST_RADIUS,
    seed:           Optional[int]             = None,
    policy:         Optional[BacktrackPolicy] = None,
    weight_fn:      Optional[WeightFunction]  = None,
    round_callback: Optional[Callable]        = None,
) -> tuple[Tree, list[BranchingRoundRecord]]:
    """Chain designer with optional backtracking + weights, in any dimension.

    Parameters mirror run_branching_simulation, except ``bt_grid`` is a
    required (n, d) tensor of scoring points over the true bounds (the caller
    builds a meshgrid) and there is no verbose/debug printing.
    """
    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

    oracle = make_probit_oracle(true_fn, noise_scale, rng)

    tree = Tree()
    center = tuple(((bounds[0] + bounds[1]) / 2).tolist())
    tree.add_node(center, None)

    model: Optional[object] = None
    log: list[BranchingRoundRecord] = []
    proposal_center: Optional[Tensor] = None

    _can_use_policy = policy is not None and not math.isinf(policy.tau)
    grid = bt_grid if _can_use_policy else None

    for r in range(n_rounds):
        # ── Backtrack check ────────────────────────────────────────────────
        jump_target: Optional[int] = None
        if policy is not None:
            can_fire = (
                _can_use_policy
                and policy.commitment_remaining == 0
                and r >= WARMUP_ROUNDS
                and model is not None
            )
            ei_g = ei_over_grid(model, grid) if can_fire else None
            rs_state = RoundState(
                round_num=r, model=model, tree=tree,
                ei_grid=ei_g, grid=grid, trust_radius=trust_radius,
                eval_grid=grid if (can_fire and policy.kg_m > 0) else None,
            )
            jump_target = policy.should_jump(rs_state)
            if jump_target is not None:
                tree.set_active(jump_target)

        phase = _round_phase(r, model, policy)

        # ── Candidate generation ───────────────────────────────────────────
        if policy is not None and policy.in_warm_phase:
            active_x_t = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
            local_bnds = _local_bounds(active_x_t, bounds, trust_radius)
            candidates = _random_candidates(local_bnds)
            proposal_center = active_x_t
        elif r < WARMUP_ROUNDS or model is None:
            candidates = _random_candidates(bounds)
            proposal_center = None
        else:
            proposal_center = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
            candidates = _propose_candidates(model, bounds, proposal_center, trust_radius)

        # ── Tree update ────────────────────────────────────────────────────
        parent_id = tree.active
        node_ids = [
            tree.add_node(tuple(candidates[i].tolist()), parent_id)
            for i in range(3)
        ]
        choice = oracle(candidates)
        winner_id = node_ids[choice]
        loser_ids = [nid for i, nid in enumerate(node_ids) if i != choice]

        tree.record_selection(winner_id, loser_ids, round=r)
        tree.set_active(winner_id)

        # ── GP refit (weighted when weight_fn supplied) ────────────────────
        datapoints, comparisons = _tree_to_model_inputs(tree)
        if weight_fn is None:
            fitted = _fit_pairwise_gp(datapoints, comparisons, run_seed=seed, round_idx=r)
        else:
            w_vec = weight_fn(tree.edges, tree.node(tree.active).x, tree)
            sigma = torch.as_tensor(sigma_from_weights(w_vec), dtype=torch.float64)
            fitted = fit_weighted_pairwise_gp(
                datapoints, comparisons, sigma, run_seed=seed, round_idx=r
            )
        if fitted is not None:
            model = fitted

        if round_callback is not None and model is not None:
            round_callback(r, model, candidates, choice, proposal_center,
                           trust_radius, bounds, tree)

        log.append(BranchingRoundRecord(
            round=r,
            candidates=candidates.clone(),
            choice=choice,
            active_x=tree.node(winner_id).x,
            best_so_far_x=_best_so_far(model, tree),
            jumped=(jump_target is not None),
            jump_target=jump_target,
            phase=phase,
        ))

    return tree, log
