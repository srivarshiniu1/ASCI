"""Acquisition-triggered branching for the SFR A/B latent.

This is the dynamic counterpart of ``sfr.scripted_loop``. The scripted loop
decides *when* and *where* to branch by fiat — at ``fork_round`` it splices a
node at a hardcoded landing point in basin B and moves the frontier there. That
makes the A->B transition an experimental control, not a result: the loop is
told the other basin exists and where it is.

Here the branch is a decision instead. The loop reuses ``BacktrackPolicy``
unchanged — the same state machine driving the camel-2D staged runs:

    max_{n in resume_set} score(n)  >  tau * score(active)

with ``score(n)`` the max NEI in n's trust window (one ``ei_over_grid`` pass per
round over a dense grid), and an optional KG refinement over the top-``kg_m``
EI-ranked targets (``kg_m=0`` is EI-only; ``kg_m>0`` re-ranks by one-step
knowledge gradient). Firing starts a commitment window of ``warm_rounds``
random-in-trust-region rounds followed by ``forced_rounds`` GP-guided ones,
during which the trigger is suspended. ``tau=inf`` is the chain anchor: the
trigger never fires and the run never leaves its starting branch.

What is SFR-specific here (and hence why this is not just ``run_staged_nd``)
--------------------------------------------------------------------------
  trust ball    Proposals use ``sfr.trust_ball`` (l2 ball, no clipping) rather
                than the shared l-inf box, which drags the SFR ridge into a box
                corner. Note the *trigger* still scores an l-inf window via
                ``node_score_ei`` — the box circumscribes the ball, so a node is
                scored on a slightly wider region than the proposer can reach.
                That is the shared policy's contract and is left alone.
  basin lock    Local proposals are clipped to the active node's basin
                (``_basin_bounds``), so a branch cannot drift across x0 = 0.5.
                Crossing basins requires a policy jump — which is the whole
                point: the branch decision, not the proposal noise, is what
                moves the run between basins.
  weighted GP   Every refit goes through ``fit_weighted_pairwise_gp``, so the
                per-edge weighting layer sees the same interface it does in the
                scripted arms.

Reachability
------------
The policy can only resume at nodes that already exist, so basin B has to be in
the tree before any jump can target it. The opening ``warmup_rounds`` therefore
draw candidates **globally** over the full domain (as the camel-2D and Forrester
loops do), not locally around the root. Their losers are what seed the resume
set. With a purely local warm-up the resume set never leaves basin A and the
trigger, correctly, never fires.

Because ``BacktrackPolicy.should_jump`` gates on the shared
``baseline.WARMUP_ROUNDS``, a caller wanting the trigger live from the first
post-warm-up round should pass ``warmup_rounds=WARMUP_ROUNDS``; a shorter
warm-up simply leaves the trigger idle until that round.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from backtrack.policy import BacktrackPolicy, RoundState
from backtrack.run_branching import _best_so_far
from backtrack.scoring import ei_over_grid
from baseline import (
    TRUST_RADIUS,
    WARMUP_ROUNDS,
    _random_candidates,
    _tree_to_model_inputs,
    make_probit_oracle,
)
from branch_tree import Tree
from sfr.scripted_loop import (
    SFRRoundRecord,
    _active_basin,
    _basin_bounds,
    _round_diagnostics,
)
from sfr.trust_ball import ball_candidates, propose_candidates_ball
from weighted_gp import fit_weighted_pairwise_gp, sigma_from_weights
from weights import UniformWeight, WeightFunction

# Backtrack scoring grid: BT_GRID_PER_AXIS^dim points over the full domain.
BT_GRID_PER_AXIS: int = 64


def build_bt_grid(bounds: Tensor, per_axis: int = BT_GRID_PER_AXIS) -> Tensor:
    """Dense (per_axis^d, d) meshgrid over ``bounds`` for the EI/KG scoring pass."""
    axes = [
        torch.linspace(float(bounds[0, i]), float(bounds[1, i]), per_axis,
                       dtype=torch.float64)
        for i in range(bounds.shape[1])
    ]
    return torch.cartesian_prod(*axes) if len(axes) > 1 else axes[0].unsqueeze(1)


def _phase(r: int, model, policy: Optional[BacktrackPolicy], warmup_rounds: int) -> str:
    """Candidate-generation mode for this round, read after should_jump ticked."""
    if r < warmup_rounds or model is None:
        return "warmup"
    if policy is None:
        return "free"
    if policy.in_warm_phase:
        return "committed-warm"
    if policy.in_forced_phase:
        return "committed-forced"
    return "free"


def _decision_scores(decision: dict) -> dict:
    """Flatten policy.last_decision into the few numbers worth keeping per round."""
    ei_ranked = decision.get("ei_ranked") or []
    ei_by_nid = dict(ei_ranked)
    chosen = decision["chosen_nid"]
    out = {
        "criterion": decision["criterion"],
        "tau": decision["tau"],
        "active_score": decision["active_score"],
        "target_ei": ei_by_nid.get(chosen),
        "runner_up_ei": ei_ranked[1][1] if len(ei_ranked) > 1 else None,
        "n_candidates": len(ei_ranked),
    }
    # "criterion == KG" only means the KG pass *ran* — the policy relabels the
    # decision whenever kg_judge returns anything, even when KG's pick and EI's
    # top-ranked node are the same. kg_overrode is the quantity actually worth
    # reporting: did the KG re-rank change which node was resumed?
    if ei_ranked:
        out["ei_top_nid"] = ei_ranked[0][0]
        out["kg_overrode"] = bool(
            decision["criterion"] == "KG" and chosen != ei_ranked[0][0])
    kg = decision.get("kg_results")
    if kg:
        top = next((k for k in kg if k.node_id == chosen), kg[0])
        out.update(target_kg=top.kg_score, target_win_prob=top.win_prob)
    return out


def run_dynamic_sfr(
    n_rounds: int,
    bounds: Tensor,
    true_fn,
    a_center: Tensor,
    *,
    policy: Optional[BacktrackPolicy] = None,
    weight_fn: Optional[WeightFunction] = None,
    warmup_rounds: int = WARMUP_ROUNDS,
    trust_radius: float = TRUST_RADIUS,
    noise_scale: float = 0.1,
    seed: Optional[int] = None,
    capture_models: bool = False,
    bt_grid_per_axis: int = BT_GRID_PER_AXIS,
    basin_lock: bool = True,
) -> tuple[Tree, list[SFRRoundRecord]]:
    """SFR loop whose branch switches are decided by ``policy``, not scripted.

    Drop-in sibling of ``run_scripted_sfr``: same tree, same oracle, same
    weighted refit, same ``SFRRoundRecord`` log — only the branch mechanism
    differs. ``policy=None`` (or ``tau=inf``) is the chain arm.

    Parameters
    ----------
    a_center:
        Root location. The run starts here; whether it stays in this basin is
        now the policy's call.
    policy:
        Shared ``BacktrackPolicy``. Stateful — construct a fresh one per run.
    weight_fn:
        Per-edge weighting; ``UniformWeight()`` when omitted.
    basin_lock:
        Clip local proposals to the active node's basin so basin changes come
        only from jumps. Set False to let the trust ball straddle x0 = 0.5.

    Returns
    -------
    (tree, log) — ``log[r].jumped`` marks jump rounds, with ``jump_from``,
    ``jump_target``, ``jump_criterion`` and ``jump_scores`` describing the
    decision that fired.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)

    oracle = make_probit_oracle(true_fn, noise_scale, rng)
    if weight_fn is None:
        weight_fn = UniformWeight()

    tree = Tree()
    tree.add_node(tuple(float(v) for v in a_center), None)

    model = None
    log: list[SFRRoundRecord] = []

    # Materialise the scoring grid only when the trigger can actually fire, so
    # the chain arm costs exactly what the scripted chain arm costs.
    can_use_policy = policy is not None and not math.isinf(policy.tau)
    bt_grid = build_bt_grid(bounds, bt_grid_per_axis) if can_use_policy else None

    for r in range(n_rounds):
        # ── Branch decision ────────────────────────────────────────────────
        jump_target: Optional[int] = None
        jump_from: Optional[int] = None
        jump_scores: Optional[dict] = None
        if policy is not None:
            can_fire = (
                can_use_policy
                and policy.commitment_remaining == 0
                and r >= warmup_rounds
                and model is not None
            )
            ei_g = ei_over_grid(model, bt_grid) if can_fire else None
            jump_from = tree.active
            jump_target = policy.should_jump(RoundState(
                round_num=r, model=model, tree=tree,
                ei_grid=ei_g, grid=bt_grid, trust_radius=trust_radius,
                eval_grid=bt_grid if (can_fire and policy.kg_m > 0) else None,
            ))
            if jump_target is not None:
                tree.set_active(jump_target)
                jump_scores = _decision_scores(policy.last_decision)
            else:
                jump_from = None

        phase = _phase(r, model, policy, warmup_rounds)

        # ── Candidate generation ───────────────────────────────────────────
        active_x = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
        prop_bounds = _basin_bounds(active_x, bounds) if basin_lock else bounds

        if phase == "warmup":
            # Global draw — this is what puts foreign-basin nodes in the tree
            # and therefore what makes a jump possible at all.
            candidates = _random_candidates(bounds)
        elif phase == "committed-warm":
            candidates = ball_candidates(active_x, trust_radius, prop_bounds, n=3)
        else:
            candidates = propose_candidates_ball(
                model, prop_bounds, active_x, trust_radius)

        # ── Tree update ────────────────────────────────────────────────────
        parent_id = tree.active
        node_ids = [tree.add_node(tuple(candidates[i].tolist()), parent_id)
                    for i in range(3)]
        choice = oracle(candidates)
        winner_id = node_ids[choice]
        loser_ids = [nid for i, nid in enumerate(node_ids) if i != choice]
        tree.record_selection(winner_id, loser_ids, round=r)
        tree.set_active(winner_id)

        # ── Weighted GP refit ──────────────────────────────────────────────
        datapoints, comparisons = _tree_to_model_inputs(tree)
        w_vec = weight_fn(tree.edges, tree.node(tree.active).x, tree)
        sigma = torch.as_tensor(sigma_from_weights(w_vec), dtype=torch.float64)
        fitted = fit_weighted_pairwise_gp(
            datapoints, comparisons, sigma, run_seed=seed or 0, round_idx=r
        )
        if fitted is not None:
            model = fitted

        winner_x = tree.node(winner_id).x
        log.append(SFRRoundRecord(
            round=r,
            active_x=winner_x,
            best_so_far_x=_best_so_far(model, tree) if model is not None else None,
            active_basin=_active_basin(torch.tensor(winner_x, dtype=torch.float64)),
            forked=jump_target is not None,
            phase=phase,
            winner_id=winner_id,
            loser_ids=tuple(loser_ids),
            model=model if capture_models else None,
            diagnostics=(
                _round_diagnostics(tree, w_vec, sigma, model, fitted is not None)
                if capture_models else None
            ),
            jump_from=jump_from,
            jump_target=jump_target,
            jump_criterion=(jump_scores or {}).get("criterion"),
            jump_scores=jump_scores,
        ))

    return tree, log
