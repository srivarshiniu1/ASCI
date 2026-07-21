"""Backtrack trigger and commitment state machine.

BacktrackPolicy encodes a single rule:
  "If the best foreign node can improve much more than the current trust
   region, abandon the current branch and resume from that node."

Formally, the trigger fires when

    max_{n ∈ resume_set} score(n)  >  τ × score(active_node)

where score(n) is the maximum NEI within n's trust window (precomputed once
per round via ei_over_grid).  When the trigger fires the policy enters a
commitment period of warm_rounds + forced_rounds rounds during which:

  * warm_rounds:   random candidates drawn from inside the new node's TR
                   (local analogue of the global warm-up in run_simulation)
  * forced_rounds: normal GP-guided acquisition from the new node's TR

The trigger is suspended throughout all commitment rounds.

τ = ∞ is the regression anchor: the trigger never fires, the commitment
counter never advances, and run_simulation_with_backtrack produces
bit-for-bit the same trajectory as run_simulation with the same seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
from torch import Tensor
from botorch.models import PairwiseGP

from branch_tree import Tree
from baseline import (
    TRUST_RADIUS, WARMUP_ROUNDS,
    _random_candidates, _local_bounds, _propose_candidates,
    _fit_pairwise_gp, _tree_to_model_inputs,
    make_probit_oracle, RoundRecord,
)
from backtrack.scoring import ei_over_grid, node_score_ei, resume_set
from backtrack.kg_judge import kg_judge, KGResult  # noqa: F401 — KGResult re-exported


# ---------------------------------------------------------------------------
# Round context (passed to should_jump each round)
# ---------------------------------------------------------------------------

@dataclass
class RoundState:
    """All information should_jump needs to decide whether to fire.

    ei_grid and grid are None when the trigger cannot fire this round
    (global warm-up, tau=inf, or commitment period).  should_jump handles
    the None case gracefully so the run loop can always call it once.

    eval_grid is only required when BacktrackPolicy.kg_m > 0 and a KG
    refinement pass should follow an EI trigger.  Pass None to skip KG.
    """
    round_num:    int
    model:        Optional[PairwiseGP]
    tree:         Tree
    ei_grid:      Optional[Tensor]   # (n,) NEI from ei_over_grid, or None
    grid:         Optional[Tensor]   # (n, d) aligned grid, or None
    trust_radius: float
    eval_grid:    Optional[Tensor] = None  # (M, d) for KG max-mean scoring


# ---------------------------------------------------------------------------
# Backtrack policy (state machine)
# ---------------------------------------------------------------------------

@dataclass
class BacktrackPolicy:
    """Trigger + commitment state machine for the backtracking BO loop.

    Attributes
    ----------
    tau:
        Ratio threshold.  The trigger fires when the best foreign node's
        max-NEI exceeds τ × the current trust-region's max-NEI.
        Set to float('inf') to disable backtracking (regression anchor).
    warm_rounds:
        Random-candidate rounds inside the new node's TR after a jump.
    forced_rounds:
        GP-guided rounds inside the new node's TR after the warm phase.
    commitment_remaining:
        Internal down-counter.  Set to warm_rounds + forced_rounds on a
        jump; decremented by one every round while > 0; not a constructor
        argument.
    """
    tau:           float = 2.0
    warm_rounds:   int   = 3
    forced_rounds: int   = 3
    kg_m:          int   = 0    # 0 = EI-only; N > 0 = run KG on top-N EI candidates
    commitment_remaining: int = field(default=0, init=False, repr=False)
    # Diagnostics for the most recent *firing* of the trigger, populated in
    # should_jump. Lets the run loop log which criterion (EI/KG) drove the jump
    # and the scores of the chosen target and its runner-up, without changing
    # should_jump's return type. None until the trigger first fires.
    last_decision: Optional[dict] = field(default=None, init=False, repr=False)

    # ── Phase queries ────────────────────────────────────────────────────────

    @property
    def is_committed(self) -> bool:
        """True whenever the trigger is suspended (warm or forced phase)."""
        return self.commitment_remaining > 0

    @property
    def in_warm_phase(self) -> bool:
        """True during the random-candidate rounds immediately after a jump."""
        return self.commitment_remaining > self.forced_rounds

    @property
    def in_forced_phase(self) -> bool:
        """True during the GP-guided rounds that follow the warm phase."""
        return 0 < self.commitment_remaining <= self.forced_rounds

    # ── Main interface ───────────────────────────────────────────────────────

    def should_jump(self, rs: RoundState) -> Optional[int]:
        """Check the trigger for this round.  Must be called exactly once.

        Returns the target node ID when the trigger fires, None otherwise.
        Handles the commitment decrement internally so the caller does not
        need to call a separate tick() method.

        Returns None during:
          * Commitment period — decrements commitment_remaining and suppresses.
          * Global warm-up (round < WARMUP_ROUNDS or model is None).
          * tau = ∞ — trigger permanently disabled; commitment never started.
          * ei_grid / grid not provided (caller signals "don't fire").
          * Ratio condition not satisfied.

        On fire:
          * Sets commitment_remaining = warm_rounds + forced_rounds.
          * Returns the best-scoring node in resume_set.
        """
        # 1. Commitment: decrement and suppress.  Checked first so the counter
        #    advances even when called during global warm-up rounds (though
        #    commitment_remaining is 0 then, so this is a no-op in practice).
        if self.commitment_remaining > 0:
            self.commitment_remaining -= 1
            return None

        # 2. Trigger permanently disabled (regression anchor).
        if math.isinf(self.tau):
            return None

        # 3. Global warm-up or unfitted model.
        if rs.round_num < WARMUP_ROUNDS or rs.model is None:
            return None

        # 4. EI not computed for this round (caller signals "skip").
        if rs.ei_grid is None or rs.grid is None:
            return None

        # 5. No nodes to resume to.
        rs_nodes = resume_set(rs.tree)
        if not rs_nodes:
            return None

        # 6. Score active TR and all foreign nodes.
        active_x    = rs.tree.node(rs.tree.active).x
        active_score = node_score_ei(active_x, rs.ei_grid, rs.grid, rs.trust_radius)

        foreign_scores = {
            nid: node_score_ei(
                rs.tree.node(nid).x, rs.ei_grid, rs.grid, rs.trust_radius
            )
            for nid in rs_nodes
        }

        ei_ranked  = sorted(
            foreign_scores.items(), key=lambda kv: kv[1], reverse=True
        )
        best_nid, best_score = ei_ranked[0]

        # 7. Ratio test (strict inequality; handles tau*0 = 0 and inf*0 = nan
        #    correctly via Python's nan-comparison rules).
        if best_score > self.tau * active_score:
            self.commitment_remaining = self.warm_rounds + self.forced_rounds

            decision = {
                "round":        rs.round_num,
                "tau":          self.tau,
                "active_score": active_score,   # EI (NEI) in the incumbent's TR
                "ei_ranked":    ei_ranked,      # [(nid, ei_score)] desc, all foreign
                "criterion":    "EI",
                "chosen_nid":   best_nid,
                "kg_results":   None,
            }

            # Optional KG refinement: re-rank the top-m by information value.
            if self.kg_m > 0 and rs.eval_grid is not None:
                top_m = [nid for nid, _ in ei_ranked[:self.kg_m]]
                kg_results = kg_judge(
                    rs.model, top_m, rs.tree, rs.eval_grid,
                    round_idx=rs.round_num,
                )
                if kg_results:
                    decision["criterion"]  = "KG"
                    decision["chosen_nid"] = kg_results[0].node_id
                    decision["kg_results"] = kg_results

            self.last_decision = decision
            return decision["chosen_nid"]

        return None


# ---------------------------------------------------------------------------
# Simulation runner with backtracking
# ---------------------------------------------------------------------------

def run_simulation_with_backtrack(
    n_rounds:       int,
    bounds:         Tensor,
    true_fn:        Callable[[Tensor], Tensor],
    noise_scale:    float                  = 0.1,
    trust_radius:   float                  = TRUST_RADIUS,
    seed:           Optional[int]          = None,
    policy:         Optional[BacktrackPolicy] = None,
    round_callback: Optional[Callable]     = None,
    bt_grid_n:      int                    = 256,
) -> tuple[Tree, list[RoundRecord]]:
    """Chain designer with optional BacktrackPolicy.

    Identical to run_simulation (same RNG sequence, same trajectory) when:
      - policy is None, or
      - policy.tau == float('inf')

    The tau=∞ case is the regression anchor: no ei_over_grid call is made,
    no random numbers are consumed by the policy layer, and every round
    follows the exact same code path as run_simulation.

    Additional behaviour when policy is active (tau < ∞):
      - ei_over_grid is called once per round when the trigger may fire.
        ei_over_grid saves/restores the torch RNG state so it does not
        perturb the optimisation trajectory.
      - On a jump: tree.set_active() moves the frontier; warm_rounds of
        local-random candidates are generated inside the new node's TR;
        then forced_rounds of GP-guided candidates follow.
      - Trigger is suspended throughout the commitment period.
    """
    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)   # scipy (optimize_acqf) draws from numpy's RNG

    oracle = make_probit_oracle(true_fn, noise_scale, rng)

    tree = Tree()
    center = tuple(((bounds[0] + bounds[1]) / 2).tolist())
    tree.add_node(center, None)

    model:          Optional[PairwiseGP] = None
    log:            list[RoundRecord]    = []
    proposal_center: Optional[Tensor]   = None

    # Scoring grid — only materialised when the trigger can fire.
    _can_use_policy = policy is not None and not math.isinf(policy.tau)
    bt_grid = (
        torch.linspace(0.0, 1.0, bt_grid_n, dtype=torch.float64).unsqueeze(1)
        if _can_use_policy
        else None
    )

    for r in range(n_rounds):

        # ── BACKTRACK CHECK ─────────────────────────────────────────────────
        # Compute EI only when the trigger might actually fire: non-inf tau,
        # not committed, past global warm-up, and model fitted.  This ensures
        # zero extra computation (and zero RNG perturbation) for tau=∞.
        if policy is not None:
            can_fire = (
                _can_use_policy
                and policy.commitment_remaining == 0
                and r >= WARMUP_ROUNDS
                and model is not None
            )
            ei_g = ei_over_grid(model, bt_grid) if can_fire else None
            rs_state = RoundState(
                round_num=r, model=model, tree=tree,
                ei_grid=ei_g, grid=bt_grid,
                trust_radius=trust_radius,
                # Provide eval_grid for KG scoring only when it might be used.
                eval_grid=bt_grid if (can_fire and policy.kg_m > 0) else None,
            )
            jump_target = policy.should_jump(rs_state)
            if jump_target is not None:
                tree.set_active(jump_target)
        # (policy=None → identical path to run_simulation, nothing extra)

        # ── CANDIDATE GENERATION ────────────────────────────────────────────
        # For tau=∞: policy.in_warm_phase is always False → elif/else path
        #            is identical to run_simulation.
        if policy is not None and policy.in_warm_phase:
            # Local warm-up: random inside the new node's trust window.
            active_x = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
            local_bnds = _local_bounds(active_x, bounds, trust_radius)
            candidates = _random_candidates(local_bnds)
            proposal_center = active_x
        elif r < WARMUP_ROUNDS or model is None:
            candidates = _random_candidates(bounds)
            proposal_center = None
        else:
            proposal_center = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
            candidates = _propose_candidates(model, bounds, proposal_center, trust_radius)

        # ── TREE UPDATE ─────────────────────────────────────────────────────
        parent_id = tree.active
        node_ids = [
            tree.add_node(tuple(candidates[i].tolist()), parent_id)
            for i in range(3)
        ]

        choice   = oracle(candidates)
        winner_id = node_ids[choice]
        loser_ids = [nid for i, nid in enumerate(node_ids) if i != choice]

        tree.record_selection(winner_id, loser_ids, round=r)
        tree.set_active(winner_id)

        # ── GP REFIT ────────────────────────────────────────────────────────
        datapoints, comparisons = _tree_to_model_inputs(tree)
        fitted = _fit_pairwise_gp(datapoints, comparisons, run_seed=seed, round_idx=r)
        if fitted is not None:
            model = fitted

        if round_callback is not None and model is not None:
            round_callback(r, model, candidates, choice, proposal_center,
                           trust_radius, bounds, tree)

        log.append(RoundRecord(
            round=r,
            candidates=candidates.clone(),
            choice=choice,
            incumbent_x=tree.node(winner_id).x,
        ))

    return tree, log
