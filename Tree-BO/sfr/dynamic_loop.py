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
round over a dense grid). Target selection is EI-only: this loop passes
``eval_grid=None``, so the policy's KG refinement never runs and the EI ratio
test both fires the jump and picks the node to resume. Firing starts a
commitment window of ``warm_rounds``
random-in-trust-region rounds followed by ``forced_rounds`` GP-guided ones,
during which the trigger is suspended. ``tau=inf`` is the chain anchor: the
trigger never fires and the run never leaves its starting branch.

What is SFR-specific here (and hence why this is not just ``run_staged_nd``)
--------------------------------------------------------------------------
  unlocalised   Proposals are not localised to the active node in any way. Every
  proposals     post-warm-up round optimises qUCB over the full domain. There is
                no trust region (the l2 ball in ``sfr.trust_ball`` is gone from
                this path; ``scripted_loop`` still uses it) and no basin clip, so
                neither the incumbent's coordinates nor the side of x0 = 0.5 it
                sits on restricts where the next candidates may land.

                Consequence worth being explicit about: a round can now cross
                x0 = 0.5 on its own, so the policy jump is no longer the only
                way the run changes basin. ``crossed_split`` on a jump row and
                "the run moved basin" are therefore different questions, and the
                per-round ``active_basin`` is what answers the second.

                The *trigger* is unaffected. It still scores an l-inf window of
                half-width ``trust_radius`` via ``node_score_ei``, so that radius
                is now purely a scoring parameter — how large a neighbourhood a
                resume candidate is judged on — and says nothing about how far a
                proposal may move. That asymmetry is the shared policy's
                contract and is left alone.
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

import copy

import math
from typing import Optional

import numpy as np
import torch
from botorch.acquisition import qUpperConfidenceBound
from torch import Tensor

from backtrack.policy import BacktrackPolicy, RoundState
from backtrack.run_branching import _best_so_far
from backtrack.scoring import ei_over_grid
from baseline import (
    TRUST_RADIUS,
    WARMUP_ROUNDS,
    _dedup_candidates,
    _random_candidates,
    _tree_to_model_inputs,
    make_probit_oracle,
    make_probit_ranking_oracle,
    optimize_acqf,
)
from branch_tree import Tree, emit_round
from sfr.scripted_loop import (
    SFRRoundRecord,
    _active_basin,
    _round_diagnostics,
    build_diag_grid,
    true_optima_on_grid,
)
from weighted_gp import (
    fit_weighted_pairwise_gp,
    prior_bootstrap_kernel,
    sigma_from_weights,
    LAMBDA_RANK3,
)
from weights import UniformWeight, WeightFunction

# Backtrack scoring grid: BT_GRID_PER_AXIS^dim points over the full domain.
BT_GRID_PER_AXIS: int = 64

# Exploration weight for the proposal acquisition. BoTorch's qUCB evaluates
# mean + sqrt(beta * pi / 2) * |Y - mean| over the MC samples, so this is a
# 0.63-sd bonus: proposals are near-greedy on the posterior mean. That is
# deliberate. Exploration in this loop is the branching policy's job — the
# trigger is what moves the run to a different basin — so the proposer is left
# to exploit wherever the run currently is rather than roaming on its own.
#
# The PairwiseGP latent has no scale of its own (it is identified only up to a
# positive affine map), but both UCB terms live in that same latent scale, so
# the ratio beta controls is scale-free. What is *not* scale-free is comparing
# a UCB value against anything else: unlike NEI it is not an improvement over
# the incumbent, it can be negative, and its magnitude means nothing alone.
# That is why the branching trigger still scores on NEI via ``ei_over_grid``.
UCB_BETA: float = 0.25


def build_bt_grid(bounds: Tensor, per_axis: int = BT_GRID_PER_AXIS) -> Tensor:
    """Dense (per_axis^d, d) meshgrid over ``bounds`` for the EI/KG scoring pass."""
    axes = [
        torch.linspace(float(bounds[0, i]), float(bounds[1, i]), per_axis,
                       dtype=torch.float64)
        for i in range(bounds.shape[1])
    ]
    return torch.cartesian_prod(*axes) if len(axes) > 1 else axes[0].unsqueeze(1)


def _propose_candidates_global(
    model,
    bounds: Tensor,
    q: int = 3,
    num_restarts: int = 5,
    raw_samples: int = 128,
    beta: float = UCB_BETA,
) -> Tensor:
    """qUCB over the full domain — no trust region, no basin clip.

    The active node does not enter candidate generation at all. Where the run
    currently stands no longer bounds where it may propose next; only the
    posterior does.

    ``beta`` is low by default (see ``UCB_BETA``), so this exploits: it chases
    posterior mean rather than variance. Crossing to the other basin unprompted
    is correspondingly rarer than it was under qNEI, which pushed toward
    unexplored regions on its own. Basin changes are now overwhelmingly the
    policy's doing — which sharpens the branching result rather than diluting
    it, but it does mean the ``crossed_split`` / ``active_basin`` distinction in
    the module docstring matters more, not less.
    """
    acqf = qUpperConfidenceBound(model, beta=beta)
    candidates, _ = optimize_acqf(
        acqf, bounds=bounds, q=q, num_restarts=num_restarts, raw_samples=raw_samples,
    )
    return _dedup_candidates(candidates.detach(), bounds)


def _phase(
    r: int,
    model,
    policy: Optional[BacktrackPolicy],
    warmup_rounds: int,
    commitment: int,
) -> str:
    """Candidate-generation mode for this round.

    ``commitment`` is the commitment counter *governing this round*, which is
    not what ``policy.commitment_remaining`` holds by the time this is called.
    ``should_jump`` decrements at the top of the round it suspends, so reading
    the live counter here mislabels the final committed round: on the round
    where the counter goes 1 -> 0 the trigger was suspended, yet
    ``in_forced_phase`` (``0 < 0 <= forced``) is already False and the round
    was logged "free". The commitment window is ``1 + warm + forced`` rounds
    long — the firing round plus the rounds it suspends — and the label now
    covers all of them.

    Callers pass the counter *before* the decrement, or, on a firing round, the
    value ``should_jump`` just set. Reading it off the policy is what went
    wrong; the loop holds it explicitly instead.
    """
    if r < warmup_rounds or model is None:
        return "warmup"
    if policy is None or commitment <= 0:
        return "free"
    # Same split ``BacktrackPolicy`` uses, applied to the pre-decrement count:
    # the warm phase is the leading ``warm_rounds`` of the window, the forced
    # phase the trailing ``forced_rounds``.
    if commitment > policy.forced_rounds:
        return "committed-warm"
    return "committed-forced"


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
    # ``criterion`` is always "EI" here — this loop never asks for the policy's
    # KG refinement (see eval_grid below), so ``chosen`` is by construction
    # ``ei_ranked[0]``. The field is kept because it is the policy's own label
    # for the decision and reading it is how a record stays honest if that ever
    # changes.
    if ei_ranked:
        out["ei_top_nid"] = ei_ranked[0][0]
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
    elicitation: str = "pick",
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
    trust_radius:
        Scoring-only. Forwarded to ``RoundState`` so ``node_score_ei`` can size
        the l-inf window each resume candidate is judged on. It does not bound
        candidate generation anywhere in this loop. Kept under the policy's own
        name because ``RoundState.trust_radius`` is the field it feeds.
        Enlarging it makes node windows overlap and quietly starves the trigger;
        it is not a proposal-locality knob.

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

    _make_oracle = (make_probit_ranking_oracle if elicitation == "rank"
                    else make_probit_oracle)
    oracle = _make_oracle(true_fn, noise_scale, rng)
    # sqrt(3/2) in rank mode: one elicitation act produced all three edges,
    # so their joint precision must match the ranking's 2 degrees of freedom.
    _lam = LAMBDA_RANK3 if elicitation == "rank" else 1.0
    if weight_fn is None:
        weight_fn = UniformWeight()

    tree = Tree()
    tree.add_node(tuple(float(v) for v in a_center), None)

    model = None
    # The kernel the weights consult. Always a real one: it starts at the
    # model's prior hyperparameters and is replaced by each successful fit, so
    # round 0 takes the same code path as every other round and ``rho_hat``
    # never sees a None. ``weight_kernel_source`` rides along so a run's
    # provenance is readable from the log rather than inferred from the weights
    # — "prior_bootstrap" and a topology-only ablation are different runs that
    # used to produce identical numbers.
    weight_kernel = prior_bootstrap_kernel(int(bounds.shape[-1]))
    weight_kernel_source = "prior_bootstrap"
    log: list[SFRRoundRecord] = []

    # Materialise the scoring grid only when the trigger can actually fire, so
    # the chain arm costs exactly what the scripted chain arm costs.
    can_use_policy = policy is not None and not math.isinf(policy.tau)
    bt_grid = build_bt_grid(bounds, bt_grid_per_axis) if can_use_policy else None

    # Argmax diagnostics ride on capture_models, which is already the "this is
    # the arm we are instrumenting" switch — they cost a posterior call over a
    # dense grid per round and must not be charged to the uncaptured arms.
    # Built once: the grid is fixed and the reference optima depend only on
    # true_fn.
    diag_grid = build_diag_grid(bounds) if capture_models else None
    true_opt = (true_optima_on_grid(true_fn, diag_grid)
                if diag_grid is not None else None)

    for r in range(n_rounds):
        # ── Branch decision ────────────────────────────────────────────────
        jump_target: Optional[int] = None
        jump_from: Optional[int] = None
        jump_scores: Optional[dict] = None
        jump_from_x: Optional[tuple] = None
        jump_target_x: Optional[tuple] = None
        # The counter as it stands *before* should_jump ticks it — the value
        # that governs whether this round is committed. Captured here because
        # should_jump decrements in place and the post-call value is one round
        # ahead of the round being labelled.
        commitment = policy.commitment_remaining if policy is not None else 0
        if policy is not None:
            can_fire = (
                can_use_policy
                and policy.commitment_remaining == 0
                and r >= warmup_rounds
                and model is not None
            )
            ei_g = ei_over_grid(model, bt_grid) if can_fire else None
            jump_from = tree.active
            # eval_grid=None keeps the policy on its EI-only path: target
            # selection is the EI ratio test and nothing else. The shared
            # policy still implements a KG refinement, but this loop never
            # supplies the grid it needs, so it cannot run regardless of kg_m.
            jump_target = policy.should_jump(RoundState(
                round_num=r, model=model, tree=tree,
                ei_grid=ei_g, grid=bt_grid, trust_radius=trust_radius,
                eval_grid=None,
            ))
            if jump_target is not None:
                # Read both x's before set_active moves the pointer, so
                # jump_from_x is the node departed from and not the one landed
                # on. Neither is recoverable later: the tree is not returned to
                # the caller as a per-round object, and the target is typically
                # a loser, whose x is in no round record.
                jump_from_x = tree.node(jump_from).x
                jump_target_x = tree.node(jump_target).x
                tree.set_active(jump_target)
                jump_scores = _decision_scores(policy.last_decision)
                # A firing round opens the window rather than consuming a round
                # of it, so this round is governed by the count should_jump just
                # set, not by the zero it was entered with.
                commitment = policy.commitment_remaining
            else:
                jump_from = None

        phase = _phase(r, model, policy, warmup_rounds, commitment)

        # ── Candidate generation ───────────────────────────────────────────
        # Every branch draws from the full domain. The active node's location
        # constrains nothing: no trust region, no basin clip.
        if phase == "warmup":
            candidates = _random_candidates(bounds)
        elif phase == "committed-warm":
            candidates = _random_candidates(bounds)
        else:
            candidates = _propose_candidates_global(model, bounds)

        # ── Tree update ────────────────────────────────────────────────────
        parent_id = tree.active
        node_ids = [tree.add_node(tuple(candidates[i].tolist()), parent_id)
                    for i in range(3)]
        order = emit_round(tree, node_ids, candidates, oracle, r,
                           mode=elicitation)
        choice = order[0]
        winner_id = node_ids[choice]
        # Same list emit_round recorded the edges from, in the same order — the
        # round record and the edge log must agree on which sibling is which.
        loser_ids = [node_ids[i] for i in order[1:]]

        # ── Weighted GP refit ──────────────────────────────────────────────
        datapoints, comparisons = _tree_to_model_inputs(tree)
        # ``weight_kernel`` is still the *previous* round's fit here — it is
        # reassigned below. That is deliberate: ExpProductWeight reads it for
        # rho_hat under spatial_mode="kernel", and weighting with a fit the
        # weights themselves produced would be circular. On round 0 it is the
        # prior bootstrap. Under the default spatial_mode="l1" the weights read
        # no kernel at all, which removes that loop rather than lagging it; the
        # argument is still passed so every arm takes the same code path and
        # the ablation stays runnable.
        # Captured before the refit below can advance it: this names the kernel
        # that produced *this* round's weights, not the one the next round will
        # use. Recording it after the update would label every round "lagged"
        # and hide the one round that was not.
        kernel_source_used = weight_kernel_source
        w_vec = weight_fn(
            tree.edges, tree.node(tree.active).x, tree, weight_kernel
        )
        sigma = torch.as_tensor(sigma_from_weights(w_vec, lam=_lam), dtype=torch.float64)
        fitted = fit_weighted_pairwise_gp(
            datapoints, comparisons, sigma, run_seed=seed or 0, round_idx=r
        )
        if fitted is not None:
            model = fitted
            # A frozen snapshot of round t-1, not a live handle. ``fitted`` is
            # also the acquisition model, and its ``covar_module`` keeps being
            # the object that model computes with — aliasing it would make
            # "lagged" mean "whatever that module happens to hold when the next
            # round reads it". One deepcopy of a two-parameter module per round
            # is free and closes the aliasing class outright.
            weight_kernel = copy.deepcopy(fitted.covar_module)
            weight_kernel_source = "lagged"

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
                _round_diagnostics(tree, w_vec, sigma, model, fitted is not None,
                                   diag_grid=diag_grid, true_opt=true_opt)
                if capture_models else None
            ),
            jump_from=jump_from,
            jump_target=jump_target,
            jump_criterion=(jump_scores or {}).get("criterion"),
            jump_scores=jump_scores,
            jump_from_x=jump_from_x,
            jump_target_x=jump_target_x,
            weight_spatial_mode=getattr(weight_fn, "spatial_mode", None),
            weight_kernel_source=kernel_source_used,
        ))

    return tree, log
