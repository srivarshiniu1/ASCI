

"""run_branching_simulation — extended loop with BacktrackPolicy + rich records.

Extends the chain designer (baseline.run_simulation) without modifying it:

  * Accepts an optional BacktrackPolicy hook inserted before candidate
    generation each round.
  * Returns BranchingRoundRecord objects instead of RoundRecord, exposing:
      - active_x:      location of the round's winner (the new active node)
      - best_so_far_x: argmax posterior mean across all visited nodes
                        (may differ from active_x after a backtrack jump)
      - jumped:        True when a backtrack jump fired this round
      - jump_target:   node ID of the jump target, or None
      - phase:         "warmup" | "committed-warm" | "committed-forced" | "free"

Base-case guarantee
-------------------
When policy=None or policy.tau=inf, active_x[r] matches run_simulation()'s
incumbent_x[r] bit-for-bit on the same seed.  The regression tests in
test_run_branching.py validate this invariant for every code path.
"""

from __future__ import annotations

import copy

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
from torch import Tensor
from botorch.models import PairwiseGP

from branch_tree import Tree, emit_round
from baseline import (
    TRUST_RADIUS, WARMUP_ROUNDS,
    _random_candidates, _local_bounds, _propose_candidates,
    _fit_pairwise_gp, _tree_to_model_inputs,
    make_probit_oracle,
    make_probit_ranking_oracle,
    invoke_round_callback,
)
from backtrack.policy import BacktrackPolicy, RoundState
from backtrack.scoring import ei_over_grid
from weights import WeightFunction
from weighted_gp import (
    SIGMA_BASE,
    SIGMA_MAX,
    fit_weighted_pairwise_gp,
    prior_bootstrap_kernel,
    sigma_from_weights,
    LAMBDA_RANK3,
)


# ---------------------------------------------------------------------------
# Extended per-round record
# ---------------------------------------------------------------------------

@dataclass
class BranchingRoundRecord:
    """Per-round data from run_branching_simulation.

    Fields
    ------
    round:
        Round index (0-based).
    candidates:
        (3, d) tensor — the three designs presented to the oracle this round.
    choice:
        Oracle's pick: index 0, 1, or 2.
    active_x:
        Design location of the round's winner (new active node after this
        round).  Identical to RoundRecord.incumbent_x in the chain case.
    best_so_far_x:
        Argmax of the posterior mean across ALL visited nodes at the end
        of this round.  Falls back to active_x when no model is available.
        After a backtrack jump, best_so_far_x may remain in the original
        branch while active_x moves to the new branch head.
    jumped:
        True when a backtrack trigger fired at the START of this round,
        moving the active pointer before candidates were generated.
    jump_target:
        Node ID of the resume node selected by the trigger (None if
        jumped=False).
    weight_spatial_mode / weight_kernel_source:
        How this round's weights were computed. ``spatial_mode`` is the arm's
        setting; ``kernel_source`` is "prior_bootstrap" on the cold-start round
        and "lagged" once a fit exists to carry forward. Both are None when the
        run is unweighted. Recorded because ``spatial_mode="off"`` and a
        ρ̂-less cold start produce identical weights, and a result whose
        configuration can only be inferred from its numbers is not a result you
        can audit.
    phase:
        Candidate-generation mode for this round:
          "warmup"           — global random (r < WARMUP_ROUNDS or no model)
          "committed-warm"   — local random inside the jumped-to node's TR
          "committed-forced" — GP-guided from the jumped-to node's TR
          "free"             — normal GP-guided exploitation
    """
    round:         int
    candidates:    Tensor
    choice:        Optional[int]  = None    # == order[0]; kept for existing callers
    active_x:      tuple          = ()
    best_so_far_x: tuple          = ()
    jumped:        bool           = False
    jump_target:   Optional[int]  = None
    phase:         str            = ""
    # Full elicited ordering, best first. One element when the record was built
    # from ``choice=`` alone — see baseline.RoundRecord for why that is not
    # padded out to a full permutation.
    order:         Optional[list[int]] = None
    # Provenance of the weight computation, so a run's configuration is
    # readable from its log rather than reverse-engineered from weight values.
    # spatial_mode="off" and a cold-start kernel used to be indistinguishable
    # downstream; these two fields are what separate them.
    #
    # "l1" | "off" | "kernel" | None if unweighted. "on" was the old name for
    # "kernel" and no longer exists — a log carrying it predates the L1 spatial
    # term, so its beta/gamma are on a different scale and do not compare.
    weight_spatial_mode:  Optional[str] = None
    weight_kernel_source: Optional[str] = None   # "lagged" | "prior_bootstrap"

    def __post_init__(self) -> None:
        if self.order is None and self.choice is None:
            raise ValueError("BranchingRoundRecord needs order= or choice=")
        if self.order is None:
            self.order = [self.choice]
        self.choice = self.order[0]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fmt_vec(t, places: int = 4) -> str:
    """Comma-joined fixed-point rendering of a tensor of any shape.

    Exists so the round diagnostic works in any dimension; ``.item()`` silently
    restricted this loop to 1-D latents.
    """
    return ", ".join(f"{v:.{places}f}"
                     for v in torch.as_tensor(t).detach().reshape(-1).tolist())


def _visited_nodes(tree: Tree) -> list[int]:
    """Node ids the run actually stood on, sorted.

    A round proposes three designs and the oracle selects one. The other two
    are *rejected proposals*: the simulated designer looked at them and said
    no. They sit in the tree because invariant I2 keeps every comparison, not
    because the run ever occupied them.

    Visited means any of:
      * the root — the starting design, selected by construction;
      * a comparison winner — a design the designer chose;
      * any node with children — the run explored onward from it, which is how
        a *resumed* node qualifies. ``resume_set`` deliberately includes
        losers, so a backtrack can land on a previously-rejected design and
        develop it; once that happens the node has been visited on the merits
        and stops being a mere proposal.

    A childless loser matches none of these and is excluded.
    """
    winners = {e.winner for e in tree.edges}
    return sorted(
        nid for nid in tree.nodes
        if tree.node(nid).parent is None            # root
        or nid in winners                           # chosen in a comparison
        or tree.children(nid)                       # explored onward from
    )


def _best_so_far(model: Optional[PairwiseGP], tree: Tree) -> tuple:
    """Argmax posterior mean over all *visited* nodes (fallback: active).

    Restricted to ``_visited_nodes``. Ranging over every node let the incumbent
    land on a design the designer had explicitly rejected — measured at 3 of 14
    rounds on one SFR seed. Two things went wrong with that:

      * the reported incumbent was a design nobody selected, and
        ``simple_regret`` is computed from this value, so a run could be
        credited for a point it turned down;
      * a rejected proposal outranking its own winner contradicts the very
        comparison that rejected it — the posterior is entitled to disagree
        with an observation, but the *incumbent* is a report of what the run
        has, not of what the model wishes it had.

    This is also what the docstring above always claimed ("across ALL visited
    nodes"); the implementation simply did not restrict.
    """
    if model is None:
        return tree.node(tree.active).x
    node_ids = _visited_nodes(tree)
    if not node_ids:                                 # degenerate: root only
        return tree.node(tree.active).x
    xs = torch.stack(
        [torch.tensor(tree.node(nid).x, dtype=torch.float64) for nid in node_ids],
        dim=0,
    )   # (N, d)
    with torch.no_grad():
        means = model.posterior(xs).mean.squeeze(-1)   # (N,)
    return tree.node(node_ids[int(means.argmax())]).x


def _foreign_weight_summary(r: int, tree: Tree, w: np.ndarray) -> str:
    """One-line per-round summary of the weights, foreign (d_topo > 0) then
    lineage (d_topo == 0).

    Foreign edges are the ones the weighting is *supposed* to discount. The
    lineage half is not decoration: this summary used to omit it on the premise
    that those edges "always sit near 1", and that premise was false — the
    spatial term was applied to them too, so the run's own history was being
    silenced whenever the active pointer moved, invisibly, because no column
    here looked at it. Both halves report spread and how many are effectively
    silenced (w < 0.1).
    """
    edges = tree.edges
    d = np.array([tree.d_topo(e) for e in edges])
    foreign = d > 0
    n = int(foreign.sum())
    if n == 0:
        head = f"round={r} weights[foreign]: none yet (no d_topo>0 edges)"
    else:
        wf = w[foreign]
        head = (
            f"round={r} weights[foreign d>0]: n={n} "
            f"min={wf.min():.3g} med={np.median(wf):.3g} max={wf.max():.3g} "
            f"mean={wf.mean():.3g} frac<0.1={float((wf < 0.1).mean()):.2f}"
        )

    lineage = ~foreign
    n_lin = int(lineage.sum())
    if n_lin == 0:
        return f"{head} | weights[lineage d==0]: none"
    wl = w[lineage]
    return (
        f"{head} | weights[lineage d==0]: n={n_lin} "
        f"min={wl.min():.3g} med={np.median(wl):.3g} max={wl.max():.3g} "
        f"mean={wl.mean():.3g} frac<0.1={float((wl < 0.1).mean()):.2f}"
    )


def _weight_dump_table(r: int, tree: Tree, w: np.ndarray, x_B: tuple) -> str:
    """Full per-edge weight table. Verbose — emitted only on jump rounds or
    under --dump-weights. Sorted by weight ascending so the most-discounted
    (most topologically/spatially foreign) edges are at the top."""
    x_B_arr = np.asarray(x_B, dtype=float)
    rows = []
    for i, e in enumerate(tree.edges):
        wx = np.asarray(tree.node(e.winner).x, dtype=float)
        dt = tree.d_topo(e)
        sq = float(np.sum((wx - x_B_arr) ** 2))
        sigma = min(SIGMA_BASE / w[i], SIGMA_MAX)
        rows.append((w[i], i, e.winner, e.loser, dt, sq, sigma))
    rows.sort(key=lambda t: t[0])
    lines = [f"round={r} weight dump ({len(rows)} edges), sorted by w asc:",
             "    w     sigma_e  d_topo   sqdist  winner loser"]
    for wi, i, win, lose, dt, sq, sig in rows:
        lines.append(
            f"  {wi:7.4f} {sig:8.1f} {dt:6d} {sq:8.4f}  {win:5d} {lose:5d}"
        )
    return "\n".join(lines)


def _jump_decision_summary(r: int, tree: Tree, decision: dict) -> str:
    """Log the jump criterion's scores for the chosen target and runner-up.

    Shows the EI (NEI) ladder always — NEI is expected-improvement, so it is
    mean- and variance-aware — and, when KG drove the choice, the KG breakdown
    (win_prob, score_win, score_loss) which is mean-based. Comparing the two
    reveals whether the criterion responds to the posterior mean or is running
    on variance/heuristic alone.
    """
    chosen = decision["chosen_nid"]
    active = decision["active_score"]
    ei_ranked = decision["ei_ranked"]

    def _x(nid):
        return round(float(tree.node(nid).x[0]), 4)

    lines = [
        f"round={r} JUMP  criterion={decision['criterion']}  tau={decision['tau']}  "
        f"active_score(EI)={active:.4g}  target={chosen} (x={_x(chosen)})",
    ]
    for rank, (nid, score) in enumerate(ei_ranked[:2]):
        ratio = float("inf") if active <= 0 else score / active
        role = "chosen  " if nid == chosen else "runner-up"
        lines.append(
            f"    EI  #{rank} {role} node={nid} x={_x(nid)} "
            f"score={score:.4g} ratio_vs_active={ratio:.3g}"
        )
    if decision["kg_results"]:
        for rank, kr in enumerate(decision["kg_results"][:2]):
            role = "chosen  " if kr.node_id == chosen else "runner-up"
            lines.append(
                f"    KG  #{rank} {role} node={kr.node_id} x={_x(kr.node_id)} "
                f"kg={kr.kg_score:.4g} p_win={kr.win_prob:.3f} "
                f"s_win={kr.score_win:.4g} s_loss={kr.score_loss:.4g}"
            )
    return "\n".join(lines)


def _round_phase(
    r: int,
    model: Optional[PairwiseGP],
    policy: Optional[BacktrackPolicy],
) -> str:
    """Phase label for round r, evaluated AFTER should_jump updates the counter.

    "warmup"           r < WARMUP_ROUNDS or model is None
    "committed-warm"   policy.in_warm_phase is True
    "committed-forced" policy.in_forced_phase is True
    "free"             otherwise (exploitation, trigger active)
    """
    if r < WARMUP_ROUNDS or model is None:
        return "warmup"
    if policy is None:
        return "free"
    if policy.in_warm_phase:
        return "committed-warm"
    if policy.in_forced_phase:
        return "committed-forced"
    return "free"


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------

def run_branching_simulation(
    n_rounds:       int,
    bounds:         Tensor,
    true_fn:        Callable[[Tensor], Tensor],
    noise_scale:    float                     = 0.1,
    trust_radius:   float                     = TRUST_RADIUS,
    seed:           Optional[int]             = None,
    policy:         Optional[BacktrackPolicy] = None,
    round_callback: Optional[Callable]        = None,
    bt_grid_n:      int                       = 256,
    weight_fn:      Optional[WeightFunction]  = None,
    dump_weights:   bool                      = False,
    elicitation:    str                       = "pick",
) -> tuple[Tree, list[BranchingRoundRecord]]:
    """Chain designer with optional BacktrackPolicy and extended round records.

    Parameters
    ----------
    n_rounds:
        Total rounds.
    bounds:
        (2, d) tensor [lower, upper].
    true_fn:
        Latent utility function; called by the probit oracle.
    noise_scale:
        Probit noise standard deviation.
    trust_radius:
        Trust-region half-width for acquisition and local warm-up.
    seed:
        Seed for torch, numpy, and the probit generator.
    policy:
        BacktrackPolicy instance.  None is identical to tau=inf.
    round_callback:
        Optional callback with the same signature as run_simulation's:
        callback(r, model, candidates, choice, proposal_center,
                 trust_radius, bounds, tree).
    bt_grid_n:
        Grid density for EI / KG scoring.  Unused when policy=None or tau=inf.
    weight_fn:
        Optional per-edge WeightFunction.  When None (default), the round's GP
        refit uses the stock unit-noise likelihood and this function is
        bit-for-bit identical to before.  When supplied, each refit weights the
        comparison log — sigma_e = SIGMA_BASE / w(e), with w evaluated against
        the current tree and active node — so topologically/spatially distant
        past comparisons are down-weighted.  The weighted model then drives
        candidate proposals and backtrack scoring, so the weights shape the tree
        that gets built.

    Returns
    -------
    (tree, log)  where log[r] is a BranchingRoundRecord for round r.
    """
    # ── Seed ─────────────────────────────────────────────────────────────────
    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

    _make_oracle = (make_probit_ranking_oracle if elicitation == "rank"
                    else make_probit_oracle)
    oracle = _make_oracle(true_fn, noise_scale, rng)
    # sqrt(3/2) in rank mode: one elicitation act produced all three edges,
    # so their joint precision must match the ranking's 2 degrees of freedom.
    _lam = LAMBDA_RANK3 if elicitation == "rank" else 1.0

    # ── Initial tree ─────────────────────────────────────────────────────────
    tree = Tree()
    center = tuple(((bounds[0] + bounds[1]) / 2).tolist())
    tree.add_node(center, None)

    model:           Optional[PairwiseGP]      = None
    # The kernel the weights consult. Always a real one: it starts at the
    # model's prior hyperparameters and is replaced by each successful fit, so
    # round 0 takes the same code path as every other round and ``rho_hat``
    # never sees a None. ``weight_kernel_source`` rides along so a run's
    # provenance is readable from the log rather than inferred from the weights
    # — "prior_bootstrap" and a topology-only ablation are different runs that
    # used to produce identical numbers.
    weight_kernel = prior_bootstrap_kernel(int(bounds.shape[-1]))
    weight_kernel_source = "prior_bootstrap"
    log:             list[BranchingRoundRecord] = []
    proposal_center: Optional[Tensor]          = None

    # Scoring grid — materialised only when the trigger can fire.
    _can_use_policy = policy is not None and not math.isinf(policy.tau)
    bt_grid = (
        torch.linspace(0.0, 1.0, bt_grid_n, dtype=torch.float64).unsqueeze(1)
        if _can_use_policy else None
    )

    for r in range(n_rounds):

        # ── BACKTRACK CHECK ─────────────────────────────────────────────────
        # For tau=inf or policy=None: no EI, no RNG, identical to run_simulation.
        jump_target: Optional[int] = None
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
                eval_grid=bt_grid if (can_fire and policy.kg_m > 0) else None,
            )
            jump_target = policy.should_jump(rs_state)
            if jump_target is not None:
                tree.set_active(jump_target)

        # ── PHASE ───────────────────────────────────────────────────────────
        # Evaluated AFTER should_jump so the updated commitment counter is visible.
        phase = _round_phase(r, model, policy)

        # ── CANDIDATE GENERATION ────────────────────────────────────────────
        if policy is not None and policy.in_warm_phase:
            # Local warm-up: random within the new node's trust region.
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

        if model is not None:
            # Diagnostic only — no number in the run depends on this block.
            # It was written against the 1-D benchmarks and used ``.item()`` on
            # the active design, the trust bounds and the lengthscale, each of
            # which raises the moment d > 1. The SFR latent is 2-D, so this loop
            # could not be run on it at all. Formatted per-dimension instead.
            active_x_dbg = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
            x_B = _fmt_vec(active_x_dbg)
            tr = _local_bounds(active_x_dbg, bounds, trust_radius)
            tr_lb, tr_ub = _fmt_vec(tr[0]), _fmt_vec(tr[1])
            ls = _fmt_vec(model.covar_module.base_kernel.lengthscale.detach())
            print(f"round={r} active_x=[{x_B}] tr_bounds=[{tr_lb}],[{tr_ub}] "
                  f"cands={[[round(v, 4) for v in row] for row in candidates.tolist()]} "
                  f"ls=[{ls}]")

        # ── TREE UPDATE ─────────────────────────────────────────────────────
        parent_id = tree.active
        node_ids  = [
            tree.add_node(tuple(candidates[i].tolist()), parent_id)
            for i in range(3)
        ]

        order     = emit_round(tree, node_ids, candidates, oracle, r,
                           mode=elicitation)
        choice    = order[0]
        winner_id = node_ids[choice]

        # ── GP REFIT ────────────────────────────────────────────────────────
        datapoints, comparisons = _tree_to_model_inputs(tree)
        # Captured before the refit below can advance it: this names the kernel
        # that produced *this* round's weights, not the one the next round will
        # use. Recording it after the update would label every round "lagged"
        # and hide the one round that was not.
        kernel_source_used = weight_kernel_source
        w_vec: Optional[np.ndarray] = None
        if weight_fn is None:
            fitted = _fit_pairwise_gp(datapoints, comparisons, run_seed=seed, round_idx=r)
        else:
            # Weights read tree.d_topo (from tree.active, just set to the winner)
            # and x_B; tree.edges shares its row order with `comparisons`.
            # ``weight_kernel`` is still the *previous* round's fit here — it
            # is reassigned below. That is deliberate: ExpProductWeight reads
            # it for rho_hat under spatial_mode="kernel", and weighting with a
            # fit the weights themselves produced would be circular. On round 0
            # it is the prior bootstrap. Under the default spatial_mode="l1"
            # the weights read no kernel at all, which removes that loop rather
            # than lagging it; the argument is still passed so every arm takes
            # the same code path and the ablation stays runnable.
            w_vec = weight_fn(
                tree.edges, tree.node(tree.active).x, tree, weight_kernel
            )
            sigma = torch.as_tensor(sigma_from_weights(w_vec, lam=_lam), dtype=torch.float64)
            fitted = fit_weighted_pairwise_gp(
                datapoints, comparisons, sigma, run_seed=seed, round_idx=r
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

        # ── WEIGHT + JUMP DIAGNOSTICS ───────────────────────────────────────
        jumped = jump_target is not None
        if w_vec is not None:
            print(_foreign_weight_summary(r, tree, w_vec))
            # Full per-edge dump: verbose, so only on jump rounds (when the
            # weight structure actually drives a decision) or when forced.
            if dump_weights or jumped:
                print(_weight_dump_table(r, tree, w_vec, tree.node(tree.active).x))
        if jumped and policy is not None and policy.last_decision is not None \
                and policy.last_decision.get("round") == r:
            print(_jump_decision_summary(r, tree, policy.last_decision))

        if round_callback is not None and model is not None:
            invoke_round_callback(
                round_callback, r, model, candidates, choice, proposal_center,
                trust_radius, bounds, tree, order=order)

        # ── RECORD ─────────────────────────────────────────────────────────
        log.append(BranchingRoundRecord(
            round=r,
            candidates=candidates.clone(),
            order=order,
            active_x=tree.node(winner_id).x,
            best_so_far_x=_best_so_far(model, tree),
            jumped=(jump_target is not None),
            jump_target=jump_target,
            phase=phase,
            weight_spatial_mode=(
                None if weight_fn is None
                else getattr(weight_fn, "spatial_mode", None)
            ),
            weight_kernel_source=None if weight_fn is None else kernel_source_used,
        ))

    return tree, log
