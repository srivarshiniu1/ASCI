"""Step 3 — full sweep of the dynamically-branching arms on SignFlippedRidge.

Branching is a *decision*, not a script. Every arm runs the identical loop
(``sfr.dynamic_loop.run_dynamic_sfr``) and differs only in two knobs — the
shared ``BacktrackPolicy`` and the per-edge ``weight_fn`` — so the sweep still
isolates the weighting layer, but now on top of branch switches the policy chose
for itself rather than a fork spliced in at a fixed round and a fixed landing
point.

Arms (``tau=inf`` never fires)

    chain              tau=inf     UniformWeight    never branches
    weighted-EI        tau=TAU     ExpProduct       EI trigger + weighting
    weighted-nospatial tau=TAU     ExpProduct*      ABLATION, see below

    * spatial_mode="off"

Why there is no ``branch-EI``
-----------------------------
There used to be a ``branch-EI`` arm — ``tau=TAU`` with ``UniformWeight`` —
meant to be the "branching, no weighting" control, so that ``weighted-EI``
could be read as weighting *on top of* branching. It was removed because it
computed ``chain`` exactly.

Not approximately, and not on the seeds that happened to be drawn: on the
4-seed quick sweep it matched ``chain`` bit-for-bit on final regret in 8 of 8
runs, including the 4 where its trigger fired. Replaying flip=1.0/seed=54,
where it jumped once (node 32 -> node 9 at round 11), every candidate tensor,
every oracle choice, every node coordinate, every comparison and every regret
value was identical to ``chain``'s. The only difference in the entire run was
the parent pointer of the three nodes proposed that round.

The reason is structural, so it holds for every seed rather than these. A jump
reaches the trajectory by exactly one route:

    jump -> tree.active -> parent of new nodes -> tree shape -> d_topo
         -> weights -> sigma_e -> GP fit -> proposals

``UniformWeight`` cuts that chain at ``weights``: sigma_e is sigma_base
whatever the tree looks like. And nothing else reads ``tree.active`` —
``_propose_candidates_global`` takes ``(model, bounds)`` and says so in its own
docstring, while ``_tree_to_model_inputs`` reads node coordinates and
(winner, loser) index pairs, neither of which depends on parent links. So with
uniform weights the GP is a pure function of the proposal/choice sequence,
which is a pure function of the model and the RNG, and the two arms coincide by
induction on the round.

Note this is not a defect in the policy. It selects a target properly — the
EI ratio test scores every resume candidate on an l-inf window and returns a
specific node. The decision is fully formed; it simply has no consumer. The
"where" is computed, recorded in ``jump_target_x``, and discarded.

One channel could in principle separate them and never did: ``_best_so_far``
ranges over ``_visited_nodes``, which *does* read parent links, so a resumed
loser that gains children joins the visited set. On seed 54 node 9 joined
(16 visited vs chain's 15) but ranked 4th by posterior mean, so the argmax was
unchanged. The arms can only differ if a run jumps onto a node that then
becomes the posterior argmax.

Consequences for how this sweep reads:

  * Branching is observable *only* through the weighting. There is no
    "branching alone" effect to decompose out, so the ISOLATION comparison is
    gone too — it was numerically identical to PRIMARY, digit for digit.
  * If ``branch-EI`` is ever wanted back as a real control, the loop has to
    give ``tree.active`` a consumer that does not run through the weights —
    localising proposals during the commitment window is the obvious one.
    Re-adding the arm without that change re-adds a duplicate of ``chain``.

This is the same failure ``weighted-noexempt`` was retired for, in a different
place: an arm whose configuration differs from another's while its output does
not.

Jump target selection is EI-only. Every arm runs ``kg_m=0``, so the trigger's
EI ratio test both fires the jump and picks the target; the shared policy's KG
refinement pass is never entered. The former ``branch-KG`` / ``weighted-KG``
arms and the ``--criterion`` switch are gone — with one criterion there is no
criterion comparison left to configure.

``weighted-nospatial`` is the weighting ablation. It is ``weighted-EI`` with
``spatial_mode="off"``, i.e. ``w = exp(-beta*d_topo)`` with the spatial term
switched out entirely (gamma forced to 0), so the pair isolates what the
spatial modulation contributes over pure topological decay.

``weighted-EI`` runs ``spatial_mode="l1"``: the spatial term is the normalised
L1 distance ``delta = (1/d)*sum|x_e - x_B|`` over the loop's [0,1]^d domain,
which reads the tree and the box and nothing the GP fitted. It replaced the
kernel correlation ``rho_hat``, which closed a loop (weights -> sigma_e -> fit
-> lengthscales -> rho_hat -> weights) that no arm comparison could see past.
``spatial_mode="kernel"`` still runs that form and is available as a further
ablation; no arm here selects it.

It replaces ``weighted-noexempt`` (``lineage_exempt=False``), which ablated
the pre-exemption behaviour that put median lineage weight at 0.019 in a
warm-up round with no foreign edges at all and pinned the GP's outputscale to
its
bound. The exemption was adopted on that diagnostic evidence, not on regret;
this arm supplies the regret. Note it ablates the exemption *and* the
direction predicate together: with the exemption off there is no lineage set
left to key, so it cannot attribute anything to the predicate alone.

Design
------
  20 seeds × {flip=0, flip=1} × arms.  seed = s*17 + 3 (project convention).
  Config: n_rounds=28, warmup=5 (= baseline.WARMUP_ROUNDS, so the trigger is
  live from the first post-warm-up round).

  Proposals are unlocalised: no trust region and no basin clip, so every
  post-warm-up round optimises qNEI over the whole domain. ``trust_radius``
  still appears below because the shared policy scores resume candidates on an
  l-inf window of that half-width — it sizes the *trigger*, not the proposer.

Run
---
  python -m experiments.sfr_sweep                    # 20 seeds
  python -m experiments.sfr_sweep --quick            # 4 seeds × 14 rounds
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import torch

from backtrack.policy import BacktrackPolicy
from baseline import WARMUP_ROUNDS
from bench.sign_flipped_ridge import (
    CENTER_A, CENTER_B, BASIN_W, G, K, RHO, RIDGE_AXIS, SEP,
)
from bench.metrics import simple_regret
from sfr.oracle import BOUNDS, basin_optima, f_star_global, utility
from sfr.dynamic_loop import BT_GRID_PER_AXIS, run_dynamic_sfr
from sfr.scripted_loop import _SPLIT_AXIS, _SPLIT_VALUE
from sfr.tree_plot import plot_all_rounds
from weights import ExpProductWeight, UniformWeight


RESULTS_BASE = Path(__file__).parent.parent / "results" / "sfr"
FLIPS = [0.0, 1.0]
NOISE_SCALE = 0.1

# BacktrackPolicy: a foreign node must beat the max-NEI in the active node's
# scoring window by TAU x before the trigger fires; firing then commits WARM
# random rounds followed by FORCED GP-guided ones, with the trigger suspended
# throughout. The window is sized by ``trust_radius`` and is the only surviving
# use of that constant — proposals are unlocalised.
POLICY_TAU = 2.0
# No cold start on resume. ``warm_rounds`` is specifically the *random*-
# candidate phase — in this loop it draws uniformly over the full domain
# (dynamic_loop.py:301), ignoring both the posterior and the node just landed
# on — which is the right move only if landing there carries no information.
# But the node is being resumed *because* it was explored before, and that
# subtree is still in the tree and still in the GP. Spending rounds re-sampling
# it blind discards exactly the history the resume was justified by.
#
# WARM=0 is therefore load-bearing, not a default: it makes the jump round
# itself GP-guided, so the first proposal after landing is drawn against the
# weighted posterior that already knows the region. The committed window a
# backtrack gets is FORCED — three GP-guided rounds, weights and all, with the
# trigger suspended so a resume gets a fair hearing before it can be undone.
# Raising WARM does not lengthen that window with more informed rounds; it
# prepends blind ones.
POLICY_WARM = 0
POLICY_FORCED = 3

# warmup_rounds is pinned to the shared WARMUP_ROUNDS: BacktrackPolicy gates the
# trigger on that constant, so a shorter loop warm-up would only leave the
# trigger idle for the difference.
FULL = dict(n_rounds=28, warmup_rounds=WARMUP_ROUNDS, trust_radius=0.25)
QUICK = dict(n_rounds=14, warmup_rounds=WARMUP_ROUNDS, trust_radius=0.25)

_COLOURS = {
    "chain": "#888888",
    "weighted-EI": "#c0392b",
    "weighted-nospatial": "#e8927c",  # pale twin of weighted-EI: same arm, ablated
}

# Weight modes an arm can request. The fourth arm field used to be a bool, which
# could only say "weighted or not" — there are three distinct weight functions
# now, so it names one.
#   uniform   UniformWeight: no weighting at all (the chain arm)
#   exempt    ExpProductWeight as shipped: spatial_mode="l1", lineage edges
#             pinned to w = 1
#   nospatial ExpProductWeight with spatial_mode="off": gamma forced to 0, so
#             w = exp(-beta*d_topo) and the spatial term is switched out
#             entirely. This is the ablation.
W_UNIFORM, W_EXEMPT, W_NOSPATIAL = "uniform", "exempt", "nospatial"


def _arms() -> list[tuple[str, float, str]]:
    """(name, tau, weight_mode) per arm, in plot/report order.

    ``weighted-nospatial`` sits immediately after ``weighted-EI`` because it is
    that arm's ablation: identical tau, identical everything except
    ``spatial_mode``. The pair is the comparison; the ordering keeps them
    adjacent in every table and legend.

    It replaces ``weighted-noexempt``, which ablated ``lineage_exempt`` and
    stopped ablating anything when the weight became
    ``exp(-beta*d_topo*(1 - rho_hat**gamma))``: a lineage edge has d_topo = 0,
    so the exponent is zero before the exemption flag is read. Measured on the
    4-seed quick sweep, that arm reproduced ``weighted-EI`` bit-for-bit on all
    8 runs — 1/6 of the runtime spent computing a duplicate under a second name.
    ``spatial_mode="off"`` ablates the term the new composition actually
    introduced, and answers the question this change raises: is the spatial
    modulation earning its keep, or would pure exp(-beta*d_topo) do as well?

    The three arms are now guaranteed to be three. Under the previous
    rho_hat spatial term the two weighted arms could collapse onto each other
    or onto uniform silently — a lengthscale grown large drove rho_hat -> 1 and
    weighted-EI became uniform, a collapsed one drove it -> 0 and weighted-EI
    became weighted-nospatial — so the degeneracy was a function of a fitted
    hyperparameter nobody was watching. delta_L1 is fixed by the tree and the
    box, and test_weight_limits asserts the three weight vectors are pairwise
    distinct for every beta > 0, gamma > 0.

    ``branch-EI`` used to sit between ``chain`` and ``weighted-EI`` and is gone:
    it computed ``chain`` exactly, because with UniformWeight a jump has no path
    to the trajectory at all. That is the same duplicate-arm failure as
    ``weighted-noexempt`` above, arrived at from the other direction — there the
    ablation flag had stopped ablating, here the control had stopped
    controlling. See the module docstring for the trace and for what would have
    to change before it is worth re-adding.

    The ``-EI`` suffix on ``weighted-EI`` is kept for continuity with existing
    results directories, even though EI is now the only criterion and the
    suffix no longer distinguishes anything.
    """
    return [
        ("chain", float("inf"), W_UNIFORM),
        ("weighted-EI", POLICY_TAU, W_EXEMPT),
        ("weighted-nospatial", POLICY_TAU, W_NOSPATIAL),
    ]


def _build(arm, beta: float, gamma: float):
    """Fresh (policy, weight_fn) for one run — BacktrackPolicy is stateful."""
    _, tau, mode = arm
    # kg_m=0 is the policy's EI-only path: the EI ratio test both fires the jump
    # and picks the target, and the KG refinement block is never entered.
    policy = BacktrackPolicy(tau=tau, warm_rounds=POLICY_WARM,
                             forced_rounds=POLICY_FORCED, kg_m=0)
    if mode == W_UNIFORM:
        weight_fn = UniformWeight()
    elif mode == W_EXEMPT:
        weight_fn = ExpProductWeight(beta=beta, gamma=gamma, spatial_mode="l1")
    elif mode == W_NOSPATIAL:
        weight_fn = ExpProductWeight(beta=beta, gamma=gamma,
                                     spatial_mode="off")
    else:
        raise ValueError(f"unknown weight mode {mode!r}")
    return policy, weight_fn


def _primary_weighted_arm(arms) -> Optional[str]:
    """Arm whose per-round GP maps get rendered.

    Pinned to the *shipped* weighting (``W_EXEMPT``), not merely the first
    non-uniform arm: the rendered maps are meant to show what the method does,
    and the ablation would otherwise be able to claim those plots in a run where
    it happened to come first.
    """
    return next((name for name, _, m in arms if m == W_EXEMPT), None)


def _run_one(flip, seed, arm, beta, gamma, cfg, capture_models=False):
    """One arm × one (flip, seed). Returns (final_regret, regret_curve, tree, log)."""
    true_fn = utility(flip)
    f_star = f_star_global(flip)
    policy, weight_fn = _build(arm, beta, gamma)
    tree, log = run_dynamic_sfr(
        cfg["n_rounds"], BOUNDS, true_fn, CENTER_A,
        policy=policy,
        weight_fn=weight_fn,
        warmup_rounds=cfg["warmup_rounds"],
        trust_radius=cfg["trust_radius"],
        noise_scale=NOISE_SCALE,
        seed=seed,
        capture_models=capture_models,
    )
    curve = np.array(
        [simple_regret(rec.best_so_far_x, true_fn, f_star) for rec in log]
    )
    return float(curve[-1]), curve, tree, log


def _weight_provenance(log) -> dict:
    """How this run's weights were configured, read off the round records.

    Constant per run by construction, so it belongs in ``final.csv`` next to the
    arm name rather than in the per-round CSV. Asserted constant rather than
    assumed: if a future loop ever varies the mode mid-run, silently reporting
    the first round's value would be worse than failing here.

    ``n_prior_bootstrap_rounds`` is expected to be exactly 1 — the cold start,
    before any fit exists to lag. It is recorded rather than assumed because a
    second bootstrap round means a GP fit failed somewhere, which is worth
    seeing in the results file rather than discovering by re-deriving it.
    """
    modes = {rec.weight_spatial_mode for rec in log}
    sources = [rec.weight_kernel_source for rec in log]
    if len(modes) > 1:
        raise ValueError(f"weight_spatial_mode varied within one run: {modes}")
    return dict(
        weight_spatial_mode=next(iter(modes)) if modes else None,
        n_prior_bootstrap_rounds=sources.count("prior_bootstrap"),
        n_lagged_rounds=sources.count("lagged"),
    )


def _jump_summary(log) -> dict:
    """Branch-switch behaviour of one run — what the scripted fork used to fix."""
    jumps = [rec for rec in log if rec.jump_target is not None]
    basins = np.array([rec.active_basin for rec in log])
    return dict(
        n_jumps=len(jumps),
        first_jump_round=jumps[0].round if jumps else -1,
        reached_B=int(bool((basins == 1).any())),
        frac_rounds_in_B=float((basins == 1).mean()),
        final_basin=int(basins[-1]),
    )


def _basin_of(x) -> int:
    """0 = A, 1 = B for an arbitrary point — same split the loop uses."""
    return 0 if float(x[_SPLIT_AXIS]) <= _SPLIT_VALUE else 1


# "Within 10%" is read as Euclidean distance in the normalised [0,1]^d loop
# space: 10% of the box side. Distance in x, not a utility percentage — the
# question is whether the search *found the location*, and a utility band would
# conflate "stood on the optimum" with "stood on a plateau of equal height
# somewhere else", which on this latent is a real and different outcome.
#
# The two optima are 0.55 apart (both flips), so at this radius the balls are
# disjoint by a wide margin: no point can be counted a hit on both, and the two
# counts never double-count a round.
HIT_RADIUS = 0.10


@functools.lru_cache(maxsize=None)
def _optima_xy(flip: float) -> tuple[tuple, tuple]:
    """(x_optA, x_optB) for a flip. Cached — basin_optima sweeps a 401² grid.

    Both entries are *global* optima, not one global and one local: the latent
    holds the two basin peaks at equal height by construction (see the
    sign_flipped_ridge docstring), which is precisely why final regret cannot
    tell an arm that found A from one that found B.
    """
    bo = basin_optima(flip)
    return (tuple(float(v) for v in bo[0][0]),
            tuple(float(v) for v in bo[1][0]))


def _hit_flags(flip, x) -> tuple[float, float, int, int]:
    """(dist to optA, dist to optB, hit_A, hit_B) for one selected point."""
    xa, xb = _optima_xy(float(flip))
    xv = np.asarray(x, dtype=float)
    da = float(np.linalg.norm(xv - np.asarray(xa)))
    db = float(np.linalg.norm(xv - np.asarray(xb)))
    return da, db, int(da <= HIT_RADIUS), int(db <= HIT_RADIUS)


def _hit_summary(log, flip, warmup_rounds: int) -> dict:
    """How often the *selected* point landed near a global optimum, and when.

    A hit is "within HIT_RADIUS of EITHER maximum" — the two are alternatives,
    not a conjunction. ``n_hits`` and ``first_hit_round`` are the headline
    numbers; the per-optimum split below them is a breakdown of the same
    events, not a stricter test. Since the optima are 0.55 apart and the radius
    is 0.10, the two sub-counts are disjoint and sum to ``n_hits`` exactly.

    Counts the round's winner — the point the oracle actually chose — not the
    proposals it beat and not the model's incumbent belief. A hit is therefore
    a place the search demonstrably stood, which is the quantity final regret
    cannot report: regret reads one endpoint, this reads occupancy over the
    whole run.

    Warm-up rounds are excluded. Their candidates are drawn globally at random
    over the whole box, so a warm-up hit measures the draw, not the method —
    including it would credit every arm equally for the same 5 rounds and
    dilute exactly the contrast the sweep is trying to see. ``n_scored_rounds``
    records how many rounds survived that exclusion so the counts are readable
    as a rate without re-deriving the denominator.
    """
    post = [rec for rec in log if rec.round >= warmup_rounds]
    hits_a = [rec.round for rec in post if _hit_flags(flip, rec.active_x)[2]]
    hits_b = [rec.round for rec in post if _hit_flags(flip, rec.active_x)[3]]
    both = sorted(hits_a + hits_b)
    return dict(
        n_scored_rounds=len(post),
        # Headline: hits on EITHER maximum, and the round of the first one
        # (-1 = never). hit_rounds lists every hitting round, so "which round"
        # is answerable per run without reopening the trajectory.
        n_hits=len(both),
        first_hit_round=both[0] if both else -1,
        hit_rounds=";".join(str(r) for r in both),
        # Breakdown of those same hits by which maximum was reached. Disjoint,
        # and n_hits_optA + n_hits_optB == n_hits.
        n_hits_optA=len(hits_a),
        n_hits_optB=len(hits_b),
        first_hit_optA_round=hits_a[0] if hits_a else -1,
        first_hit_optB_round=hits_b[0] if hits_b else -1,
        # Distinct maxima reached at any point in the run (1 or 2, 0 if none).
        # Not a stricter hit criterion — a run-level count of which balls were
        # ever entered, on separate rounds.
        n_distinct_optima_reached=int(bool(hits_a)) + int(bool(hits_b)),
    )


def _jump_rows(flip, seed, arm_name, log) -> list[dict]:
    """One row per jump — where it went, not just how many there were.

    ``final.csv`` is one row per *run* and can only hold counts, so the geometry
    of a jump had nowhere to live: the tree is dropped when the run returns, and
    the target is drawn from ``resume_set``, which is mostly losers — nodes
    whose x never appears as any round's ``active_x``. A run with n_jumps=4 and
    reached_B=1 says the trigger fired and B was visited at some point; it does
    not say whether any *jump* crossed the split or whether all four resumed
    inside A. These rows answer that.

    ``jump_dist`` is the Euclidean move in the unit box, i.e. how far the
    pointer teleported. It is no longer comparable against ``trust_radius`` as a
    movement scale — proposals are unlocalised, so nothing bounds how far a
    round travels without a jump either. Read it against the basin geometry
    (``crossed_split`` beside it) instead.
    """
    rows = []
    for rec in log:
        if rec.jump_target is None:
            continue
        js = rec.jump_scores or {}
        fx = np.asarray(rec.jump_from_x, dtype=float)
        tx = np.asarray(rec.jump_target_x, dtype=float)
        row = dict(flip=flip, seed=seed, arm=arm_name, round=rec.round,
                   criterion=rec.jump_criterion,
                   jump_from=rec.jump_from, jump_target=rec.jump_target)
        row.update({f"from_x{i}": v for i, v in enumerate(fx)})
        row.update({f"target_x{i}": v for i, v in enumerate(tx)})
        row.update(
            from_basin=_basin_of(fx),
            target_basin=_basin_of(tx),
            crossed_split=int(_basin_of(fx) != _basin_of(tx)),
            jump_dist=float(np.linalg.norm(tx - fx)),
            active_score=js.get("active_score"),
            target_ei=js.get("target_ei"),
            runner_up_ei=js.get("runner_up_ei"),
            ei_top_nid=js.get("ei_top_nid"),
            n_candidates=js.get("n_candidates"),
        )
        rows.append(row)
    return rows


# Written even when no arm ever jumps, so a downstream read of jumps.csv fails
# on an empty frame rather than a missing file — "the trigger never fired" and
# "the sweep died before writing" are different outcomes and should not present
# identically. Dimension-dependent columns are filled in from the bounds.
_JUMP_COLS_HEAD = ["flip", "seed", "arm", "round", "criterion",
                   "jump_from", "jump_target"]
_JUMP_COLS_TAIL = ["from_basin", "target_basin", "crossed_split", "jump_dist",
                   "active_score", "target_ei", "runner_up_ei", "ei_top_nid",
                   "n_candidates"]


def _jump_csv(jump_rows, out_dir) -> None:
    d = int(BOUNDS.shape[-1])
    cols = (_JUMP_COLS_HEAD
            + [f"from_x{i}" for i in range(d)]
            + [f"target_x{i}" for i in range(d)]
            + _JUMP_COLS_TAIL)
    df = pd.DataFrame(jump_rows, columns=cols)
    df.to_csv(out_dir / "jumps.csv", index=False)
    print(f"\nWrote {len(df)} jump rows -> {out_dir / 'jumps.csv'}")


def _traj_rows(flip, seed, arm_name, log, warmup_rounds: int) -> list[dict]:
    """One row per round per run — the whole trajectory in x, every arm.

    ``jumps.csv`` only has rows for arms that jump, so ``chain`` (tau=inf,
    never fires) appears nowhere in it and the unweighted arms appear only on
    their jump rounds. That makes the two un-comparable: you cannot ask "did
    the weighted arm sit closer to the B optimum than chain did" from a file
    that omits chain entirely. This one is unconditional.

    ``active_x`` is the round's winner — where the search actually is — and
    ``best_x`` the incumbent (posterior argmax over visited nodes), which is
    what ``final_regret`` is computed from. They differ, and which one you want
    depends on the question, so both are here. Jump columns are repeated on the
    rounds where a jump fired so a single read of this file shows the move in
    the context of the path around it.
    """
    rows = []
    for rec in log:
        row = dict(flip=flip, seed=seed, arm=arm_name, round=rec.round,
                   phase=rec.phase, basin=rec.active_basin,
                   winner_id=rec.winner_id)
        row.update({f"active_x{i}": float(v) for i, v in enumerate(rec.active_x)})
        # None until the first successful fit — there is no incumbent before a
        # model exists to rank the nodes.
        best = rec.best_so_far_x
        row.update({f"best_x{i}": (None if best is None else float(best[i]))
                    for i in range(len(rec.active_x))})
        # Proximity of the selected point to each global optimum. hit_* are
        # forced to 0 during warm-up so that summing the column reproduces the
        # counts in final.csv exactly — the distances are still recorded there,
        # so a warm-up hit remains visible if you want it, it just does not
        # score. in_warmup is the switch to filter on.
        da, db, ha, hb = _hit_flags(flip, rec.active_x)
        in_warmup = int(rec.round < warmup_rounds)
        row.update(in_warmup=in_warmup,
                   dist_optA=da, dist_optB=db,
                   # hit = within HIT_RADIUS of *either* maximum. This is the
                   # column to filter on for "which rounds reached an optimum";
                   # the two per-optimum flags beside it are its breakdown.
                   hit=0 if in_warmup else int(ha or hb),
                   hit_optA=0 if in_warmup else ha,
                   hit_optB=0 if in_warmup else hb)
        row.update(jumped=int(rec.jump_target is not None),
                   jump_criterion=rec.jump_criterion,
                   jump_from=rec.jump_from, jump_target=rec.jump_target)
        row.update({f"jump_target_x{i}": (None if rec.jump_target_x is None
                                          else float(rec.jump_target_x[i]))
                    for i in range(len(rec.active_x))})
        rows.append(row)
    return rows


_TRAJ_COLS_HEAD = ["flip", "seed", "arm", "round", "phase", "basin", "winner_id"]
_TRAJ_COLS_TAIL = ["in_warmup", "dist_optA", "dist_optB",
                   "hit", "hit_optA", "hit_optB",
                   "jumped", "jump_criterion", "jump_from", "jump_target"]


def _traj_csv(traj_rows, out_dir) -> None:
    d = int(BOUNDS.shape[-1])
    cols = (_TRAJ_COLS_HEAD
            + [f"active_x{i}" for i in range(d)]
            + [f"best_x{i}" for i in range(d)]
            + _TRAJ_COLS_TAIL
            + [f"jump_target_x{i}" for i in range(d)])
    df = pd.DataFrame(traj_rows, columns=cols)
    df.to_csv(out_dir / "trajectory.csv", index=False)
    print(f"Wrote {len(df)} trajectory rows -> {out_dir / 'trajectory.csv'}")


def _print_optimum_hits(df, arm_names, n_seeds, warmup_rounds) -> None:
    """Selected-point hits within HIT_RADIUS of *either* maximum.

    The left block is the metric: total hits, hits per run, how many seeds ever
    hit, and when the first one landed. The right block splits those same hits
    by maximum — kept because on this latent both peaks are global and equal,
    so "found A ten times, never found B" and "found each five times" are
    different behaviours that the pooled count alone cannot separate.
    """
    print(f"\n{'='*66}\nSelected-point hits within {HIT_RADIUS:.2f} of EITHER "
          f"global maximum\n(warm-up rounds 0-{warmup_rounds - 1} excluded; "
          f"n={n_seeds} seeds per flip)\n{'='*66}")
    for flip in FLIPS:
        xa, xb = _optima_xy(float(flip))
        print(f"\nflip = {flip}   optA={[round(v, 3) for v in xa]}   "
              f"optB={[round(v, 3) for v in xb]}")
        print(f"  {'arm':18s} {'hits':>6s} {'hits/run':>9s} {'seeds hit':>11s} "
              f"{'med 1st':>8s} {'earliest':>9s}  |  {'A':>5s} {'B':>5s}")
        for arm in arm_names:
            sub = df[(df.flip == flip) & (df.arm == arm)]
            got = sub[sub.first_hit_round >= 0]
            med = np.median(got.first_hit_round) if len(got) else float("nan")
            med_s = "-" if np.isnan(med) else f"{med:.1f}"
            first_s = f"{int(got.first_hit_round.min())}" if len(got) else "-"
            print(f"  {arm:18s} {int(sub.n_hits.sum()):>6d} "
                  f"{sub.n_hits.mean():>9.2f} "
                  f"{len(got):>6d}/{n_seeds:<4d} {med_s:>8s} {first_s:>9s}  |  "
                  f"{int(sub.n_hits_optA.sum()):>5d} "
                  f"{int(sub.n_hits_optB.sum()):>5d}")


def _print_jump_geometry(jump_df, arm_names) -> None:
    """Where the jumps landed, per arm — the table jumps.csv exists to support."""
    print(f"\n{'='*66}\nJump geometry  (one row per jump, not per run)\n{'='*66}")
    if jump_df.empty:
        print("  no jumps fired in this sweep")
        return
    for flip in FLIPS:
        print(f"\nflip = {flip}")
        print(f"  {'arm':14s} {'n_jumps':>8s} {'crossed A<->B':>14s} "
              f"{'into B':>8s} {'median dist':>12s}")
        for arm in arm_names:
            sub = jump_df[(jump_df.flip == flip) & (jump_df.arm == arm)]
            if sub.empty:
                print(f"  {arm:14s} {0:>8d} {'-':>14s} {'-':>8s} {'-':>12s}")
                continue
            print(f"  {arm:14s} {len(sub):>8d} "
                  f"{int(sub.crossed_split.sum()):>8d}/{len(sub):<5d} "
                  f"{int((sub.target_basin == 1).sum()):>8d} "
                  f"{sub.jump_dist.median():>12.3f}")


def _print_hyperparams(cfg, seeds, arms, beta, gamma, out_dir) -> None:
    """Dump every knob that determines a run — loop, policy, weights, latent."""
    print("=" * 66)
    print("HYPERPARAMETERS")
    print("=" * 66)
    print("\n[loop]")
    for k in ("n_rounds", "warmup_rounds", "trust_radius"):
        print(f"  {k:16s} = {cfg[k]}")
    print(f"  {'noise_scale':16s} = {NOISE_SCALE}")
    print(f"  {'n_seeds':16s} = {len(seeds)}")
    print(f"  {'seeds':16s} = {seeds}")
    print(f"  {'flips':16s} = {FLIPS}")
    print(f"  {'bounds':16s} = [{BOUNDS[0].tolist()}, {BOUNDS[1].tolist()}]")
    print(f"  {'root':16s} = {CENTER_A.tolist()}  (basin A centre)")

    print("\n[branching]  BacktrackPolicy — max_n score(n) > tau * score(active)")
    print(f"  {'tau':16s} = {POLICY_TAU}")
    print(f"  {'warm_rounds':16s} = {POLICY_WARM}")
    print(f"  {'forced_rounds':16s} = {POLICY_FORCED}")
    print(f"  {'kg_m':16s} = 0  (EI-only; KG refinement never runs)")
    print(f"  {'bt_grid_per_axis':16s} = {BT_GRID_PER_AXIS}")

    _WEIGHT_DESC = {
        W_UNIFORM:  "Uniform    (no weighting)",
        W_EXEMPT:   "ExpProduct (spatial_mode='l1', lineage_exempt=True)",
        W_NOSPATIAL: "ExpProduct (spatial_mode='off')    <- ABLATION",
    }
    print("\n[arms]")
    for name, tau, mode in arms:
        tau_s = "inf" if np.isinf(tau) else f"{tau}"
        print(f"  {name:18s} tau={tau_s:5s} weight={_WEIGHT_DESC[mode]}")

    # delta is the normalised L1 distance from the edge's winner to x_B,
    # (1/d)*sum|x_e - x_B| over the [0,1]^d loop domain, so it is in [0,1] and
    # needs no scale parameter. gamma is the exponent on it: raising gamma
    # shrinks delta**gamma for delta < 1 and softens the weighting toward w = 1.
    # A gamma tuned under either earlier form -- (1 - rho_hat**gamma) or
    # (1 - rho_hat)**gamma -- does NOT carry over: delta and (1 - rho_hat) are
    # different quantities on different scales. Refit before reading anything
    # into a gamma inherited from an older sweep.
    print("\n[weights]  ExpProductWeight  "
          "w = exp(-beta*d_topo*delta**gamma),  "
          "delta = (1/d)*sum|x_e - x_B| in [0,1]")
    print(f"  {'beta':16s} = {beta}")
    print(f"  {'gamma':16s} = {gamma}   (exponent on delta; "
          f"0 = topology-only, larger = softer)")
    print(f"  {'spatial_mode':16s} = l1   "
          f"(exogenous; 'kernel' is the retained rho_hat ablation)")

    print("\n" + "=" * 66)
    print("CHANGES IN THIS SWEEP  (vs. results/sfr/sweep_direction_predicate)")
    print("=" * 66)
    print("""
1. No cold start on resume.  warm_rounds 3 -> 0; forced_rounds unchanged at 3.
   The warm phase drew random candidates rather than GP-guided ones,
   which is right only if landing there carries no information — but
   the node is resumed *because* it was explored before, and that subtree is
   still in the tree and still in the GP.  The jump round is now itself
   GP-guided, so the first proposal after landing is drawn against a posterior
   that already knows the region.  Phase "committed-warm" no longer occurs.

2. d_topo is now a fork count against the active path, not a branch-point
   distance.  d_topo(e) = 0 iff is_lineage_edge(e), by construction.

   The old metric counted branch points interior to the path from the active
   node to lca(winner, loser).  That reads 0 for a whole abandoned subtree on a
   jump round: on resuming node n the run adds child c, but is_branch_point(n)
   needs two children that are each themselves explored and c is childless for
   that whole round, so n is not yet a fork.  The metric and the exemption
   predicate therefore disagreed exactly where it cost the most, which is why
   the predicate had to be maintained as a separate code path at all.

   d_topo now asks how many times you must choose among siblings to walk from
   the path root->B down to the edge.  That is 1 from the moment the pointer
   moves, so a just-abandoned subtree is foreign immediately and stays worth
   the same amount as the new branch grows — where before its weight stepped
   0 -> 1 fork a round later for no reason the tree could point at.

   The predicate moved with it: is_lineage_edge(e) is now "winner OR loser is
   on path(root, B)", per endpoint rather than per anchor.  Two consequences.
   A sibling pair compared off the path (S > T with the pointer on their
   sibling R) anchors on the path but was never on it — now foreign.  And
   after backtracking onto a rejected node R, the edge S > R has only its
   loser on the path — still lineage, w = 1.0, which is what keeps the "climb
   out of a known-deficient point" prior at full strength.

3. The weight composition is coupled, not a product, and its spatial term is
   exogenous.
       older: w = exp(-beta*d_topo) * g_spatial
       old:   w = exp(-beta*d_topo*(1 - rho_hat)**gamma)
       new:   w = exp(-beta*d_topo*delta**gamma),  delta = (1/d)*sum|x_e - x_B|
   The coupling is unchanged: the spatial term does not discount on its own
   account, it modulates what the topological distance costs.  An edge sitting
   where the frontier sits pays nothing for its fork; one at the opposite
   corner of the box pays the full exp(-beta*d_topo).

   What changed is where the spatial term comes from.  rho_hat was the fitted
   GP's own correlation, which closed a loop: weights -> sigma_e -> fit ->
   lengthscales -> rho_hat -> weights.  Every round's weights were a function
   of a posterior those weights had helped produce, and lagging the model by a
   round narrows that loop without opening it -- so no regret difference
   between arms could be attributed to the weighting rather than to the
   feedback.  delta reads the tree's recorded designs and the declared box and
   nothing else, so the arrow points one way and the causal claim is arguable.

   delta is in [0,1] because the loop domain is normalised [0,1]^d and the sum
   is divided by d, which is what removes the need for a scale parameter --
   there is no ell_trust, no radius, no bandwidth, and gamma alone shapes the
   discount.  Weighting the per-dimension terms by inverse lengthscales would
   put the circularity straight back and unbound delta besides; weights.py
   raises on delta > 1 rather than clamping, because delta**gamma > 1
   amplifies the penalty past exp(-beta*d_topo) silently.

   rho_hat is retained verbatim as spatial_mode="kernel" -- the ablation that
   records the alternative as evaluated.  It is the only mode that reads a
   model at all.

   ANY GAMMA FROM AN EARLIER SWEEP IS INVALID.  delta and (1 - rho_hat) are
   different quantities on different scales; a gamma fitted against one says
   nothing about the other.  Refit rather than reuse.

4. Arm swap: weighted-noexempt -> weighted-nospatial.
   lineage_exempt=False stopped ablating anything under the coupled form: a
   lineage edge has d_topo = 0, so the exponent is zero before the flag is
   read.  Measured on the 4-seed quick sweep, weighted-noexempt reproduced
   weighted-EI bit-for-bit on all 8 runs.  spatial_mode="off" ablates the term
   this change actually introduced — it forces gamma = 0, leaving
   w = exp(-beta*d_topo) — so the pair answers whether the spatial modulation
   earns its keep.  An exemption ablation for this weight would have to ablate
   the metric, which is a different experiment.

   That duplication cannot recur silently now.  The three arms were only
   distinct as long as rho_hat stayed off its own limits: rho_hat -> 1 collapsed
   weighted-EI onto uniform and rho_hat -> 0 collapsed it onto
   weighted-nospatial, both driven by a fitted lengthscale nobody was watching.
   delta is fixed by the tree and the box, and test_weight_limits asserts the
   three weight vectors are pairwise distinct for every beta > 0, gamma > 0.

   Aligned to the same predicate, so their "lineage" columns agree with the
   weights: fit_weights.edge_stratum, scripted_loop._round_diagnostics.

4b. Arm removed: branch-EI.
   It was the "branching, no weighting" control, and it computed chain
   exactly — bit-for-bit on final regret in 8 of 8 quick-sweep runs, including
   the 4 where its trigger fired.  Replaying flip=1.0/seed=54 (one jump, node
   32 -> node 9 at round 11): identical candidates, identical oracle choices,
   identical node coordinates, identical comparisons, identical regret curve.
   The sole difference in the whole run was the parent pointer of the three
   nodes proposed that round.

   Structural, so it held for every seed and not just these.  A jump reaches
   the trajectory only via tree.active -> parent -> tree shape -> d_topo ->
   weights -> sigma_e -> fit -> proposals, and UniformWeight cuts that at
   "weights".  Nothing else consults tree.active: _propose_candidates_global
   takes (model, bounds), and _tree_to_model_inputs reads coordinates and
   (winner, loser) pairs, neither of which depends on parent links.

   The policy was not at fault — it picks a specific target through the EI
   ratio test, and that decision was simply never consumed.

   Consequence: branching is observable only through the weighting, so the
   ISOLATION comparison (weighted-* vs its branch-* twin) is gone as well.  It
   printed the same Wilcoxon as PRIMARY digit for digit and implied a
   decomposition into "branching" and "weighting" that this loop cannot
   support.  Re-adding the arm requires first giving tree.active a consumer
   outside the weights — localising proposals during the commitment window is
   the obvious candidate.

5. Proposals are unlocalised.  Both the trust region and the basin clip are
   gone from the proposal path: every post-warm-up round optimises qNEI over
   the full domain.  Previously a round drew from an l2 ball of radius
   trust_radius around the active node, intersected with the active node's half
   of the x0 = 0.5 split.

   trust_radius survives as a *scoring* parameter only.  The shared policy
   scores each resume candidate on the max NEI within an l-inf window of that
   half-width, which is what makes a node's score node-specific and is the
   whole content of the tau ratio test.  It no longer says anything about how
   far a proposal may move, so it should not be read as a locality knob.

   Consequence for reading the outputs: the policy jump is no longer the only
   way the run changes basin, since a proposal can now cross x0 = 0.5 on its
   own.  "crossed_split" in jumps.csv answers whether a *jump* crossed;
   per-round active_basin answers whether the *run* did.  They can disagree.

6. Jump target selection is EI-only.  The KG arms (branch-KG, weighted-KG),
   the KG_M constant and the --criterion switch are removed, and the loop
   passes eval_grid=None so the shared policy's KG refinement cannot run at
   all.  jumps.csv loses target_kg / target_win_prob / kg_overrode, and
   final.csv loses n_kg_jumps / n_kg_override.  The "-EI" suffix is kept on the
   branching arm names for continuity with existing results directories even
   though it no longer distinguishes anything.
""")
    print("=" * 66, flush=True)

    print("\n[SFR latent]  (benchmark defaults, only flip is swept)")
    for name, val in (("sep", SEP), ("basin_w", BASIN_W), ("rho", RHO),
                      ("k", K), ("g", G), ("ridge_axis", RIDGE_AXIS),
                      ("split_axis", _SPLIT_AXIS), ("split_value", _SPLIT_VALUE),
                      ("center_A", CENTER_A.tolist()), ("center_B", CENTER_B.tolist())):
        print(f"  {name:16s} = {val}")
    print(f"\n[output]  out_dir = {out_dir}")
    print("=" * 66, flush=True)


def _basin_label(b) -> str:
    """0/1 -> A/B for the diagnostic table; '-' when the round has no model."""
    return "-" if b is None else ("A" if b == 0 else "B")


def _print_round_diagnostics(flip, seed, arm_name, log) -> None:
    """Per-round debug table for one captured (flip, seed) run."""
    print(f"    --- per-round diagnostics  flip={flip} seed={seed} "
          f"({arm_name} arm) ---", flush=True)
    # Columns are appended, never reordered: the wl_*/sil_l/sig_med_l group
    # trails the pre-existing ones, and n_eff/argmax trail those, so older
    # saved logs stay diffable against newer ones.
    #
    #   n_eff   Kish effective sample size of the weighted edge set: how many
    #           unweighted comparisons this fit is worth. Watch it across a
    #           jump — the medians beside it can look unremarkable while this
    #           collapses, because a median describes typical edges and this
    #           describes surviving evidence.
    #   %kept   n_eff as a fraction of the edge count, since n_eff drifts up
    #           on its own as the log grows.
    #   pk_gap  distance from the posterior's peak to the nearest true basin
    #           optimum, and pk_b the basin that peak falls in. This is what
    #           steers the acquisition; a run can track the truth well in rank
    #           terms and still peak somewhere useless.
    hdr = (f"    {'r':>2}  {'phase':16s} {'bas':3s} {'jump':>12s} "
           f"{'edges':>5} {'forgn':>5} {'dmax':>4} "
           f"{'wf_min':>7} {'wf_med':>7} {'wf_max':>7} {'sil':>3} "
           f"{'sig_med':>8} {'ls':>18} {'os':>7} {'fit':>3} "
           f"{'lin':>5} {'wl_min':>7} {'wl_med':>7} {'wl_max':>7} "
           f"{'sil_l':>5} {'sig_med_l':>9} "
           f"{'n_eff':>6} {'%kept':>6} {'pk_gap':>7} {'pk_b':>4}")
    print(hdr)
    for rec in log:
        d = rec.diagnostics or {}
        ls = d.get("lengthscale")
        ls_s = "[" + ",".join(f"{v:.2f}" for v in ls) + "]" if ls else "-"
        os = d.get("outputscale")
        os_s = f"{os:.2f}" if os is not None else "-"
        jump_s = ("-" if rec.jump_target is None
                  else f"{rec.jump_criterion}:{rec.jump_from}->{rec.jump_target}")
        print(f"    {rec.round:>2}  {rec.phase:16s} "
              f"{'A' if rec.active_basin == 0 else 'B':3s} "
              f"{jump_s:>12s} "
              f"{d.get('n_edges', 0):>5} {d.get('n_foreign', 0):>5} "
              f"{d.get('d_topo_max', 0):>4} "
              f"{d.get('w_foreign_min', float('nan')):>7.3f} "
              f"{d.get('w_foreign_median', float('nan')):>7.3f} "
              f"{d.get('w_foreign_max', float('nan')):>7.3f} "
              f"{d.get('n_silenced', 0):>3} "
              f"{d.get('sigma_median', float('nan')):>8.3f} "
              f"{ls_s:>18} {os_s:>7} {str(d.get('fit_ok', '-')):>3} "
              f"{d.get('n_lineage', 0):>5} "
              f"{d.get('w_lineage_min', float('nan')):>7.3f} "
              f"{d.get('w_lineage_median', float('nan')):>7.3f} "
              f"{d.get('w_lineage_max', float('nan')):>7.3f} "
              f"{d.get('n_silenced_lineage', 0):>5} "
              f"{d.get('sigma_median_lineage', float('nan')):>9.3f} "
              f"{d.get('n_eff', float('nan')):>6.1f} "
              f"{100 * d.get('n_eff_frac', float('nan')):>5.0f}% "
              f"{d.get('post_argmax_gap', float('nan')):>7.3f} "
              f"{_basin_label(d.get('post_argmax_basin')):>4}")

    for rec in log:
        if rec.jump_scores is None:
            continue
        js = rec.jump_scores
        target_ei = js.get("target_ei")
        xs = lambda x: "[" + ",".join(f"{v:.3f}" for v in x) + "]"
        line = (f"    round={rec.round:>2} JUMP criterion={js['criterion']} "
                f"{xs(rec.jump_from_x)}({_basin_label(_basin_of(rec.jump_from_x))})"
                f"->{xs(rec.jump_target_x)}"
                f"({_basin_label(_basin_of(rec.jump_target_x))}) "
                f"active_score={js['active_score']:.4g} "
                f"target_ei={'-' if target_ei is None else f'{target_ei:.4g}'}")
        if js.get("runner_up_ei") is not None:
            line += f" runner_up_ei={js['runner_up_ei']:.4g}"
        line += f" candidates={js['n_candidates']}"
        print(line)
    print(flush=True)


def main(n_seeds: int, cfg: dict, beta: float, gamma: float,
         out_dir: Path, make_plots: bool = True) -> None:
    seeds = [s * 17 + 3 for s in range(n_seeds)]
    arms = _arms()
    arm_names = [a[0] for a in arms]
    capture_arm = _primary_weighted_arm(arms)

    out_dir.mkdir(parents=True, exist_ok=True)
    _print_hyperparams(cfg, seeds, arms, beta, gamma, out_dir)

    # final_regret[flip][arm] -> (n_seeds,) ; curves/basins[flip][arm] -> (n_seeds, R)
    final_regret = {f: {a: np.zeros(n_seeds) for a in arm_names} for f in FLIPS}
    curves = {f: {a: np.zeros((n_seeds, cfg["n_rounds"])) for a in arm_names}
              for f in FLIPS}
    basins = {f: {a: np.zeros((n_seeds, cfg["n_rounds"])) for a in arm_names}
              for f in FLIPS}
    rows: list[dict] = []
    jump_rows: list[dict] = []
    traj_rows: list[dict] = []

    for flip in FLIPS:
        print(f"\n{'='*66}\nflip = {flip}\n{'='*66}", flush=True)
        for s, seed in enumerate(seeds):
            print(f"  seed {s+1:02d}/{n_seeds} (seed={seed})", flush=True)
            for arm in arms:
                name = arm[0]
                # Capture per-round models only for the primary weighted arm —
                # the one we render + diagnose. Dropped right after this run so
                # memory stays bounded to a single (flip, seed)'s GP snapshots.
                capture = name == capture_arm
                t0 = time.perf_counter()
                fr, curve, tree, log = _run_one(
                    flip, seed, arm, beta, gamma, cfg, capture_models=capture
                )
                dt = time.perf_counter() - t0
                final_regret[flip][name][s] = fr
                curves[flip][name][s] = curve
                basins[flip][name][s] = [rec.active_basin for rec in log]
                js = _jump_summary(log)
                rows.append(dict(flip=flip, seed=seed, arm=name, final_regret=fr,
                                 runtime_s=dt, **js,
                                 **_hit_summary(log, flip, cfg["warmup_rounds"]),
                                 **_weight_provenance(log)))
                # Every arm, not just the captured one: the jump rows are the
                # per-jump record for the whole sweep and cost nothing to keep.
                jump_rows.extend(_jump_rows(flip, seed, name, log))
                traj_rows.extend(
                    _traj_rows(flip, seed, name, log, cfg["warmup_rounds"]))
                print(f"      {name:12s} regret={fr:.4f}  jumps={js['n_jumps']}"
                      f"  first@{js['first_jump_round']}"
                      f"  reachedB={js['reached_B']}  t={dt:.1f}s", flush=True)

                if capture:
                    # Diagnostics are printed either way — they are the reason
                    # capture_models is on, and they cost nothing to emit. Only
                    # the rendering is skipped under --no-plots, so a re-run for
                    # new CSV columns does not redraw n_rounds x n_seeds x
                    # n_flips PNGs that would come out identical.
                    _print_round_diagnostics(flip, seed, name, log)
                    if make_plots:
                        seed_dir = (out_dir / "rounds" / name
                                    / f"flip{int(flip)}" / f"seed_{seed:04d}")
                        plot_all_rounds(tree, log, flip, seed_dir, arm=name)
                        print(f"      wrote {cfg['n_rounds']} round plots -> "
                              f"{seed_dir}/", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "final.csv", index=False)

    _curve_csv(curves, arm_names, cfg["n_rounds"], n_seeds, out_dir)
    _jump_csv(jump_rows, out_dir)
    _traj_csv(traj_rows, out_dir)
    _print_branch_stats(df, arm_names, n_seeds)
    _print_jump_geometry(pd.DataFrame(jump_rows), arm_names)
    _print_optimum_hits(df, arm_names, n_seeds, cfg["warmup_rounds"])
    _print_stats(final_regret, arm_names, n_seeds)
    if make_plots:
        _plot(curves, basins, final_regret, arm_names, cfg, n_seeds, beta, gamma,
              out_dir)
    else:
        print("\n[--no-plots] skipped sfr_sweep.png and the per-round renders; "
              "any existing ones are left untouched.")
    print(f"\nSaved CSVs in {out_dir}/")


def _curve_csv(curves, arm_names, n_rounds, n_seeds, out_dir) -> None:
    rows = []
    for flip in FLIPS:
        for arm in arm_names:
            mat = curves[flip][arm]
            mu = mat.mean(0)
            se = mat.std(0) / np.sqrt(n_seeds)
            for r in range(n_rounds):
                rows.append(dict(flip=flip, arm=arm, round=r,
                                 mean_regret=mu[r], se_regret=se[r]))
    pd.DataFrame(rows).to_csv(out_dir / "regret.csv", index=False)


def _paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired Wilcoxon of (a − b). Negative median => a has lower regret."""
    diff = a - b
    n_better = int((diff < 0).sum())      # a strictly better
    n_worse = int((diff > 0).sum())
    if np.allclose(diff, 0):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
        except ValueError:
            p = 1.0
    return dict(median_diff=float(np.median(diff)), n_better=n_better,
                n_worse=n_worse, p=p)


def _print_branch_stats(df, arm_names, n_seeds) -> None:
    """Did the trigger fire, when, and did it find the other basin?"""
    print(f"\n{'='*66}\nBranch behaviour  (n={n_seeds} seeds per flip)\n{'='*66}")
    for flip in FLIPS:
        print(f"\nflip = {flip}")
        print(f"  {'arm':14s} {'jumps/seed':>11s} {'seeds jumped':>13s} "
              f"{'median 1st':>11s} {'reached B':>10s} {'rounds in B':>12s}")
        for arm in arm_names:
            sub = df[(df.flip == flip) & (df.arm == arm)]
            jumped = sub[sub.n_jumps > 0]
            first = (np.median(jumped.first_jump_round) if len(jumped) else float("nan"))
            print(f"  {arm:14s} {sub.n_jumps.mean():>11.2f} "
                  f"{len(jumped):>8d}/{n_seeds:<4d} {first:>11.1f} "
                  f"{int(sub.reached_B.sum()):>7d}/{n_seeds:<2d} "
                  f"{sub.frac_rounds_in_B.mean():>12.2f}")


def _print_stats(final_regret, arm_names, n_seeds) -> None:
    print(f"\n{'='*66}\nFinal incumbent regret — mean ± SE  (n={n_seeds} seeds)\n{'='*66}")
    for flip in FLIPS:
        print(f"\nflip = {flip}")
        for arm in arm_names:
            v = final_regret[flip][arm]
            print(f"  {arm:18s}  {v.mean():.4f} ± {v.std()/np.sqrt(n_seeds):.4f}"
                  f"   median={np.median(v):.4f}")

    # Each weighted arm against chain. There is no ISOLATION comparison any
    # more: it paired each weighted-* arm with a branch-* twin holding the
    # policy fixed and the weighting off, and branch-EI — the only such twin —
    # was removed once it turned out to compute chain exactly (see the module
    # docstring). The pairing was not merely redundant, it was numerically
    # identical to PRIMARY digit for digit, so keeping it printed the same
    # Wilcoxon twice under two names and implied a decomposition of the effect
    # into "branching" and "weighting" that the loop cannot support. Restoring
    # it requires giving tree.active a consumer outside the weights first.
    comparisons = []
    for arm in arm_names:
        if not arm.startswith("weighted-"):
            continue
        comparisons.append((f"PRIMARY   {arm} vs chain", arm, "chain"))
    # The ablation's own comparison, and the reason it is in the sweep:
    # weighted-EI and weighted-nospatial differ only in spatial_mode, so this
    # pair is the spatial term's effect on regret with everything else held
    # fixed. Both arms weight, so both have a live path from a jump to the fit.
    if "weighted-nospatial" in arm_names and "weighted-EI" in arm_names:
        comparisons.append(
            ("ABLATION  weighted-nospatial vs weighted-EI  (spatial term "
             "off vs L1)", "weighted-nospatial", "weighted-EI"))
    # Criterion comparison: KG target selection against EI, weighting held fixed.
    for kg_arm in [a for a in arm_names if a.endswith("-KG")]:
        ei_arm = kg_arm[:-2] + "EI"
        if ei_arm in arm_names:
            comparisons.append((f"CRITERION {kg_arm} vs {ei_arm}", kg_arm, ei_arm))

    print(f"\n{'='*66}\nPaired Wilcoxon (arm − comparator; negative => arm wins)"
          f"\n{'='*66}")
    for label, arm, comp in comparisons:
        print(f"\n{label}")
        for flip in FLIPS:
            r = _paired(final_regret[flip][arm], final_regret[flip][comp])
            verdict = "sig" if r["p"] < 0.05 else "n.s."
            print(f"  flip={flip}:  median Δ={r['median_diff']:+.4f}  "
                  f"better {r['n_better']}/{n_seeds}  "
                  f"(worse {r['n_worse']})  p={r['p']:.4f}  [{verdict}]")

    print("\nHypothesis (difference of differences): the weighted arms should win "
          "at flip=1\nand be neutral at flip=0 — conditional on the trigger "
          "actually firing (see\nthe branch-behaviour table; no jump means no "
          "foreign edges to downweight).")


def _plot(curves, basins, final_regret, arm_names, cfg, n_seeds, beta, gamma,
          out_dir) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 13))
    fig.suptitle(
        f"SignFlippedRidge dynamic branching  ·  {n_seeds} seeds × "
        f"{cfg['n_rounds']} rounds  ·  BacktrackPolicy(τ={POLICY_TAU}, "
        f"warm={POLICY_WARM}, forced={POLICY_FORCED})  ·  "
        f"ExpProduct(β={beta}, γ={gamma})",
        fontsize=12,
    )
    r = np.arange(cfg["n_rounds"])
    for col, flip in enumerate(FLIPS):
        # Row 0: regret curves.
        ax = axes[0][col]
        for arm in arm_names:
            mat = curves[flip][arm]
            mu = mat.mean(0)
            se = mat.std(0) / np.sqrt(n_seeds)
            ax.plot(r, mu, color=_COLOURS[arm], lw=2, label=arm)
            ax.fill_between(r, mu - se, mu + se, color=_COLOURS[arm], alpha=0.15)
        ax.axvline(cfg["warmup_rounds"], ls=":", color="gray", lw=1, alpha=0.7)
        ax.set_title(f"flip = {flip}  —  incumbent regret over rounds")
        ax.set_xlabel("Round")
        ax.set_ylabel("Incumbent regret (posterior-argmax)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # Row 1: fraction of seeds whose active node sits in basin B. This is
        # what the scripted fork used to force to 1.0 at fork_round.
        ax = axes[1][col]
        for arm in arm_names:
            ax.plot(r, (basins[flip][arm] == 1).mean(0), color=_COLOURS[arm],
                    lw=2, label=arm)
        ax.axvline(cfg["warmup_rounds"], ls=":", color="gray", lw=1, alpha=0.7)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"flip = {flip}  —  seeds active in basin B")
        ax.set_xlabel("Round")
        ax.set_ylabel("Fraction of seeds")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # Row 2: final-regret box plot.
        ax = axes[2][col]
        data = [final_regret[flip][arm] for arm in arm_names]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                        medianprops=dict(color="black", lw=2))
        for patch, arm in zip(bp["boxes"], arm_names):
            patch.set_facecolor(_COLOURS[arm]); patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(arm_names) + 1))
        ax.set_xticklabels(arm_names, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Final incumbent regret")
        ax.set_title(f"flip = {flip}  —  final regret")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = out_dir / "sfr_sweep.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Step 3 SFR dynamic-branching sweep.")
    p.add_argument("--quick", action="store_true",
                   help="4 seeds × 14 rounds (fast sanity check).")
    p.add_argument("--beta", type=float, default=1.0,
                   help="ExpProductWeight topological decay (default 1.0).")
    p.add_argument("--gamma", type=float, default=1.0,
                   help="ExpProductWeight exponent on the normalised L1 "
                        "distance delta (default 1.0 = cost linear in delta). "
                        "NOT comparable to a gamma from a pre-L1 sweep: those "
                        "sat on the kernel dissimilarity (1 - rho_hat) and are "
                        "on a different scale. Refit rather than reuse.")
    p.add_argument("--no-plots", action="store_true",
                   help="skip sfr_sweep.png and the per-round renders. Use when "
                        "re-running only to add CSV columns: the loop is "
                        "unchanged, so the figures would be redrawn identical.")
    p.add_argument("--tag", default=None,
                   help="namespaces outputs under results/sfr/<tag>/ "
                        "(default: 'sweep_l1_spatial', or "
                        "'sweep_quick' with --quick).")
    args = p.parse_args()

    n_seeds = 4 if args.quick else 20
    cfg = QUICK if args.quick else FULL

    # Each change of the weighting gets its own directory, and the default never
    # points at a directory holding results from a different formula. Overwriting
    # in place destroys the only baseline the new numbers can be read against —
    # and these are 20-seed runs, so it is not a mistake you can undo by
    # re-running. sweep_direction_predicate holds the exp(-beta*d)*g_spatial
    # results with the anchor-based predicate; sweep_coupled_weight holds the
    # coupled exp(-beta*d*(1-rho_hat)**gamma) form, whose spatial term read the
    # fitted kernel. This sweep is the same coupling on an *exogenous* spatial
    # term, exp(-beta*d*delta**gamma), so it lands somewhere new again — and it
    # has to, because gamma does not mean the same thing as it did under
    # rho_hat and the two directories' numbers are not a before/after of one
    # parameter.  --quick still overwrites sweep_quick, which is a scratch
    # sanity check and not a result.
    tag = args.tag or ("sweep_quick" if args.quick
                       else "sweep_l1_spatial")
    out_dir = RESULTS_BASE / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "sfr_sweep.log"
    with open(log_path, "w") as fh, contextlib.redirect_stdout(fh):
        main(n_seeds=n_seeds, cfg=cfg, beta=args.beta, gamma=args.gamma,
             out_dir=out_dir, make_plots=not args.no_plots)
    print(f"Log written to {log_path}")
