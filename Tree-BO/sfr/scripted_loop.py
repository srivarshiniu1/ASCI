

from __future__ import annotations

import copy

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from baseline import (
    TRUST_RADIUS,
    WARMUP_ROUNDS,
    _local_bounds,
    _propose_candidates,
    _random_candidates,
    _tree_to_model_inputs,
    make_probit_oracle,
    make_probit_ranking_oracle,
)
from backtrack.run_branching import _best_so_far
from branch_tree import Tree, emit_round
from sfr.trust_ball import ball_candidates, propose_candidates_ball
from weighted_gp import (
    fit_weighted_pairwise_gp,
    prior_bootstrap_kernel,
    sigma_from_weights,
    LAMBDA_RANK3,
)
from weights import UniformWeight, WeightFunction

# Basin split (normalised): x0 <= 0.5 is basin A, x0 > 0.5 is basin B.
_SPLIT_AXIS = 0
_SPLIT_VALUE = 0.5

# Per-axis resolution of the grid the argmax diagnostics are evaluated on.
# Both the posterior argmax and the reference optima are snapped to it, so
# ``post_argmax_gap`` is quantised at roughly 1/(DIAG_GRID_PER_AXIS - 1) and a
# gap of that order means "indistinguishable", not "exact".
DIAG_GRID_PER_AXIS = 64


def build_diag_grid(bounds: Tensor, per_axis: int = DIAG_GRID_PER_AXIS) -> Tensor:
    """Dense ``(per_axis**d, d)`` grid over ``bounds`` for the argmax diagnostics."""
    axes = [
        torch.linspace(float(bounds[0, i]), float(bounds[1, i]), per_axis,
                       dtype=torch.float64)
        for i in range(bounds.shape[1])
    ]
    return torch.cartesian_prod(*axes) if len(axes) > 1 else axes[0].unsqueeze(1)


def true_optima_on_grid(true_fn, grid: Tensor) -> Tensor:
    """``(n_basins, d)`` best point per basin, evaluated on ``grid``.

    Derived from ``true_fn`` on the same grid the posterior argmax is read
    from, rather than from ``sfr.oracle.basin_optima``, for two reasons: it
    needs no ``flip`` threaded down into the loop, and it puts both sides of
    ``post_argmax_gap`` on one discretisation so the gap is a genuine
    displacement rather than a mix of two resolutions.
    """
    with torch.no_grad():
        u = true_fn(grid).reshape(-1)
    basin = (grid[:, _SPLIT_AXIS] > _SPLIT_VALUE).long()
    out = []
    for b in (0, 1):
        mask = basin == b
        if mask.any():
            out.append(grid[mask][int(u[mask].argmax())])
    return torch.stack(out) if out else grid[:1]


@dataclass
class SFRRoundRecord:
    round: int
    active_x: tuple
    best_so_far_x: Optional[tuple]
    active_basin: int         # 0 = A, 1 = B (region of the active node)
    forked: bool              # True only on the round a branch switch fires
    phase: str                # scripted: "explore-A" | "fork" | "explore-B"
                              # dynamic:  "warmup" | "committed-warm"
                              #           | "committed-forced" | "free"
    winner_id: Optional[int] = None      # tree node id of this round's winner
    loser_ids: Optional[tuple] = None    # tree node ids of this round's losers
    # Only populated when run_scripted_sfr(..., capture_models=True). Both stay
    # None on the default (sweep-regret) path so nothing extra is held per round.
    model: object = None                 # fitted PairwiseGP snapshot for this round
    diagnostics: Optional[dict] = None   # per-round debug quantities (see _round_diagnostics)
    # Populated by the dynamic loop only (sfr.dynamic_loop); all None on the
    # scripted path, whose branch switch is a fixed round, not a decision.
    jump_from: Optional[int] = None       # node id the trigger jumped *from*
    jump_target: Optional[int] = None     # node id the trigger jumped *to*
    jump_criterion: Optional[str] = None  # "EI" | "KG" — which score chose the target
    jump_scores: Optional[dict] = None    # active/target scores behind the decision
    # Where the jump went, in x. Node ids alone do not survive the run: the tree
    # is dropped when it returns, and the target is drawn from resume_set, which
    # is mostly *losers* — nodes whose coordinates never appear as any round's
    # active_x. Without these two the landing point is unrecoverable from the
    # log, so "which basin did it resume into, and how far did it move" cannot
    # be asked after the fact.
    jump_from_x: Optional[tuple] = None   # x of jump_from  (= previous active)
    jump_target_x: Optional[tuple] = None # x of jump_target (the resumed node)
    # Provenance of the weight computation, so a run's configuration is
    # readable from its log rather than reverse-engineered from weight values.
    # spatial_mode="off" and a cold-start kernel used to be indistinguishable
    # downstream; these two fields are what separate them.
    # "l1" | "off" | "kernel" | None if unweighted. "on" was the old name for
    # "kernel" and no longer exists — a log carrying it predates the L1 spatial
    # term, and its beta/gamma are on a different scale.
    weight_spatial_mode: Optional[str] = None
    weight_kernel_source: Optional[str] = None   # "lagged" | "prior_bootstrap"



def _active_basin(active_x: Tensor) -> int:
    return 0 if float(active_x[_SPLIT_AXIS]) <= _SPLIT_VALUE else 1


def _gp_hypers(model) -> dict:
    """Lengthscale (per-dim) and outputscale off a fitted PairwiseGP, defensively."""
    try:
        base = model.covar_module.base_kernel
        return {
            "lengthscale": base.lengthscale.detach().reshape(-1).tolist(),
            "outputscale": float(model.covar_module.outputscale.detach()),
        }
    except Exception:
        return {"lengthscale": None, "outputscale": None}


def _effective_sample_size(w_np) -> tuple[float, float]:
    """Kish effective sample size ``(Σw)² / Σw²``, and it as a fraction of n.

    How many *unweighted* comparisons the fit is worth. All weights 1 gives
    exactly n; mass concentrated on a few edges collapses toward that few. It
    is the question the per-edge medians cannot answer — a median says how
    typical edges fared, not how much evidence survived in total, and those
    diverge sharply right after a backtrack, when a large foreign set is
    discounted at once.

    Reported alongside the fraction because the absolute number keeps climbing
    as the log grows: 5 of 20 and 5 of 40 are very different situations.
    """
    w = np.asarray(w_np, dtype=float)
    if w.size == 0:
        return float("nan"), float("nan")
    s1, s2 = w.sum(), (w ** 2).sum()
    if s2 <= 0:
        return float("nan"), float("nan")
    n_eff = float(s1 * s1 / s2)
    return n_eff, n_eff / w.size


def _argmax_diagnostics(model, diag_grid, true_opt) -> dict:
    """Where the posterior peaks, and how far that is from a true optimum.

    The acquisition maximises the posterior, so the location of its peak is
    what steers the run — and peak location is not what a global agreement
    score measures. Observed on an SFR seed: Spearman correlation between
    posterior mean and truth held at 0.83–0.87 across every round, including
    the ones where the peak sat in a domain corner and the run crawled the
    boundary away from both basins. A run can be broadly well-ordered and
    still be led somewhere useless, so this reports the peak directly.

    ``post_argmax_gap`` is the distance to the *nearest* true optimum, not to
    the global one: heading confidently for the lower basin is a different
    failure from heading for empty space, and only this keeps them apart.
    """
    if model is None or diag_grid is None:
        return {"post_argmax_x": None, "post_argmax_gap": float("nan"),
                "post_argmax_basin": None}
    with torch.no_grad():
        pm = model.posterior(diag_grid).mean.reshape(-1)
    x_hat = diag_grid[int(pm.argmax())]
    gap = float("nan")
    if true_opt is not None and len(true_opt):
        gap = float(torch.linalg.norm(true_opt - x_hat, dim=-1).min())
    return {
        "post_argmax_x": tuple(float(v) for v in x_hat),
        "post_argmax_gap": gap,
        "post_argmax_basin": _active_basin(x_hat),
    }


def _round_diagnostics(tree: Tree, w_vec, sigma, model, fit_ok: bool,
                       *, diag_grid=None, true_opt=None) -> dict:
    """Per-round debug quantities for the weighted arm.

    Foreign edges are the ones the weighting is meant to discount, and
    ``n_silenced`` counts foreign edges driven below w < 0.1 (effectively
    muted).

    The ``*_lineage`` keys exist because their absence hid a bug. Summarising
    only the foreign subset made lineage silencing *structurally* unloggable:
    the table read ``sil == forgn``, i.e. "foreign edges muted, as designed",
    while the spatial term was quietly muting the run's own history — edges no
    column here touched. Keys are appended rather than reordered so logs
    written before this stay diffable against ones written after.

    The split is ``Tree.is_lineage_edge``, matching the weight exemption, not
    ``d_topo > 0``. Splitting on ``d_topo`` would put a just-abandoned subtree
    in the *lineage* column for the round after a backtrack — the one round
    where knowing which column it landed in matters most. ``d_topo_max`` still
    reports the raw topological spread, which is a different quantity and is
    kept as one.
    """
    w_np = torch.as_tensor(w_vec, dtype=torch.float64).detach().cpu().numpy()
    sig_np = torch.as_tensor(sigma, dtype=torch.float64).detach().cpu().numpy()
    d = np.array([tree.d_topo(e) for e in tree.edges])
    lineage = np.array([tree.is_lineage_edge(e) for e in tree.edges], dtype=bool)
    foreign = ~lineage
    wf = w_np[foreign]
    wl = w_np[lineage]
    sig_l = sig_np[lineage]
    diag = {
        "n_edges": int(len(tree.edges)),
        "n_foreign": int(foreign.sum()),
        "d_topo_max": int(d.max()) if d.size else 0,
        "w_foreign_min": float(wf.min()) if wf.size else float("nan"),
        "w_foreign_median": float(np.median(wf)) if wf.size else float("nan"),
        "w_foreign_max": float(wf.max()) if wf.size else float("nan"),
        "n_silenced": int((wf < 0.1).sum()),
        "sigma_min": float(sig_np.min()),
        "sigma_median": float(np.median(sig_np)),
        "sigma_max": float(sig_np.max()),
        "fit_ok": bool(fit_ok),
        "n_lineage": int(lineage.sum()),
        "w_lineage_min": float(wl.min()) if wl.size else float("nan"),
        "w_lineage_median": float(np.median(wl)) if wl.size else float("nan"),
        "w_lineage_max": float(wl.max()) if wl.size else float("nan"),
        "n_silenced_lineage": int((wl < 0.1).sum()),
        "sigma_median_lineage": (
            float(np.median(sig_l)) if sig_l.size else float("nan")
        ),
        "w_by_node": _w_by_node(tree, w_np, lineage, d),
    }
    n_eff, n_eff_frac = _effective_sample_size(w_np)
    diag["n_eff"] = n_eff
    diag["n_eff_frac"] = n_eff_frac
    diag.update(_argmax_diagnostics(model, diag_grid, true_opt))
    diag.update(_gp_hypers(model) if model is not None else
                {"lengthscale": None, "outputscale": None})
    return diag


def _w_by_node(tree: Tree, w_np, lineage, d) -> dict:
    """``{winner_node_id: (w, d_topo, is_lineage)}`` for this round's weights.

    Captured here rather than recomputed by the plotting code, because a weight
    is only meaningful together with the tree state that produced it. Both
    ``d_topo`` and ``is_lineage_edge`` read ``tree.active``, and ``d_topo`` also
    depends on which nodes are branch points — a property that keeps changing as
    later rounds give existing nodes their second explored child. Recomputing
    round r's weights from the final tree would therefore silently report forks
    that did not exist at round r. This dict is the weights the GP was actually
    fitted with.

    Keyed by the edge's *winner*, which is where ``edge_features`` localizes an
    edge spatially (``x_e`` = the winner's design). A winner that beat two
    siblings anchors two edges; both share an anchor and a location, so their
    weights coincide and the mean below is exact rather than a summary.
    """
    by_node: dict[int, list] = {}
    for e, w, lin, dt in zip(tree.edges, w_np, lineage, d):
        by_node.setdefault(e.winner, []).append((float(w), int(dt), bool(lin)))
    return {
        nid: (float(np.mean([v[0] for v in vals])), vals[0][1], vals[0][2])
        for nid, vals in by_node.items()
    }


def _basin_bounds(active_x: Tensor, bounds: Tensor) -> Tensor:
    lo, hi = bounds[0].clone(), bounds[1].clone()
    if _active_basin(active_x) == 0:
        hi[_SPLIT_AXIS] = _SPLIT_VALUE
    else:
        lo[_SPLIT_AXIS] = _SPLIT_VALUE
    return torch.stack([lo, hi])


def run_scripted_sfr(
    n_rounds: int,
    bounds: Tensor,
    true_fn,
    a_center: Tensor,
    b_center: Tensor,
    *,
    fork_round: Optional[int],
    weight_fn: Optional[WeightFunction] = None,
    warmup_rounds: int = WARMUP_ROUNDS,
    post_fork_warmup: int = 0,
    trust_radius: float = TRUST_RADIUS,
    noise_scale: float = 0.1,
    seed: Optional[int] = None,
    capture_models: bool = False,
    trust_shape: str = "ball",
    elicitation: str = "pick",
) -> tuple[Tree, list[SFRRoundRecord]]:


    if trust_shape not in ("ball", "box"):
        raise ValueError(f"trust_shape must be 'ball' or 'box', got {trust_shape!r}")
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
    root_id = tree.add_node(tuple(float(v) for v in a_center), None)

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

    # See the equivalent block in dynamic_loop: gated on capture_models so the
    # per-round posterior sweep is only paid for on the instrumented arm.
    diag_grid = build_diag_grid(bounds) if capture_models else None
    true_opt = (true_optima_on_grid(true_fn, diag_grid)
                if diag_grid is not None else None)

    for r in range(n_rounds):
        forked = False
        phase = "explore-A"
        if fork_round is not None and r == fork_round:
            b_id = tree.add_node(tuple(float(v) for v in b_center), root_id)
            tree.set_active(b_id)
            forked = True
            phase = "fork"
        elif fork_round is not None and r > fork_round:
            phase = "explore-B"

        active_x = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
        prop_bounds = _basin_bounds(active_x, bounds)

        # Warm-up windows (random-in-basin): the opening rounds, and an optional
        # (default 0) window right after the fork.
        in_warmup = (
            r < warmup_rounds
            or (fork_round is not None and fork_round <= r < fork_round + post_fork_warmup)
        )

        if in_warmup or model is None:
            if trust_shape == "ball":
                candidates = ball_candidates(active_x, trust_radius, prop_bounds, n=3)
            else:
                candidates = _random_candidates(
                    _local_bounds(active_x, prop_bounds, trust_radius))
        else:
            if trust_shape == "ball":
                candidates = propose_candidates_ball(
                    model, prop_bounds, active_x, trust_radius)
            else:
                candidates = _propose_candidates(
                    model, prop_bounds, active_x, trust_radius)

        parent_id = tree.active
        node_ids = [tree.add_node(tuple(candidates[i].tolist()), parent_id) for i in range(3)]
        order = emit_round(tree, node_ids, candidates, oracle, r,
                           mode=elicitation)
        choice = order[0]
        winner_id = node_ids[choice]
        # Same list emit_round recorded the edges from, in the same order — the
        # round record and the edge log must agree on which sibling is which.
        loser_ids = [node_ids[i] for i in order[1:]]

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
        log.append(
            SFRRoundRecord(
                round=r,
                active_x=winner_x,
                best_so_far_x=_best_so_far(model, tree) if model is not None else None,
                active_basin=_active_basin(torch.tensor(winner_x, dtype=torch.float64)),
                forked=forked,
                phase=phase,
                winner_id=winner_id,
                loser_ids=tuple(loser_ids),
                model=model if capture_models else None,
                diagnostics=(
                    _round_diagnostics(tree, w_vec, sigma, model, fitted is not None,
                                       diag_grid=diag_grid, true_opt=true_opt)
                    if capture_models else None
                ),
                weight_spatial_mode=getattr(weight_fn, "spatial_mode", None),
                weight_kernel_source=kernel_source_used,
            )
        )

    return tree, log
