

from __future__ import annotations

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
)
from backtrack.run_branching import _best_so_far
from branch_tree import Tree
from sfr.trust_ball import ball_candidates, propose_candidates_ball
from weighted_gp import fit_weighted_pairwise_gp, sigma_from_weights
from weights import UniformWeight, WeightFunction

# Basin split (normalised): x0 <= 0.5 is basin A, x0 > 0.5 is basin B.
_SPLIT_AXIS = 0
_SPLIT_VALUE = 0.5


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


def _round_diagnostics(tree: Tree, w_vec, sigma, model, fit_ok: bool) -> dict:
    """Per-round debug quantities for the weighted arm.

    Foreign edges (``d_topo > 0``) are the ones the weighting is meant to
    discount, and ``n_silenced`` counts foreign edges driven below w < 0.1
    (effectively muted).

    The ``*_lineage`` keys exist because their absence hid a bug. Summarising
    only the foreign subset made lineage silencing *structurally* unloggable:
    the table read ``sil == forgn``, i.e. "foreign edges muted, as designed",
    while the spatial term was quietly muting the run's own history — edges no
    column here touched. Keys are appended rather than reordered so logs
    written before this stay diffable against ones written after.
    """
    w_np = torch.as_tensor(w_vec, dtype=torch.float64).detach().cpu().numpy()
    sig_np = torch.as_tensor(sigma, dtype=torch.float64).detach().cpu().numpy()
    d = np.array([tree.d_topo(e) for e in tree.edges])
    foreign = d > 0
    lineage = ~foreign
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
    }
    diag.update(_gp_hypers(model) if model is not None else
                {"lengthscale": None, "outputscale": None})
    return diag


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
) -> tuple[Tree, list[SFRRoundRecord]]:


    if trust_shape not in ("ball", "box"):
        raise ValueError(f"trust_shape must be 'ball' or 'box', got {trust_shape!r}")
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
    root_id = tree.add_node(tuple(float(v) for v in a_center), None)

    model = None
    log: list[SFRRoundRecord] = []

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
        choice = oracle(candidates)
        winner_id = node_ids[choice]
        loser_ids = [nid for i, nid in enumerate(node_ids) if i != choice]
        tree.record_selection(winner_id, loser_ids, round=r)
        tree.set_active(winner_id)

        datapoints, comparisons = _tree_to_model_inputs(tree)
        w_vec = weight_fn(tree.edges, tree.node(tree.active).x, tree)
        sigma = torch.as_tensor(sigma_from_weights(w_vec), dtype=torch.float64)
        fitted = fit_weighted_pairwise_gp(
            datapoints, comparisons, sigma, run_seed=seed or 0, round_idx=r
        )
        if fitted is not None:
            model = fitted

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
                    _round_diagnostics(tree, w_vec, sigma, model, fitted is not None)
                    if capture_models else None
                ),
            )
        )

    return tree, log
