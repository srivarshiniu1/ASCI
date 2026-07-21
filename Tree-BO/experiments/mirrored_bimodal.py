"""Experiment: Tree-BO arms on the piecewise mirrored Forrester benchmark.

Arms
----
  chain           BacktrackPolicy(tau=inf)          — baseline, no backtracking
  branching-EI    BacktrackPolicy(tau=2.0, kg_m=0)  — EI trigger
  branching-KG    BacktrackPolicy(tau=2.0, kg_m=3)  — KG refinement after EI

Design
------
  20 seeds × 40 rounds; seed formula: s * 17 + 3 (matches parity script).
  Each arm gets a fresh BacktrackPolicy instance per seed (stateful counter).

Metrics
-------
  Per round (mirrored_bimodal_regret.csv):
    simple regret using active_x  and  best_so_far_x  incumbents

  Per seed (mirrored_bimodal_final.csv):
    regret_active, regret_best   — final-round simple regret
    dual_regret_left/right/max   — per-basin regret over all winners
    mode_recovery                — # true peaks near a GP posterior-mean local max
    spearman_r                   — rank correlation on dense grid
    jump_count                   — total backtrack triggers
    jump_rounds                  — pipe-separated round indices of jumps

PNGs
----
  mirrored_bimodal.png            regret curves + dual-regret box plot
  mirrored_bimodal_tree_<arm>.png final tree structure per seed, one file
                                  per arm run

Usage
-----
  python experiments/mirrored_bimodal.py           # full 20 seeds × 40 rounds
  python experiments/mirrored_bimodal.py --quick   # 3 seeds × 12 rounds
  python experiments/mirrored_bimodal.py --quick  --weighted
  python experiments/mirrored_bimodal.py  --weighted
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import time
import warnings
from typing import Optional

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
from torch import Tensor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from botorch.acquisition import qLogNoisyExpectedImprovement
from botorch.models import PairwiseGP

from bench.mirrored_forrester import (
    mirrored_forrester, basin_of,
    X_PEAK_LEFT, X_PEAK_RIGHT,
    F_GLOBAL, F_PEAKS, PEAKS,
    dense_grid,
)
from bench.metrics import (
    dual_regret, mode_recovery, simple_regret, rank_correlation,
)
from baseline import (
    TRUST_RADIUS, WARMUP_ROUNDS,
    _tree_to_model_inputs, _fit_pairwise_gp, _make_covar_module,
)
from branch_tree import Edge
from backtrack.policy import BacktrackPolicy
from backtrack.run_branching import run_branching_simulation
from weights import (
    WeightFunction, ExpProductWeight, SigmoidWeight,
    UniformWeight, LineageOnlyWeight,
)
from weighted_gp import SIGMA_BASE, fit_weighted_pairwise_gp, sigma_from_weights

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RESULTS     = Path(__file__).parent.parent / "results"
DELTA_MR    = 0.05    # mode-recovery neighbourhood half-width
GRID_N      = 512     # dense grid for Spearman and mode_recovery
NOISE_SCALE = 0.1      # probit oracle noise std, passed to run_branching_simulation
BT_GRID_N   = 256      # backtrack EI/KG scoring grid density

ARMS = [
    ("chain",        dict(tau=float("inf"), kg_m=0)),
    ("branching-EI", dict(tau=2.0,          kg_m=0)),
    ("branching-KG", dict(tau=2.0,          kg_m=3)),
]

ARM_NAMES = [name for name, _ in ARMS]

_COLOURS = {
    "chain":        "#888888",
    "branching-EI": "#1f77b4",
    "branching-KG": "#ff7f0e",
}

_BOUNDS = torch.stack([torch.zeros(1), torch.ones(1)]).to(torch.float64)


# ---------------------------------------------------------------------------
# Per-round diagnostic plot (branching-KG only) — true utility / GP / acqf / tree
# ---------------------------------------------------------------------------

def _plot_round(
    r: int,
    model: PairwiseGP,
    candidates: Tensor,
    choice: int,
    proposal_center: Optional[Tensor],
    trust_radius: float,
    bounds: Tensor,
    tree,
    seed: int,
    plot_dir: Path,
    weight_fn: Optional[WeightFunction] = None,
) -> None:
    X_grid, u_true = dense_grid(256)
    x_grid = X_grid.squeeze(-1).cpu().numpy()
    u_true_np = u_true.cpu().numpy()
    cand_x = candidates.squeeze(-1).cpu().numpy()

    # ── GP posterior (save/restore RNG: qLogNEI draws MC samples) ───────────
    rng_state = torch.get_rng_state()
    with torch.no_grad():
        post = model.posterior(X_grid)
        mu_raw = post.mean.squeeze(-1).cpu().numpy()
        sigma_raw = post.variance.clamp_min(0).sqrt().squeeze(-1).cpu().numpy()

        acqf = qLogNoisyExpectedImprovement(model, X_baseline=model.datapoints)
        acq_vals = acqf(X_grid.unsqueeze(1)).exp().cpu().numpy()
    torch.set_rng_state(rng_state)

    # Normalize GP mean/std to true function's range so shape is visually comparable.
    u_min, u_max = u_true_np.min(), u_true_np.max()
    mu_range = mu_raw.max() - mu_raw.min()
    if mu_range > 1e-8:
        scale = (u_max - u_min) / mu_range
        mu_norm = (mu_raw - mu_raw.min()) * scale + u_min
        sigma_norm = sigma_raw * scale
    else:
        mu_norm = np.full_like(mu_raw, (u_min + u_max) / 2)
        sigma_norm = np.zeros_like(sigma_raw)

    # Training points at their TRUE utility (GP latent values are scale-free).
    train_x_t = model.datapoints.squeeze(-1)
    train_x_np = train_x_t.cpu().numpy()
    with torch.no_grad():
        train_u_np = mirrored_forrester(train_x_t.unsqueeze(-1)).cpu().numpy()

    # Trust region extent (clipped to bounds).
    b0, b1 = bounds[0].item(), bounds[1].item()
    if proposal_center is not None:
        pc = proposal_center.squeeze().item()
        tr_lo = max(pc - trust_radius, b0)
        tr_hi = min(pc + trust_radius, b1)
    else:
        pc = tr_lo = tr_hi = None

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(9, 14), sharex=True)
    fig.suptitle(
        f"branching-KG  |  seed={seed}  |  round {r}"
        + ("  [warmup — random proposals]" if proposal_center is None else ""),
        fontsize=11,
    )

    def _shade_trust(ax, first=True):
        if pc is None:
            return
        ax.axvspan(tr_lo, tr_hi, color="gold", alpha=0.15,
                   label="Trust region" if first else "_")
        ax.axvline(pc, color="goldenrod", lw=1.4, ls="-", alpha=0.7,
                   label="Active node" if first else "_")

    def _mark_peaks(ax):
        ax.axvline(X_PEAK_LEFT,  color="#2ca02c", ls=":", lw=1, alpha=0.5)
        ax.axvline(X_PEAK_RIGHT, color="#d62728", ls=":", lw=1, alpha=0.5)

    def _mark_candidates(ax):
        for i, cx in enumerate(cand_x):
            color = "#2ca02c" if i == choice else "#d62728"
            ls = "--" if i == choice else ":"
            lw = 1.5 if i == choice else 1.2
            ax.axvline(cx, color=color, lw=lw, ls=ls, alpha=0.85)

    # ── Panel 1: Ground truth ────────────────────────────────────────────────
    _shade_trust(ax1)
    _mark_peaks(ax1)
    ax1.plot(x_grid, u_true_np, "k--", lw=1.5, alpha=0.6, label="True f(x)")
    ax1.scatter(train_x_np, train_u_np, s=18, color="grey", zorder=4,
                label="Observed pts (true utility)")
    loser_labeled = False
    for i, cx in enumerate(cand_x):
        u_c = mirrored_forrester(torch.tensor([[cx]], dtype=torch.float64)).item()
        if i == choice:
            ax1.axvline(cx, color="#2ca02c", lw=1.5, ls="--", alpha=0.85)
            ax1.scatter([cx], [u_c], color="#2ca02c", s=150, marker="*",
                        zorder=6, label="Winner")
        else:
            ax1.axvline(cx, color="#d62728", lw=1.2, ls=":", alpha=0.7)
            ax1.scatter([cx], [u_c], color="#d62728", s=70, marker="x",
                        zorder=6, linewidths=1.8,
                        label="Loser" if not loser_labeled else "_")
            loser_labeled = True
    ax1.set_ylabel("True utility")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: GP posterior (normalized) ───────────────────────────────────
    _shade_trust(ax2, first=False)
    _mark_peaks(ax2)
    ax2.plot(x_grid, u_true_np, "k--", lw=1.2, alpha=0.3, label="True f(x)")
    ax2.plot(x_grid, mu_norm, color="#e07b39", lw=2, label="GP mean (normalized)")
    ax2.fill_between(x_grid, mu_norm - 2 * sigma_norm, mu_norm + 2 * sigma_norm,
                     color="#e07b39", alpha=0.2, label="±2σ")
    _mark_candidates(ax2)
    ax2.set_ylabel("Utility (GP, normalized)")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: NEI acquisition ─────────────────────────────────────────────
    _shade_trust(ax3, first=False)
    _mark_peaks(ax3)
    ax3.plot(x_grid, acq_vals, color="#3a7ebf", lw=2, label="NEI (q=1 proxy)")
    _mark_candidates(ax3)
    ax3.set_ylabel("Acquisition value")
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(True, alpha=0.3)

    # ── Panel 4: Tree structure (as of this round) ────────────────────────────
    all_nodes = tree.nodes
    winner_path = set(tree.ancestors(tree.active))
    max_depth = max(n.depth for n in all_nodes.values())

    # Per-branch weight relative to the current active node. Each non-root node
    # is scored as the winner of a comparison against its parent, so x_e is the
    # node's own design and d_topo is that branch's distance from the active
    # branch point — i.e. exactly how much this branch is trusted from where we
    # stand now. Only meaningful under --weighted (weight_fn supplied).
    node_weight: dict[int, float] = {}
    if weight_fn is not None:
        x_B = tree.node(tree.active).x
        for nid, node in all_nodes.items():
            if node.parent is None:
                continue
            w = weight_fn([Edge(nid, node.parent, 0)], x_B, tree)
            node_weight[nid] = float(w[0])

    for nid, node in all_nodes.items():
        if node.parent is None:
            continue
        pnode = all_nodes[node.parent]
        on_path = (nid in winner_path) and (node.parent in winner_path)
        ax4.plot(
            [pnode.x[0], node.x[0]], [pnode.depth, node.depth],
            color="#2ca02c" if on_path else "#cccccc",
            lw=2.0 if on_path else 0.8, zorder=2,
        )

    root_done = winner_done = loser_done = False
    for nid, node in all_nodes.items():
        on_path = nid in winner_path
        is_active = nid == tree.active
        is_root = node.parent is None

        if is_active:
            ax4.scatter([node.x[0]], [node.depth], s=200, color="#2ca02c",
                        marker="*", zorder=5, label="Incumbent (active)")
        elif is_root:
            ax4.scatter([node.x[0]], [node.depth], s=80, color="goldenrod",
                        marker="D", zorder=4, label="Root" if not root_done else "_")
            root_done = True
        elif on_path:
            ax4.scatter([node.x[0]], [node.depth], s=55, color="#2ca02c",
                        zorder=4, label="Past winner" if not winner_done else "_")
            winner_done = True
        else:
            ax4.scatter([node.x[0]], [node.depth], s=25, color="#d62728",
                        alpha=0.6, zorder=3, label="Loser" if not loser_done else "_")
            loser_done = True

        # Annotate the branch weight (w in (0,1]) next to each non-root node.
        if nid in node_weight:
            ax4.annotate(
                f"{node_weight[nid]:.2g}",
                (node.x[0], node.depth),
                textcoords="offset points", xytext=(4, 4),
                fontsize=6, color="#333333", zorder=7,
            )

    ax4.set_yticks(range(max_depth + 1))
    ax4.set_yticklabels(["root"] + [f"r={i}" for i in range(max_depth)])
    ax4.invert_yaxis()
    ax4.set_xlabel("x")
    ylabel = "Round"
    if weight_fn is not None:
        ylabel += f"   (labels: branch weight w, {type(weight_fn).__name__})"
    ax4.set_ylabel(ylabel)
    ax4.legend(fontsize=8, loc="upper right")
    ax4.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(plot_dir / f"round_{r:02d}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Policy factory — always a fresh instance (stateful commitment counter)
# ---------------------------------------------------------------------------

def _make_policy(kwargs: dict) -> BacktrackPolicy:
    return BacktrackPolicy(**kwargs)


# ---------------------------------------------------------------------------
# Per-seed runner — returns log + refit final model
# ---------------------------------------------------------------------------

def _run_arm(
    arm_kwargs: dict, n_rounds: int, seed: int, save_diagnostics: bool = False,
    weight_fn: Optional[WeightFunction] = None, dump_weights: bool = False,
) -> tuple:
    """Run one arm for one seed.  Returns (log, final_model_or_None, tree).

    When save_diagnostics=True, writes one round_XX.png per round (true
    utility / GP posterior / NEI acquisition / tree structure) to
    results/diagnostics_bimodal/seed_XXXX/.

    When weight_fn is supplied, every GP refit (in-loop and the final one used
    for metrics) weights the comparison log via sigma_e = SIGMA_BASE / w(e).
    """
    policy = _make_policy(arm_kwargs)

    round_callback = None
    if save_diagnostics:
        plot_dir = RESULTS / "diagnostics_bimodal" / f"seed_{seed:04d}"
        plot_dir.mkdir(parents=True, exist_ok=True)

        def round_callback(r, model, candidates, choice, proposal_center,
                            trust_radius, bounds, tree):
            _plot_round(r, model, candidates, choice, proposal_center,
                        trust_radius, bounds, tree, seed, plot_dir,
                        weight_fn=weight_fn)

    tree, log = run_branching_simulation(
        n_rounds, _BOUNDS, mirrored_forrester,
        noise_scale=NOISE_SCALE,
        trust_radius=TRUST_RADIUS,
        seed=seed,
        policy=policy,
        round_callback=round_callback,
        bt_grid_n=BT_GRID_N,
        weight_fn=weight_fn,
        dump_weights=dump_weights,
    )
    datapoints, comparisons = _tree_to_model_inputs(tree)
    if weight_fn is None:
        final_model = _fit_pairwise_gp(
            datapoints, comparisons, run_seed=seed, round_idx=n_rounds
        )
    else:
        w = weight_fn(tree.edges, tree.node(tree.active).x, tree)
        sigma = torch.as_tensor(sigma_from_weights(w), dtype=torch.float64)
        final_model = fit_weighted_pairwise_gp(
            datapoints, comparisons, sigma, run_seed=seed, round_idx=n_rounds
        )
    return log, final_model, tree


# ---------------------------------------------------------------------------
# Metric extractors
# ---------------------------------------------------------------------------

def _regret_curves(log) -> tuple[np.ndarray, np.ndarray]:
    """(n_rounds,) arrays: simple regret for active_x and best_so_far_x each round."""
    ra = np.array([simple_regret(rec.active_x,      mirrored_forrester, F_GLOBAL) for rec in log])
    rb = np.array([simple_regret(rec.best_so_far_x, mirrored_forrester, F_GLOBAL) for rec in log])
    return ra, rb


def _final_metrics(log, final_model) -> dict:
    """Scalar metrics evaluated at the end of a run."""
    last_rec          = log[-1]
    X_dense, u_dense  = dense_grid(GRID_N)

    reg_active = simple_regret(last_rec.active_x,      mirrored_forrester, F_GLOBAL)
    reg_best   = simple_regret(last_rec.best_so_far_x, mirrored_forrester, F_GLOBAL)

    visited          = [rec.active_x for rec in log]
    dr_l, dr_r, dr_max = dual_regret(visited, mirrored_forrester, F_PEAKS, basin_of)

    mr         = 0
    spearman_r = float("nan")
    if final_model is not None:
        mr = mode_recovery(final_model, X_dense, PEAKS, DELTA_MR)
        with torch.no_grad():
            post_mu = final_model.posterior(X_dense).mean.squeeze(-1)
        spearman_r = rank_correlation(post_mu, u_dense)

    jump_rounds = [rec.round for rec in log if rec.jumped]

    return dict(
        regret_active     = reg_active,
        regret_best       = reg_best,
        dual_regret_left  = dr_l,
        dual_regret_right = dr_r,
        dual_regret_max   = dr_max,
        mode_recovery     = mr,
        spearman_r        = spearman_r,
        jump_count        = len(jump_rounds),
        jump_rounds       = "|".join(str(r) for r in jump_rounds),
        final_active_x    = float(last_rec.active_x[0]),
        final_best_x      = float(last_rec.best_so_far_x[0]),
    )


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------

def main(
    n_seeds: int, n_rounds: int, arm_names: Optional[list[str]] = None,
    weight_fn: Optional[WeightFunction] = None, dump_weights: bool = False,
) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    seeds = [s * 17 + 3 for s in range(n_seeds)]

    active_arms = (
        ARMS if arm_names is None
        else [(n, kw) for n, kw in ARMS if n in arm_names]
    )

    reg_active = {name: np.zeros((n_seeds, n_rounds)) for name, _ in active_arms}
    reg_best   = {name: np.zeros((n_seeds, n_rounds)) for name, _ in active_arms}
    final_rows: list[dict] = []
    # arm -> [(seed, tree, log), ...] for the per-arm tree-structure plots
    runs_by_arm: dict[str, list[dict]] = {name: [] for name, _ in active_arms}

    for s, seed in enumerate(seeds):
        print(f"\nSeed {s+1:02d}/{n_seeds}  (seed={seed})", flush=True)

        for arm_name, arm_kwargs in active_arms:
            print(f"  {arm_name:14s} ...", end="  ", flush=True)
            t0 = time.perf_counter()

            log, final_model, tree = _run_arm(
                arm_kwargs, n_rounds, seed,
                save_diagnostics=(arm_name == "branching-KG"),
                weight_fn=weight_fn, dump_weights=dump_weights,
            )
            runs_by_arm[arm_name].append(dict(seed=seed, tree=tree, log=log))

            ra, rb = _regret_curves(log)
            reg_active[arm_name][s] = ra
            reg_best[arm_name][s]   = rb

            fm        = _final_metrics(log, final_model)
            runtime_s = time.perf_counter() - t0
            tau_val   = arm_kwargs["tau"]

            final_rows.append(dict(
                arm      = arm_name,
                seed     = seed,
                tau      = "inf" if tau_val == float("inf") else str(tau_val),
                kg_m     = arm_kwargs["kg_m"],
                n_rounds = n_rounds,
                **fm,
                runtime_s = runtime_s,
            ))

            print(
                f"reg_best={fm['regret_best']:.3f}  "
                f"dr_max={fm['dual_regret_max']:.3f}  "
                f"mr={fm['mode_recovery']}  "
                f"jumps={fm['jump_count']}  "
                f"t={runtime_s:.1f}s",
                flush=True,
            )

    rounds = np.arange(n_rounds)

    # ── CSV 1: per-round regret curves ───────────────────────────────────────
    regret_rows = []
    for arm_name, _ in active_arms:
        mu_a = reg_active[arm_name].mean(0)
        se_a = reg_active[arm_name].std(0) / np.sqrt(n_seeds)
        mu_b = reg_best[arm_name].mean(0)
        se_b = reg_best[arm_name].std(0) / np.sqrt(n_seeds)
        for r in rounds:
            regret_rows.append(dict(
                round              = int(r),
                arm                = arm_name,
                mean_regret_active = mu_a[r],
                se_regret_active   = se_a[r],
                mean_regret_best   = mu_b[r],
                se_regret_best     = se_b[r],
            ))
    pd.DataFrame(regret_rows).to_csv(RESULTS / "mirrored_bimodal_regret.csv", index=False)

    # ── CSV 2: per-seed final metrics ────────────────────────────────────────
    df_final = pd.DataFrame(final_rows)
    df_final.to_csv(RESULTS / "mirrored_bimodal_final.csv", index=False)

    print(f"\nSaved CSVs in {RESULTS}/")
    _save_plots(pd.DataFrame(regret_rows), df_final, n_seeds, n_rounds)
    for arm_name in _arm_order(runs_by_arm):
        if runs_by_arm[arm_name]:
            _plot_tree_structures(runs_by_arm[arm_name], n_rounds, arm_name)
    _print_summary(df_final)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _arm_order(present) -> list[str]:
    order = ["chain", "branching-EI", "branching-KG"]
    return [a for a in order if a in present]


def _save_plots(
    df_regret: pd.DataFrame,
    df_final:  pd.DataFrame,
    n_seeds:   int,
    n_rounds:  int,
) -> None:
    order  = _arm_order(df_final["arm"].unique())
    colors = [_COLOURS.get(a, "#333333") for a in order]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Tree-BO on Mirrored Forrester  ·  {n_seeds} seeds × {n_rounds} rounds  "
        f"·  TRUST_RADIUS={TRUST_RADIUS}",
        fontsize=12,
    )

    # ── (0) Regret curves over rounds ────────────────────────────────────────
    ax = axes[0]
    for arm, col in zip(order, colors):
        sub = df_regret[df_regret["arm"] == arm]
        r   = sub["round"].values
        mu  = sub["mean_regret_best"].values
        se  = sub["se_regret_best"].values
        ax.plot(r, mu, color=col, lw=2, label=arm)
        ax.fill_between(r, mu - se, mu + se, color=col, alpha=0.15)
    ax.set_xlabel("Round")
    ax.set_ylabel("Simple regret (best-so-far)")
    ax.set_title("Regret curves — best-so-far incumbent")
    ax.legend(fontsize=7)
    ax.set_yscale("log")
    ax.grid(alpha=0.3)

    # ── (1) Dual regret box plot ─────────────────────────────────────────────
    ax = axes[1]
    data = [df_final.loc[df_final["arm"] == arm, "dual_regret_max"].values for arm in order]
    bp   = ax.boxplot(data, patch_artist=True, widths=0.55,
                      medianprops=dict(color="black", lw=2))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col); patch.set_alpha(0.7)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Max dual regret")
    ax.set_title("Dual regret (max basin regret)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = RESULTS / "mirrored_bimodal.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Tree-structure plot (one PNG per arm, one subplot per seed)
# ---------------------------------------------------------------------------

def _round_created(node_id: int) -> int:
    """Round index a node was added in run_branching_simulation.

    Exactly 3 candidate nodes are appended per round, after the root (id 0,
    added before round 0). Root maps to -1 so it plots above round 0.
    """
    return -1 if node_id == 0 else (node_id - 1) // 3


def _plot_tree_structures(runs: list[dict], n_rounds: int, arm_name: str) -> None:
    """One subplot per seed: the arm's tree with active path + jumps marked.

    x-axis: design value x in [0, 1].  y-axis: round the node was created
    (root at -1, axis inverted so time flows downward).  Grey edges are
    ordinary parent -> child links; the bold blue path is root -> final
    active node; the bold purple path is root -> the node that was active
    right before a jump (the branch abandoned by that jump); dashed orange
    arrows mark the jumps themselves (pointer teleports, not parent-child
    tree edges). Blue takes priority where the two paths overlap.

    The chain arm (tau=inf) never jumps, so its trees show a single blue
    root-to-leaf spine with grey loser stubs and no purple/orange marks.
    """
    n = len(runs)
    ncols = min(5, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows),
                              squeeze=False)

    for i, run in enumerate(runs):
        ax   = axes[i // ncols][i % ncols]
        tree = run["tree"]
        log  = run["log"]
        seed = run["seed"]

        x_to_id  = {node.x: nid for nid, node in tree.nodes.items()}
        final_id = x_to_id[log[-1].active_x]
        path_ids = set(tree.ancestors(final_id))

        jumps = [
            (r, x_to_id[log[r - 1].active_x] if r > 0 else 0, rec.jump_target)
            for r, rec in enumerate(log) if rec.jumped
        ]
        old_path_ids = set()
        for _, prev_id, _ in jumps:
            old_path_ids |= set(tree.ancestors(prev_id))

        # Ordinary parent -> child edges; blue on the final active path, purple
        # on an abandoned (pre-jump) branch, grey otherwise. Blue wins ties.
        for nid, node in tree.nodes.items():
            if node.parent is None:
                continue
            parent_node = tree.node(node.parent)
            x0, y0 = parent_node.x[0], _round_created(node.parent)
            x1, y1 = node.x[0],        _round_created(nid)
            on_final = nid in path_ids and node.parent in path_ids
            on_old   = nid in old_path_ids and node.parent in old_path_ids
            if on_final:
                color, lw, alpha, z = "#1f77b4", 2.2, 1.0, 3
            elif on_old:
                color, lw, alpha, z = "#9467bd", 2.0, 0.9, 2.5
            else:
                color, lw, alpha, z = "#cccccc", 0.8, 0.6, 1
            ax.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=alpha, zorder=z)

        # All nodes (grey), then old-branch-only nodes (purple), final active
        # path nodes (blue), and the final node itself (red star).
        xs = [node.x[0] for node in tree.nodes.values()]
        ys = [_round_created(nid) for nid in tree.nodes]
        ax.scatter(xs, ys, s=14, color="#999999", zorder=2)

        old_only_ids = old_path_ids - path_ids
        old_xs = [tree.node(pid).x[0] for pid in old_only_ids]
        old_ys = [_round_created(pid) for pid in old_only_ids]
        ax.scatter(old_xs, old_ys, s=30, color="#9467bd", zorder=3.5,
                   label="old active branch" if old_only_ids else None)

        path_xs = [tree.node(pid).x[0] for pid in path_ids]
        path_ys = [_round_created(pid) for pid in path_ids]
        ax.scatter(path_xs, path_ys, s=30, color="#1f77b4", zorder=4)

        ax.scatter([tree.node(final_id).x[0]], [_round_created(final_id)],
                   marker="*", s=220, color="#d62728", zorder=5, label="final active")

        # Jump arrows: pointer teleports from the abandoned branch head to jump_target.
        jump_label_used = False
        for r, prev_id, target_id in jumps:
            x0, y0 = tree.node(prev_id).x[0],   _round_created(prev_id)
            x1, y1 = tree.node(target_id).x[0], _round_created(target_id)
            ax.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.8,
                                 linestyle="dashed", shrinkA=4, shrinkB=4),
                zorder=6,
            )
            ax.scatter([x0], [y0], marker="X", s=100, color="#9467bd", zorder=6,
                       label="abandoned branch head" if not jump_label_used else None)
            ax.scatter([x1], [y1], marker="^", s=90, color="#ff7f0e", zorder=6,
                       label="jump target" if not jump_label_used else None)
            jump_label_used = True

        ax.axvline(X_PEAK_LEFT,  color="#2ca02c", ls=":", lw=1, alpha=0.5)
        ax.axvline(X_PEAK_RIGHT, color="#d62728", ls=":", lw=1, alpha=0.5)
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("x")
        ax.set_ylabel("Round created")
        ax.set_title(f"seed={seed}  (n_nodes={len(tree)})", fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6, loc="upper right")

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle(f"{arm_name} — final tree structure per seed  "
                 f"({n_rounds} rounds)", fontsize=12)
    plt.tight_layout()
    out = RESULTS / f"mirrored_bimodal_tree_{arm_name}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(df: pd.DataFrame) -> None:
    order = _arm_order(df["arm"].unique())
    print("\n── Final metrics  mean ± SE ─────────────────────────────────────────────")
    print(f"{'arm':14s}  {'reg_active':>13s}  {'reg_best':>13s}  "
          f"{'dr_max':>13s}  {'mode_rec':>9s}  {'spearman':>9s}  {'jumps':>9s}")
    print("─" * 96)
    for arm in order:
        sub = df[df["arm"] == arm]
        def f(c):
            return f"{sub[c].mean():.3f}±{sub[c].sem():.3f}"
        print(f"{arm:14s}  {f('regret_active'):>13s}  {f('regret_best'):>13s}  "
              f"{f('dual_regret_max'):>13s}  {f('mode_recovery'):>9s}  "
              f"{f('spearman_r'):>9s}  {f('jump_count'):>9s}")


# ---------------------------------------------------------------------------
# Run specification (auto-written per run)
# ---------------------------------------------------------------------------

def _write_run_spec(
    results_dir: Path,
    n_seeds:     int,
    n_rounds:    int,
    arm_names:   Optional[list[str]],
    tag:         Optional[str],
    weight_fn:   Optional[WeightFunction] = None,
) -> None:
    """Write results_dir/run_spec.md documenting this run's configuration.

    Captures everything needed to reproduce or compare against the run:
    kernel, per-arm BacktrackPolicy settings, global constants, and sweep
    size. Kernel details are introspected from _make_covar_module rather
    than hardcoded, so this can't drift out of sync with baseline.py.
    """
    active_arms = ARMS if arm_names is None else [(n, kw) for n, kw in ARMS if n in arm_names]

    cm = _make_covar_module(dim=1)
    base_kernel = cm.base_kernel
    nu = getattr(base_kernel, "nu", None)
    kernel_desc = (
        f"ScaleKernel({type(base_kernel).__name__}(nu={nu}, ard_num_dims=1))"
        if nu is not None
        else f"ScaleKernel({type(base_kernel).__name__}(ard_num_dims=1))"
    )

    warm_rounds   = BacktrackPolicy.__dataclass_fields__["warm_rounds"].default
    forced_rounds = BacktrackPolicy.__dataclass_fields__["forced_rounds"].default

    lines = [
        "# Run specification — mirrored_bimodal.py",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Tag: {tag or '(none — results/ directly)'}",
        "",
        "## Sweep",
        f"- Seeds: {n_seeds} (formula: seed = s*17 + 3, s=0..{n_seeds - 1})",
        f"- Rounds per seed: {n_rounds}",
        f"- Arms run: {', '.join(name for name, _ in active_arms)}",
        "",
        "## Kernel (PairwiseGP covar_module, baseline._make_covar_module)",
        f"- {kernel_desc}",
        "- Priors/constraints: GPyTorch defaults (no custom priors)",
        "",
        "## Arms",
        "| arm | tau | kg_m |",
        "|---|---|---|",
    ]
    for name, kw in active_arms:
        tau_str = "inf" if kw["tau"] == float("inf") else str(kw["tau"])
        lines.append(f"| {name} | {tau_str} | {kw['kg_m']} |")

    lines += [
        "",
        "## BacktrackPolicy",
        f"- warm_rounds: {warm_rounds}",
        f"- forced_rounds: {forced_rounds}",
        f"- commitment period after a jump: {warm_rounds + forced_rounds} rounds",
        "",
        "## Global constants",
        f"- TRUST_RADIUS (baseline.py): {TRUST_RADIUS}",
        f"- WARMUP_ROUNDS (baseline.py): {WARMUP_ROUNDS}",
        f"- NOISE_SCALE (probit oracle std): {NOISE_SCALE}",
        f"- bt_grid_n (backtrack EI/KG scoring grid): {BT_GRID_N}",
        "",
        "## Per-edge weighting (weights.py / weighted_gp.py)",
        (f"- {type(weight_fn).__name__}{weight_fn.params}, sigma_e = "
         f"{SIGMA_BASE} / w(e), applied at every GP refit"
         if weight_fn is not None
         else "- Disabled (stock unit-noise likelihood; identical to prior runs)"),
        "",
        "## Benchmark",
        "- mirrored_forrester — piecewise mirrored Forrester (1-D, bimodal)",
        f"- SCALE_RIGHT: 0.97, peaks at x={X_PEAK_LEFT:.4f} (global) and x={X_PEAK_RIGHT:.4f}",
        "- Bounds: [0, 1]^1",
        "",
        "## Metrics config",
        f"- DELTA_MR (mode-recovery neighbourhood half-width): {DELTA_MR}",
        f"- GRID_N (dense grid for Spearman / mode_recovery): {GRID_N}",
        "",
    ]

    (results_dir / "run_spec.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _build_weight_fn(args) -> Optional[WeightFunction]:
    """Construct the per-edge WeightFunction from CLI flags, or None."""
    if not args.weighted:
        return None
    if args.weight == "exp_product":
        return ExpProductWeight(beta=args.beta, ell_trust=args.ell)
    if args.weight == "sigmoid":
        return SigmoidWeight(
            eta_topo=args.eta_topo, eta_spatial=args.eta_spatial, bias=args.bias
        )
    raise ValueError(f"unknown --weight {args.weight!r}")


def _weighted_dirname(args) -> str:
    """Descriptive subfolder name for a --weighted run, encoding its parameters.

    Keeps each weighting configuration's log, diagnostics, tree PNGs, and CSVs
    isolated from the unweighted baseline and from other parameter settings.
    """
    if args.weight == "exp_product":
        return f"weighted_exp_product_b{args.beta:g}_l{args.ell:g}"
    return (f"weighted_sigmoid_et{args.eta_topo:g}"
            f"_es{args.eta_spatial:g}_b{args.bias:g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tree-BO bimodal experiment on mirrored Forrester."
    )
    parser.add_argument("--quick", action="store_true",
                        help="3 seeds × 12 rounds (fast sanity check)")
    parser.add_argument("--arms", type=str, default=None,
                        help=f"Comma-separated subset of arms to run "
                             f"(default: all). Choices: {','.join(ARM_NAMES)}")
    parser.add_argument("--tag", type=str, default=None,
                        help="Subfolder under results/ to save outputs into "
                             "(default: results/ directly). Use to keep runs "
                             "with different settings, e.g. kernels, separate.")

    # ── Per-edge weighting (weights.py / weighted_gp.py) ─────────────────────
    parser.add_argument("--weighted", action="store_true",
                        help="Weight the comparison log when refitting the GP "
                             "each round (sigma_e = 1/w(e)); shapes the tree.")
    parser.add_argument("--weight", type=str, default="exp_product",
                        choices=["exp_product", "sigmoid"],
                        help="Weight function to use when --weighted "
                             "(default: exp_product).")
    parser.add_argument("--beta", type=float, default=0.7,
                        help="ExpProductWeight topological decay rate "
                             "(default: 0.7).")
    parser.add_argument("--ell", type=float, default=0.3,
                        help="ExpProductWeight spatial trust radius ell_trust "
                             "(default: 0.3).")
    parser.add_argument("--eta-topo", type=float, default=0.0,
                        help="SigmoidWeight eta_topo (default: 0.0).")
    parser.add_argument("--eta-spatial", type=float, default=1.0,
                        help="SigmoidWeight eta_spatial (default: 1.0).")
    parser.add_argument("--bias", type=float, default=2.0,
                        help="SigmoidWeight bias / frontier ceiling (default: 2.0).")
    parser.add_argument("--dump-weights", action="store_true",
                        help="Log the full per-edge weight table every round "
                             "(default: only on jump rounds). Requires --weighted.")
    args = parser.parse_args()

    arm_names = None
    if args.arms is not None:
        arm_names = [a.strip() for a in args.arms.split(",")]
        unknown = [a for a in arm_names if a not in ARM_NAMES]
        if unknown:
            parser.error(
                f"unknown arm(s): {', '.join(unknown)}. "
                f"Choices: {', '.join(ARM_NAMES)}"
            )

    weight_fn = _build_weight_fn(args)

    # Route outputs: an explicit --tag always wins; otherwise a --weighted run
    # gets its own descriptive subfolder so it never overwrites the unweighted
    # baseline. Everything (log, diagnostics, tree PNGs, CSVs) keys off RESULTS.
    if args.tag:
        RESULTS = RESULTS / args.tag
    elif weight_fn is not None:
        RESULTS = RESULTS / _weighted_dirname(args)

    RESULTS.mkdir(parents=True, exist_ok=True)

    n_seeds, n_rounds = (3, 12) if args.quick else (20, 40)
    _write_run_spec(RESULTS, n_seeds, n_rounds, arm_names, args.tag, weight_fn)

    log_path = RESULTS / "mirrored_bimodal.log"
    with open(log_path, "w") as log_file, contextlib.redirect_stdout(log_file):
        main(n_seeds=n_seeds, n_rounds=n_rounds, arm_names=arm_names,
             weight_fn=weight_fn, dump_weights=args.dump_weights)
    print(f"Log written to {log_path}")
    print(f"Run spec written to {RESULTS / 'run_spec.md'}")
    if weight_fn is not None:
        print(f"Per-edge weighting: {type(weight_fn).__name__}{weight_fn.params}")
