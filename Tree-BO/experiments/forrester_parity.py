"""Parity check: tree-based loop (Arm A) vs flat vanilla PBO (Arm B).

Both arms share:
  - Same PairwiseGP, same qLogNoisyExpectedImprovement acquisition
  - Same trust radius (TRUST_RADIUS) and warm-up schedule (WARMUP_ROUNDS)
  - Same probit oracle and identical seeds
  - Same virtual root node in the GP datapoints tensor

The ONLY difference is the data-management layer:
  Arm A  uses the Tree class + immutable edge log (branch_tree.py)
  Arm B  uses a flat Python list of (winner_idx, loser_idx) pairs

Expected outcome: indistinguishable curves, confirming that the tree
bookkeeping does not alter the optimisation trajectory at this phase
(before topological weights are introduced).

Usage:
    python experiments/forrester_parity.py            # full run
    python experiments/forrester_parity.py --quick    # 3 seeds × 12 rounds
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from typing import Optional

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch import Tensor
from botorch.models import PairwiseGP
from botorch.acquisition import qLogNoisyExpectedImprovement
from botorch.exceptions.errors import ModelFittingError
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from bench.forrester import forrester, F_GLOBAL, dense_grid
from bench.metrics import simple_regret, rank_correlation
from baseline import (
    RoundRecord, TRUST_RADIUS, WARMUP_ROUNDS,
    _random_candidates, _propose_candidates, _fit_pairwise_gp, _tree_to_model_inputs,
    make_probit_oracle, run_simulation,
)

RESULTS = Path(__file__).parent.parent / "results"


# ---------------------------------------------------------------------------
# Per-round diagnostic plot (Arm A only)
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
        train_u_np = forrester(train_x_t.unsqueeze(-1)).cpu().numpy()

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
        f"Arm A  |  seed={seed}  |  round {r}"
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

    def _mark_candidates(ax):
        for i, cx in enumerate(cand_x):
            color = "#2ca02c" if i == choice else "#d62728"
            ls = "--" if i == choice else ":"
            lw = 1.5 if i == choice else 1.2
            ax.axvline(cx, color=color, lw=lw, ls=ls, alpha=0.85)

    # ── Panel 1: Ground truth ────────────────────────────────────────────────
    _shade_trust(ax1)
    ax1.plot(x_grid, u_true_np, "k--", lw=1.5, alpha=0.6, label="True f(x)")
    ax1.scatter(train_x_np, train_u_np, s=18, color="grey", zorder=4,
                label="Observed pts (true utility)")
    loser_labeled = False
    for i, cx in enumerate(cand_x):
        u_c = forrester(torch.tensor([[cx]], dtype=torch.float64)).item()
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
    ax3.plot(x_grid, acq_vals, color="#3a7ebf", lw=2, label="NEI (q=1 proxy)")
    _mark_candidates(ax3)
    ax3.set_ylabel("Acquisition value")
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(True, alpha=0.3)

    # ── Panel 4: Tree structure ───────────────────────────────────────────────
    all_nodes = tree.nodes
    winner_path = set(tree.ancestors(tree.active))
    max_depth = max(n.depth for n in all_nodes.values())

    # Edges first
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

    # Nodes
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

    ax4.set_yticks(range(max_depth + 1))
    ax4.set_yticklabels(["root"] + [f"r={i}" for i in range(max_depth)])
    ax4.invert_yaxis()
    ax4.set_xlabel("x")
    ax4.set_ylabel("Round")
    ax4.legend(fontsize=8, loc="upper right")
    ax4.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(plot_dir / f"round_{r:02d}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Arm A — tree-based (delegates entirely to run_simulation)
# ---------------------------------------------------------------------------

def run_arm_a(
    n_rounds: int, bounds: Tensor, seed: int
) -> tuple[list[RoundRecord], PairwiseGP]:
    plot_dir = RESULTS / "diagnostics" / f"seed_{seed:04d}"
    plot_dir.mkdir(parents=True, exist_ok=True)

    def _callback(r, model, candidates, choice, proposal_center, trust_radius, bounds, tree):
        _plot_round(r, model, candidates, choice,
                    proposal_center, trust_radius, bounds, tree, seed, plot_dir)

    tree, log = run_simulation(
        n_rounds, bounds, forrester, noise_scale=0.1, seed=seed,
        round_callback=_callback,
    )
    datapoints, comparisons = _tree_to_model_inputs(tree)
    model = _fit_pairwise_gp(datapoints, comparisons, run_seed=seed, round_idx=n_rounds)
    if model is None:
        raise ModelFittingError("Final Arm A model fit failed after all retries.")
    return log, model


# ---------------------------------------------------------------------------
# Arm B — flat vanilla PBO (no Tree, identical GP inputs to Arm A)
# ---------------------------------------------------------------------------

def run_arm_b(
    n_rounds: int, bounds: Tensor, seed: int
) -> tuple[list[RoundRecord], PairwiseGP]:
    """Same loop as Arm A but stores comparisons in a plain Python list.

    The GP datapoints tensor starts with the same virtual root at the center
    (index 0, no comparisons) so that the PairwiseGP receives numerically
    identical inputs to Arm A's fit_model — the parity is exact.
    """
    rng = torch.Generator()
    rng.manual_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    oracle = make_probit_oracle(forrester, 0.1, rng)

    center = ((bounds[0] + bounds[1]) / 2).to(torch.float64)
    # Mirror Arm A: root at index 0, never appears in a comparison.
    all_x: list[Tensor] = [center.clone()]
    all_comps: list[tuple[int, int]] = []

    active_x = center.clone()
    model: PairwiseGP | None = None
    log: list[RoundRecord] = []

    for r in range(n_rounds):
        if r < WARMUP_ROUNDS or model is None:
            candidates = _random_candidates(bounds)
        else:
            candidates = _propose_candidates(model, bounds, active_x, TRUST_RADIUS)

        start = len(all_x)
        for i in range(3):
            all_x.append(candidates[i].clone())

        choice = oracle(candidates)
        winner_global = start + choice
        for i in range(3):
            if i != choice:
                all_comps.append((winner_global, start + i))

        active_x = candidates[choice].clone()

        # Refit GP on the same tensor layout as Arm A's _tree_to_model_inputs
        datapoints = torch.stack(all_x)                              # (1+3r, d)
        comparisons = torch.tensor(all_comps, dtype=torch.long)      # (2r, 2)
        fitted = _fit_pairwise_gp(datapoints, comparisons, run_seed=seed, round_idx=r)
        if fitted is not None:
            model = fitted

        log.append(RoundRecord(
            round=r,
            candidates=candidates.clone(),
            choice=choice,
            incumbent_x=tuple(active_x.tolist()),
        ))

    return log, model


# ---------------------------------------------------------------------------
# Per-seed metric helpers
# ---------------------------------------------------------------------------

def _regret_curve(log: list[RoundRecord]) -> np.ndarray:
    return np.array([
        simple_regret(rec.incumbent_x, forrester, F_GLOBAL)
        for rec in log
    ])


def _spearman(model: PairwiseGP) -> float:
    X_grid, u_true = dense_grid(256)
    with torch.no_grad():
        mu = model.posterior(X_grid).mean.squeeze(-1).cpu()
    return rank_correlation(mu, u_true)


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------

def main(n_seeds: int, n_rounds: int) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    bounds = torch.stack([torch.zeros(1), torch.ones(1)]).to(torch.float64)

    regret = {arm: np.zeros((n_seeds, n_rounds)) for arm in ("A_tree", "B_flat")}
    spearman = {arm: np.zeros(n_seeds) for arm in ("A_tree", "B_flat")}

    runners = {
        "A_tree": run_arm_a,
        "B_flat": run_arm_b,
    }

    for s in range(n_seeds):
        seed = s * 17 + 3   # well-spread seeds away from 0, 1, 2, ...
        print(f"\nSeed {s+1:02d}/{n_seeds}  (seed={seed})", flush=True)

        for arm, fn in runners.items():
            print(f"  {arm} ...", end=" ", flush=True)
            log, model = fn(n_rounds, bounds, seed)
            regret[arm][s] = _regret_curve(log)
            spearman[arm][s] = _spearman(model)
            print(
                f"regret={regret[arm][s, -1]:.3f}  ρ={spearman[arm][s]:.3f}",
                flush=True,
            )

    rounds = np.arange(n_rounds)

    # ── Regret CSV ──────────────────────────────────────────────────────────
    rows = []
    for arm in ("A_tree", "B_flat"):
        mu = regret[arm].mean(0)
        se = regret[arm].std(0) / np.sqrt(n_seeds)
        for r in rounds:
            rows.append(dict(round=int(r), arm=arm, mean_regret=mu[r], se_regret=se[r]))
    df_regret = pd.DataFrame(rows)
    df_regret.to_csv(RESULTS / "forrester_parity_regret.csv", index=False)

    # ── Spearman CSV ────────────────────────────────────────────────────────
    sp_rows = []
    for arm in ("A_tree", "B_flat"):
        for v in spearman[arm]:
            sp_rows.append(dict(arm=arm, spearman=float(v)))
    df_sp = pd.DataFrame(sp_rows)
    df_sp.to_csv(RESULTS / "forrester_parity_spearman.csv", index=False)

    # ── PNG ─────────────────────────────────────────────────────────────────
    colours = {"A_tree": "#e07b39", "B_flat": "#3a7ebf"}
    labels  = {"A_tree": "A — tree", "B_flat": "B — flat"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for arm in ("A_tree", "B_flat"):
        mu = regret[arm].mean(0)
        se = regret[arm].std(0) / np.sqrt(n_seeds)
        ax1.plot(rounds, mu, color=colours[arm], lw=2, label=labels[arm])
        ax1.fill_between(rounds, mu - se, mu + se, color=colours[arm], alpha=0.2)

    ax1.set_xlabel("Round")
    ax1.set_ylabel("Simple regret  f* − f(incumbent)")
    ax1.set_title(f"Forrester 1-D  ·  {n_seeds} seeds × {n_rounds} rounds")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale("log")

    ax2.boxplot(
        [spearman["A_tree"], spearman["B_flat"]],
        tick_labels=["A — tree", "B — flat"],
        patch_artist=True,
        boxprops=dict(facecolor="#eeeeee"),
        medianprops=dict(color="black", lw=2),
    )
    ax2.set_ylabel("Final Spearman ρ  (posterior vs ground truth)")
    ax2.set_title("Posterior quality  (round " + str(n_rounds - 1) + ")")
    ax2.grid(True, axis="y", alpha=0.3)

    plt.suptitle(
        "Parity check: tree bookkeeping vs flat list\n"
        "(curves should overlap — tree adds no benefit before topo-weights)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(RESULTS / "forrester_parity.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved {RESULTS}/forrester_parity.png")

    # ── Console summary ──────────────────────────────────────────────────────
    print("\n── Final simple regret  mean ± SE ──")
    for arm in ("A_tree", "B_flat"):
        v = regret[arm][:, -1]
        print(f"  {arm}: {v.mean():.4f} ± {v.std()/np.sqrt(n_seeds):.4f}")

    print("\n── Final Spearman ρ  mean ± SE ──")
    for arm in ("A_tree", "B_flat"):
        v = spearman[arm]
        print(f"  {arm}: {v.mean():.4f} ± {v.std()/np.sqrt(n_seeds):.4f}")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick", action="store_true",
        help="3 seeds × 12 rounds for a fast sanity check",
    )
    args = parser.parse_args()

    if args.quick:
        main(n_seeds=3, n_rounds=12)
    else:
        main(n_seeds=20, n_rounds=40)
