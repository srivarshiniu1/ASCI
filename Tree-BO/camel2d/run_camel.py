"""Run the tree-based preferential BO loop on the 2-D Six-Hump Camel.

Same tree structure as the Forrester Arm-A runs (baseline.run_simulation): a
forced-chain trajectory where each round's winner parents the next three
candidates.  The only differences are the 2-D benchmark, its bounds, and a
trust radius scaled up for the wider domain.

Usage:
    python camel2d/run_camel.py            # 10 seeds × 25 rounds
    python camel2d/run_camel.py --quick    # 3 seeds × 12 rounds
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from baseline import run_simulation
from bench.metrics import simple_regret
from camel2d.camel import (
    six_hump_camel, BOUNDS, PARAM_NAMES, X_OPTIMA, F_GLOBAL, dense_grid,
)

RESULTS = Path(__file__).parent / "results"

# Domain is [−3,3]×[−2,2]; 0.6 half-width ≈ 10–15% of the axes (the Forrester
# runs used 0.3 on [0,1]).  noise_scale is tiny relative to the utility spread
# (~[−163, +1]) so the probit oracle is effectively noiseless.
TRUST_RADIUS_2D = 0.6
NOISE_SCALE = 0.1


def run_all(n_rounds: int, seeds: list[int]) -> tuple[pd.DataFrame, object, list]:
    """Run the tree loop for each seed; return regret DataFrame + one trajectory."""
    rows = []
    tree0 = log0 = None
    for seed in seeds:
        tree, log = run_simulation(
            n_rounds,
            BOUNDS,
            six_hump_camel,
            noise_scale=NOISE_SCALE,
            trust_radius=TRUST_RADIUS_2D,
            seed=seed,
        )
        if tree0 is None:
            tree0, log0 = tree, log
        # Best simple-regret achieved up to and including each round.
        best = float("inf")
        for rec in log:
            best = min(best, simple_regret(rec.incumbent_x, six_hump_camel, F_GLOBAL))
            rows.append({"seed": seed, "round": rec.round, "best_regret": best})
    return pd.DataFrame(rows), tree0, log0


def plot_regret(df: pd.DataFrame, path: Path) -> None:
    """Mean best-regret vs round, with ±1 std band across seeds."""
    agg = df.groupby("round")["best_regret"].agg(["mean", "std"]).reset_index()
    std = agg["std"].fillna(0.0)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(agg["round"], agg["mean"], color="#ff6b35", lw=2, label="mean best regret")
    ax.fill_between(agg["round"], agg["mean"] - std, agg["mean"] + std,
                    color="#ff6b35", alpha=0.2, label="±1 std")
    ax.set_yscale("log")
    ax.set_xlabel("round")
    ax.set_ylabel("simple regret  (f* − best f)")
    ax.set_title("Six-Hump Camel — tree BO convergence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory(tree, log, path: Path) -> None:
    """True-utility contour with the tree nodes and the active trajectory."""
    X0, X1, U = dense_grid(200)
    X0n, X1n, Un = X0.numpy(), X1.numpy(), U.numpy()
    # Corners of the negated camel blow up to ~−163; clip the colour floor so
    # the central six-hump structure and the two optima stay visible.
    Uc = np.clip(Un, Un.max() - 8.0, Un.max())

    fig, ax = plt.subplots(figsize=(8, 6))
    cf = ax.contourf(X0n, X1n, Uc, levels=40, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="true utility (clipped)")

    coords = {nid: node.x for nid, node in tree.nodes.items()}
    lineage = set(tree.ancestors(tree.active))

    # tree edges: lineage highlighted, explored-but-abandoned faded
    for nid, node in tree.nodes.items():
        if node.parent is not None and node.parent in coords:
            p, c = coords[node.parent], node.x
            on_path = nid in lineage and node.parent in lineage
            ax.plot([p[0], c[0]], [p[1], c[1]],
                    color="#ff6b35" if on_path else "#ffffff",
                    lw=2.0 if on_path else 0.6,
                    alpha=1.0 if on_path else 0.4, zorder=3)

    # all nodes
    for nid, x in coords.items():
        ax.scatter(x[0], x[1], s=18, color="#dddddd", alpha=0.7, zorder=4)

    # optima and final incumbent
    for ox, oy in X_OPTIMA:
        ax.scatter(ox, oy, marker="x", s=90, color="cyan", lw=2, zorder=6)
    final = tree.node(tree.active).x
    ax.scatter(final[0], final[1], marker="*", s=260, color="#ff6b35",
               edgecolors="white", lw=0.8, zorder=7, label="final incumbent")

    ax.set_xlim(BOUNDS[0, 0], BOUNDS[1, 0])
    ax.set_ylim(BOUNDS[0, 1], BOUNDS[1, 1])
    ax.set_xlabel(PARAM_NAMES[0])
    ax.set_ylabel(PARAM_NAMES[1])
    ax.set_title("Six-Hump Camel — tree trajectory (× = optima)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="3 seeds × 12 rounds (default: 10 × 25)")
    args = parser.parse_args()

    if args.quick:
        n_rounds, seeds = 12, [0, 1, 2]
    else:
        n_rounds, seeds = 25, list(range(10))

    RESULTS.mkdir(parents=True, exist_ok=True)

    df, tree0, log0 = run_all(n_rounds, seeds)

    df.to_csv(RESULTS / "camel_regret.csv", index=False)
    plot_regret(df, RESULTS / "camel_regret.png")
    plot_trajectory(tree0, log0, RESULTS / "camel_trajectory.png")

    final_regret = df[df["round"] == n_rounds - 1]["best_regret"]
    print(f"Seeds: {len(seeds)}   Rounds: {n_rounds}   F* = {F_GLOBAL:.4f}")
    print(f"Final best regret — mean {final_regret.mean():.4f}, "
          f"min {final_regret.min():.4f}, max {final_regret.max():.4f}")
    print(f"Wrote results to {RESULTS}/")


if __name__ == "__main__":
    main()
