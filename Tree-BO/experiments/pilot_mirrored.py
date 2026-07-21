"""Pilot run: chain designer on the piecewise mirrored Forrester.

Uses run_simulation as-is (chain trajectory, no backtracking) with the
mirrored Forrester as the oracle.  Acceptance criterion: ≥ 90 % of seeds
end with the final incumbent clearly in one basin (|x − 0.5| > 0.1).

If the criterion fails, the valley is too shallow or the trust radius is
too large for clean basin separation — tune before proceeding.

Usage:
    python experiments/pilot_mirrored.py              # 10 seeds × 20 rounds
    python experiments/pilot_mirrored.py --quick      # 10 seeds × 12 rounds
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from bench.mirrored_forrester import (
    mirrored_forrester, basin_of,
    X_PEAK_LEFT, X_PEAK_RIGHT,
    F_GLOBAL, F_PEAK_RIGHT, F_PEAKS, PEAKS,
    dense_grid,
)
from bench.metrics import dual_regret
from baseline import run_simulation, TRUST_RADIUS, WARMUP_ROUNDS

RESULTS = Path(__file__).parent.parent / "results"

BASIN_NAMES = {0: "LEFT (global)", 1: "RIGHT (secondary)"}


def run_pilot(n_seeds: int, n_rounds: int) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    bounds = torch.stack([torch.zeros(1), torch.ones(1)]).to(torch.float64)

    print(f"\nPilot: mirrored Forrester  |  {n_seeds} seeds × {n_rounds} rounds")
    print(f"  TRUST_RADIUS={TRUST_RADIUS}  WARMUP_ROUNDS={WARMUP_ROUNDS}")
    print(f"  Global peak: x={X_PEAK_LEFT:.4f}  f={F_GLOBAL:.4f}")
    print(f"  Secondary:   x={X_PEAK_RIGHT:.4f}  f={F_PEAK_RIGHT:.4f}")
    print(f"  Basin commit threshold: |x − 0.5| > {COMMIT_THRESHOLD}")
    print("─" * 60)

    final_xs:       list[float] = []
    final_basins:   list[int]   = []
    committed:      list[bool]  = []
    all_dual_regret: list[float] = []

    for s in range(n_seeds):
        seed = s * 17 + 3
        tree, log = run_simulation(
            n_rounds, bounds, mirrored_forrester,
            noise_scale=0.1, seed=seed,
        )
        # Final incumbent
        final_x = float(tree.node(tree.active).x[0])
        basin   = basin_of(final_x)
        commit  = abs(final_x - 0.5) > COMMIT_THRESHOLD

        # Dual regret using all visited x in the log
        visited = [rec.incumbent_x for rec in log]
        rl, rr, rm = dual_regret(visited, mirrored_forrester, F_PEAKS, basin_of)

        final_xs.append(final_x)
        final_basins.append(basin)
        committed.append(commit)
        all_dual_regret.append(rm)

        status = "OK " if commit else "FAIL"
        print(
            f"  seed={seed:4d}  x={final_x:.4f}  basin={BASIN_NAMES[basin]:20s}"
            f"  |x-0.5|={abs(final_x-0.5):.3f}  [{status}]"
            f"  dual_regret={rm:.4f}"
        )

    n_committed = sum(committed)
    pct = 100.0 * n_committed / n_seeds
    passed = pct >= 90.0

    print("─" * 60)
    print(f"\nBasin commitment: {n_committed}/{n_seeds} = {pct:.0f}%")
    if passed:
        print("  PASS — ≥ 90 % of runs committed to one basin.")
    else:
        print("  FAIL — < 90 % committed.  Tune COMMIT_THRESHOLD, valley depth,")
        print("         or TRUST_RADIUS before proceeding.")

    left_wins  = sum(1 for b in final_basins if b == 0)
    right_wins = sum(1 for b in final_basins if b == 1)
    print(f"\n  Left basin (global):    {left_wins}/{n_seeds}")
    print(f"  Right basin (secondary):{right_wins}/{n_seeds}")
    print(f"  Mean dual regret (final incumbent): {np.mean(all_dual_regret):.4f}")

    _save_plots(final_xs, n_seeds, n_rounds, pct, passed)


def _save_plots(final_xs: list[float], n_seeds: int, n_rounds: int,
                pct: float, passed: bool) -> None:
    X_grid, u_grid = dense_grid(512)
    x_np = X_grid.squeeze().numpy()
    u_np = u_grid.numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left panel: function + final incumbents
    ax1.plot(x_np, u_np, "k-", lw=2, label="u(x)")
    ax1.axvline(X_PEAK_LEFT,  color="#2ca02c", ls="--", lw=1.5,
                label=f"Global peak x={X_PEAK_LEFT:.3f}")
    ax1.axvline(X_PEAK_RIGHT, color="#d62728", ls="--", lw=1.5,
                label=f"Secondary   x={X_PEAK_RIGHT:.3f}")
    ax1.axvline(0.5, color="grey", ls=":", lw=1)
    ax1.axvspan(0.5 - COMMIT_THRESHOLD, 0.5 + COMMIT_THRESHOLD,
                color="gold", alpha=0.2, label=f"No-commit zone |x-0.5|≤{COMMIT_THRESHOLD}")

    for i, fx in enumerate(final_xs):
        col = "#2ca02c" if basin_of(fx) == 0 else "#d62728"
        ax1.axvline(fx, color=col, alpha=0.4, lw=1.0)

    ax1.set_xlabel("x")
    ax1.set_ylabel("u(x)")
    ax1.set_title(f"Mirrored Forrester — {n_seeds} final incumbents")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Right panel: scatter of final x per seed
    seeds = [s * 17 + 3 for s in range(n_seeds)]
    colors = ["#2ca02c" if b == 0 else "#d62728" for b in
              [basin_of(x) for x in final_xs]]
    ax2.scatter(range(n_seeds), final_xs, c=colors, s=80, zorder=4)
    ax2.axhline(0.5, color="grey", ls=":", lw=1, label="Basin boundary")
    ax2.axhspan(0.5 - COMMIT_THRESHOLD, 0.5 + COMMIT_THRESHOLD,
                color="gold", alpha=0.2, label=f"No-commit zone")
    ax2.axhline(X_PEAK_LEFT,  color="#2ca02c", ls="--", lw=1, alpha=0.5)
    ax2.axhline(X_PEAK_RIGHT, color="#d62728", ls="--", lw=1, alpha=0.5)
    ax2.set_xlabel("Seed index")
    ax2.set_ylabel("Final incumbent x")
    status_str = f"PASS ({pct:.0f}%)" if passed else f"FAIL ({pct:.0f}%)"
    ax2.set_title(f"Basin commitment: {status_str}")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(
        f"Pilot: chain trajectory on mirrored Forrester  ·  "
        f"{n_seeds} seeds × {n_rounds} rounds  ·  "
        f"TRUST_RADIUS={TRUST_RADIUS}",
        fontsize=11,
    )
    plt.tight_layout()
    save_path = RESULTS / "pilot_mirrored.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="10 seeds × 12 rounds (faster)")
    args = parser.parse_args()
    run_pilot(n_seeds=10, n_rounds=12 if args.quick else 20)
