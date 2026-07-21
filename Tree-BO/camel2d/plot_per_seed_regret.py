"""Plot per-seed regret curves from a tag's regret.csv (no re-running sims).

One thin line per seed (coloured by a seed colorbar, since a 20-entry legend is
unreadable), with the across-seed mean overlaid in bold. Log y-scale to match
the summary regret plots.

    python camel2d/plot_per_seed_regret.py                 # all tags in results/
    python camel2d/plot_per_seed_regret.py chain_v1 wt_v1  # specific tags
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

RESULTS = Path(__file__).parent / "results"


def plot_per_seed(csv_path: Path, out_path: Path) -> None:
    df = pd.read_csv(csv_path)
    seeds = sorted(df["seed"].unique())
    stage = df["stage"].iloc[0] if "stage" in df else out_path.parent.name

    norm = mcolors.Normalize(vmin=min(seeds), vmax=max(seeds))
    cmap = cm.viridis

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for s in seeds:
        sub = df[df["seed"] == s].sort_values("round")
        ax.plot(sub["round"], sub["best_regret"],
                color=cmap(norm(s)), lw=1.0, alpha=0.7, zorder=2)

    mean = df.groupby("round")["best_regret"].mean()
    ax.plot(mean.index, mean.values, color="#d62728", lw=2.6, zorder=4,
            label="mean across seeds")

    ax.set_yscale("log")
    ax.set_xlabel("round")
    ax.set_ylabel("best simple regret  (f* − best f)")
    ax.set_title(f"{stage} — per-seed regret  ({len(seeds)} seeds)")
    ax.legend(loc="upper right")

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="seed")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# Fixed-order categorical colours (blue, red, green) — CVD-safe on white.
_OVERLAY_COLORS = ["#2a78d6", "#e34948", "#008300", "#eb6834", "#4a3aa7"]


def plot_overlay(tags: list[str], out_path: Path) -> None:
    """Mean regret for several tags on one axis, with ±1 std bands."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, tag in enumerate(tags):
        csv_path = RESULTS / tag / "regret.csv"
        if not csv_path.exists():
            print(f"[overlay] {tag}: no regret.csv — skipped")
            continue
        df = pd.read_csv(csv_path)
        stage = df["stage"].iloc[0] if "stage" in df else tag
        mean = df.groupby("round")["best_regret"].mean()
        color = _OVERLAY_COLORS[i % len(_OVERLAY_COLORS)]
        ax.plot(mean.index, mean.values, color=color, lw=2.4, zorder=4,
                label=f"{stage} ({tag})")
    ax.set_yscale("log")
    ax.set_xlabel("round")
    ax.set_ylabel("best simple regret  (f* − best f)")
    ax.set_title("Six-Hump Camel — mean regret by stage")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--overlay":
        tags = args[1:] or ["chain_v1", "bt_v1", "wt_v1"]
        out = RESULTS / "comparison_regret.png"
        plot_overlay(tags, out)
        print(f"[overlay] wrote {out}")
        return

    tags = args
    if not tags:
        tags = sorted(p.parent.name for p in RESULTS.glob("*/regret.csv"))
    for tag in tags:
        csv_path = RESULTS / tag / "regret.csv"
        if not csv_path.exists():
            print(f"[{tag}] no regret.csv — skipped")
            continue
        out_path = RESULTS / tag / "regret_per_seed.png"
        plot_per_seed(csv_path, out_path)
        print(f"[{tag}] wrote {out_path}")


if __name__ == "__main__":
    main()
