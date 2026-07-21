"""2-D design-space tree maps for the camel staged runs.

Colour scheme (per user request):
  * Unselected (loser) nodes are grey.
  * The selected trajectory is split into BRANCHES — one per contiguous run of
    winners between backtrack jumps — and each branch gets its own colour.
  * Every jump is drawn as a black dashed arrow from the abandoned branch head
    to the jump target, labelled with the round it fired.

Branch colours use a fixed-order, CVD-validated categorical theme (a subset of
the dataviz reference palette; worst adjacent CVD dE 24.2 in light mode). Colour
is never the only cue: a legend names each branch and the marker shapes differ.

Two artifacts, both drawn in the (x1, x2) plane over a true-utility contour:

  plot_tree_rounds  — one round_XX.png per round for a single seed.
  plot_tree_grid    — one figure, one subplot per seed (final trees).

Per-round state is reconstructed from the final tree + log: exactly three
candidate nodes are appended per round (after root id 0), so a node's creation
round is (id - 1) // 3.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from camel2d.camel import BOUNDS, X_OPTIMA, PARAM_NAMES, dense_grid

# Fixed-order categorical theme (blue, red, violet, orange, green, magenta) —
# high-contrast against the grey->white utility contour.
BRANCH_COLORS = ["#2a78d6", "#e34948", "#4a3aa7", "#eb6834", "#008300", "#e87ba4"]
_C_LOSER = "#9aa0a6"      # grey: unselected nodes
_C_JUMP = "#000000"       # black: jump arrows / labels (distinct from branches)
_C_OPT = "#00c2d6"        # cyan: true optima


def round_created(node_id: int) -> int:
    """Round a node was added (root id 0 -> -1; then 3 candidates per round)."""
    return -1 if node_id == 0 else (node_id - 1) // 3


def _branch_color(b: int) -> str:
    return BRANCH_COLORS[b % len(BRANCH_COLORS)]


def _contour():
    """Precompute (X0, X1, Uc) numpy arrays with the utility floor clipped."""
    X0, X1, U = dense_grid(200)
    Un = U.numpy()
    Uc = np.clip(Un, Un.max() - 8.0, Un.max())
    return X0.numpy(), X1.numpy(), Uc


def _winner_branches(tree, log, upto_round: int):
    """Assign each winner node (rounds 0..upto_round) a branch index.

    Branch index starts at 0 and increments on every round that jumped, so the
    winners between consecutive jumps share a colour. Returns
    (winner_branch: {node_id: branch}, jumps: [(round, from_id, target_id)],
     x_to_id).
    """
    x_to_id = {tree.node(nid).x: nid for nid in tree.nodes}
    winner_branch: dict[int, int] = {}
    jumps: list[tuple[int, int, int]] = []
    b = 0
    for r in range(upto_round + 1):
        rec = log[r]
        if rec.jumped and r > 0 and rec.jump_target is not None:
            prev_id = x_to_id[log[r - 1].active_x]
            jumps.append((r, prev_id, rec.jump_target))
            b += 1
        winner_branch[x_to_id[rec.active_x]] = b
    return winner_branch, jumps, x_to_id


def _frame(ax, tree, log, r, contour, n_rounds, show_legend=True):
    """Draw the tree as of round r onto ax."""
    X0, X1, Uc = contour
    ax.contourf(X0, X1, Uc, levels=30, cmap="bone", alpha=0.55)

    winner_branch, jumps, x_to_id = _winner_branches(tree, log, r)
    visible = [nid for nid in tree.nodes if round_created(nid) <= r]
    vset = set(visible)

    # Edges: coloured by the child winner's branch; grey stubs to losers.
    for nid in visible:
        node = tree.node(nid)
        if node.parent is None or node.parent not in vset:
            continue
        p = tree.node(node.parent)
        if nid in winner_branch:
            col, lw, z, a = _branch_color(winner_branch[nid]), 2.0, 4, 1.0
        else:
            col, lw, z, a = _C_LOSER, 0.6, 2, 0.6
        ax.plot([p.x[0], node.x[0]], [p.x[1], node.x[1]],
                color=col, lw=lw, alpha=a, zorder=z)

    # Unselected (loser) nodes — grey.
    losers = [nid for nid in visible if nid not in winner_branch and nid != 0]
    if losers:
        ax.scatter([tree.node(n).x[0] for n in losers],
                   [tree.node(n).x[1] for n in losers],
                   s=16, color=_C_LOSER, alpha=0.75, zorder=3)

    # Winner nodes — coloured by branch.
    max_b = max(winner_branch.values()) if winner_branch else 0
    for b in range(max_b + 1):
        ids = [nid for nid, bb in winner_branch.items() if bb == b and nid in vset]
        if not ids:
            continue
        ax.scatter([tree.node(n).x[0] for n in ids],
                   [tree.node(n).x[1] for n in ids],
                   s=42, color=_branch_color(b), edgecolors="white", lw=0.6, zorder=6)

    # Jump arrows (cumulative up to round r), each labelled with its round.
    for jr, prev_id, tgt_id in jumps:
        p, t = tree.node(prev_id).x, tree.node(tgt_id).x
        ax.annotate("", xy=(t[0], t[1]), xytext=(p[0], p[1]),
                    arrowprops=dict(arrowstyle="-|>", color=_C_JUMP, lw=2.0,
                                    linestyle=(0, (4, 2)), shrinkA=5, shrinkB=8),
                    zorder=7)
        ax.scatter([p[0]], [p[1]], marker="X", s=70, color=_C_JUMP, zorder=7)
        ax.text((p[0] + t[0]) / 2, (p[1] + t[1]) / 2, f"jump r{jr}",
                color=_C_JUMP, fontsize=7, fontweight="bold", ha="center", va="bottom",
                zorder=8, bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                    ec="none", alpha=0.7))

    # Current incumbent — white star, black edge (shape distinguishes it from
    # the red branch colour).
    ax.scatter(log[r].active_x[0], log[r].active_x[1], marker="*", s=240,
               facecolor="white", edgecolors="black", lw=1.0, zorder=9)

    # True optima.
    for ox, oy in X_OPTIMA:
        ax.scatter(ox, oy, marker="x", s=70, color=_C_OPT, lw=1.8, zorder=8)

    ax.set_xlim(BOUNDS[0, 0], BOUNDS[1, 0])
    ax.set_ylim(BOUNDS[0, 1], BOUNDS[1, 1])
    ax.set_xlabel(PARAM_NAMES[0])
    ax.set_ylabel(PARAM_NAMES[1])

    if show_legend:
        ax.legend(handles=_legend_handles(max_b, bool(jumps)),
                  fontsize=7, loc="upper right", framealpha=0.85)
    return max_b, bool(jumps)


def _legend_handles(max_b: int, has_jumps: bool):
    handles = [
        Line2D([], [], marker="o", ls="", color=_branch_color(b),
               markeredgecolor="white", markersize=7,
               label=f"branch {b}" + (" (start)" if b == 0 else ""))
        for b in range(max_b + 1)
    ]
    handles.append(Line2D([], [], marker="o", ls="", color=_C_LOSER,
                          markersize=6, label="unselected"))
    handles.append(Line2D([], [], marker="*", ls="", markerfacecolor="white",
                          markeredgecolor="black", markersize=13, label="incumbent"))
    handles.append(Line2D([], [], marker="x", ls="", color=_C_OPT, markersize=8,
                          label="optimum"))
    if has_jumps:
        handles.append(Line2D([], [], color=_C_JUMP, ls=(0, (4, 2)), lw=2.0,
                              marker=">", markersize=6, label="jump"))
    return handles


def plot_tree_rounds(tree, log, out_dir: Path, seed: int, stage: str) -> None:
    """Write one round_XX.png per round for a single seed's tree."""
    out_dir.mkdir(parents=True, exist_ok=True)
    contour = _contour()
    n_rounds = len(log)
    for r in range(n_rounds):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        _frame(ax, tree, log, r, contour, n_rounds, show_legend=True)
        ax.set_title(f"{stage}  seed={seed}  round {r:02d}  "
                     f"phase={log[r].phase}  jumped={log[r].jumped}")
        fig.tight_layout()
        fig.savefig(out_dir / f"round_{r:02d}.png", dpi=90, bbox_inches="tight")
        plt.close(fig)


def plot_tree_grid(runs: list[dict], out_path: Path, stage: str, n_rounds: int) -> None:
    """One subplot per seed: each seed's final tree in design space."""
    contour = _contour()
    n = len(runs)
    ncols = min(5, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.2 * nrows),
                             squeeze=False)
    max_b_all = 0
    any_jumps = False
    for i, run in enumerate(runs):
        ax = axes[i // ncols][i % ncols]
        tree, log, seed = run["tree"], run["log"], run["seed"]
        mb, hj = _frame(ax, tree, log, len(log) - 1, contour, n_rounds, show_legend=False)
        max_b_all = max(max_b_all, mb)
        any_jumps = any_jumps or hj
        ax.set_title(f"seed={seed}  jumps={run['jumps']}", fontsize=9)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.legend(handles=_legend_handles(max_b_all, any_jumps),
               fontsize=9, loc="upper right", ncol=1, framealpha=0.9)
    fig.suptitle(f"{stage} — final tree per seed  ({n_rounds} rounds)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 0.94, 0.97))
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
