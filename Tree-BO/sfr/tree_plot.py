"""Per-round 2-D maps for the SFR runs — scripted A->B or dynamically branched.

Two panels per round, side by side over the normalised [0, 1]^2 domain:

  left   the FITTED GP posterior mean (what the model believes this round) —
         this is the object the weighting layer is trying to keep honest.
  right  the TRUE SFR utility u*(x) for this flip — the ground truth the model
         is being misled about after the fork.

Both panels carry the same tree overlay so belief and truth line up point for
point: winner nodes coloured by basin (A vs B), loser (unselected) nodes grey,
the current incumbent as a white star, the true per-basin optima as cyan ✕, the
x0 = 0.5 basin split as a dashed line, and every branch switch drawn as a black
dashed arrow from the abandoned node to the resumed one.

Branch switches come from two sources. Dynamic runs (``sfr.dynamic_loop``)
record each policy jump in the log, so the arrows are read off ``jump_from`` /
``jump_target`` directly and there may be several. Scripted runs
(``sfr.scripted_loop``) have no such record, so the single fork is inferred from
the tree instead.

Unlike the camel maps this reconstructs per-round state from ``tree.edges``
(each round contributes one winner + two losers at ``edge.round``), not from
node-id arithmetic: the scripted fork inserts a B-node that breaks the camel
"3 nodes per round" id stride, but the edge log is immune to that.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from sfr.oracle import BOUNDS, basin_optima, utility

_C_BASIN = {0: "#2a78d6", 1: "#e34948"}   # A = blue, B = red
_C_LOSER = "#9aa0a6"                        # grey: unselected nodes
_C_FORK = "#000000"                        # black: scripted fork arrow
_C_OPT = "#00c2d6"                          # cyan: true per-basin optima
_C_SPLIT = "#555555"                        # basin split line
_SPLIT_VALUE = 0.5

_GRID_N = 90        # contour resolution for both panels
_OPT_GRID = 201     # per-axis grid for the true per-basin optima markers


def _true_contour(flip: float):
    """(X0, X1, U) numpy arrays of the true utility on a dense [0,1]^2 grid."""
    xs = torch.linspace(0.0, 1.0, _GRID_N, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    u = utility(flip)(grid).reshape(_GRID_N, _GRID_N)
    return gx.numpy(), gy.numpy(), u.numpy()


def _posterior_mean(model):
    """(X0, X1, M) of the GP posterior mean, or None if no model this round."""
    if model is None:
        return None
    xs = torch.linspace(0.0, 1.0, _GRID_N, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    with torch.no_grad():
        m = model.posterior(grid).mean.squeeze(-1).reshape(_GRID_N, _GRID_N)
    return gx.numpy(), gy.numpy(), m.numpy()


def _round_state(tree, r: int):
    """Reconstruct the tree as of round ``r`` from the edge log.

    Returns (visible, winner_ids, loser_ids, fork) where ``fork`` is
    (root_id, b_id) once a B-node (a non-root child of the root) exists among the
    visible nodes, else None.
    """
    winner_ids: set[int] = set()
    loser_ids: set[int] = set()
    for e in tree.edges:
        if e.round <= r:
            winner_ids.add(e.winner)
            loser_ids.add(e.loser)

    # Pull in every ancestor so parents/checkpoints (incl. the fork B-node and
    # the root) are visible even though they never appear as a winner/loser.
    visible: set[int] = set()
    for nid in winner_ids | loser_ids:
        cur = nid
        while cur is not None and cur not in visible:
            visible.add(cur)
            cur = tree.node(cur).parent

    root_ids = [nid for nid in visible if tree.node(nid).parent is None]
    fork = None
    if root_ids:
        root_id = root_ids[0]
        b_children = [
            nid for nid in visible
            if tree.node(nid).parent == root_id and nid != root_id
        ]
        # The root's own first winner descends from it directly too; the fork
        # B-node is the *second* such child (added by the scripted fork).
        if len(b_children) >= 2:
            fork = (root_id, max(b_children))
    return visible, winner_ids, loser_ids, fork


def _basin(x) -> int:
    return 0 if float(x[0]) <= _SPLIT_VALUE else 1


def _jump_arrows(tree, log, r):
    """[(from_x, to_x)] for every policy jump fired up to round ``r``.

    Dynamic runs (``sfr.dynamic_loop``) record the decision explicitly, so the
    arrows are read straight off the log — no node-id inference needed, and a
    run may jump any number of times. Empty for scripted runs, which fall back
    to the single-fork inference in ``_round_state``.
    """
    arrows = []
    for rec in log[: r + 1]:
        src, dst = getattr(rec, "jump_from", None), getattr(rec, "jump_target", None)
        if src is not None and dst is not None:
            arrows.append((tree.node(src).x, tree.node(dst).x))
    return arrows


def _draw_arrow(ax, src_x, dst_x) -> None:
    """Dashed black branch-switch arrow src -> dst, with an X at the source."""
    ax.annotate("", xy=(dst_x[0], dst_x[1]), xytext=(src_x[0], src_x[1]),
                arrowprops=dict(arrowstyle="-|>", color=_C_FORK, lw=2.0,
                                linestyle=(0, (4, 2)), shrinkA=5, shrinkB=8),
                zorder=7)
    ax.scatter([src_x[0]], [src_x[1]], marker="X", s=70, color=_C_FORK, zorder=7)


def _draw_tree(ax, tree, log, r, optima):
    """Overlay the round-r tree, incumbent, optima and split line onto ax.

    ``optima`` is a precomputed list of (x0, x1) true per-basin optima so the
    dense optima grid is not recomputed per panel/round.
    """
    visible, winner_ids, loser_ids, fork = _round_state(tree, r)

    # Edges: winner-path edges coloured by the child's basin; loser stubs grey.
    for nid in visible:
        node = tree.node(nid)
        if node.parent is None or node.parent not in visible:
            continue
        p = tree.node(node.parent)
        if nid in winner_ids:
            col, lw, z, a = _C_BASIN[_basin(node.x)], 2.0, 4, 1.0
        else:
            col, lw, z, a = _C_LOSER, 0.6, 2, 0.6
        ax.plot([p.x[0], node.x[0]], [p.x[1], node.x[1]],
                color=col, lw=lw, alpha=a, zorder=z)

    # Loser (unselected) nodes — grey.
    losers = [nid for nid in loser_ids if nid in visible]
    if losers:
        ax.scatter([tree.node(n).x[0] for n in losers],
                   [tree.node(n).x[1] for n in losers],
                   s=16, color=_C_LOSER, alpha=0.75, zorder=3)

    # Winner nodes — coloured by basin.
    for b in (0, 1):
        ids = [n for n in winner_ids if n in visible and _basin(tree.node(n).x) == b]
        if ids:
            ax.scatter([tree.node(n).x[0] for n in ids],
                       [tree.node(n).x[1] for n in ids],
                       s=42, color=_C_BASIN[b], edgecolors="white", lw=0.6, zorder=6)

    # Branch switches: every policy jump so far (dynamic runs), else the single
    # scripted fork root -> B once it exists.
    arrows = _jump_arrows(tree, log, r)
    if arrows:
        for src_x, dst_x in arrows:
            _draw_arrow(ax, src_x, dst_x)
    elif fork is not None:
        _draw_arrow(ax, tree.node(fork[0]).x, tree.node(fork[1]).x)

    # Incumbent (posterior-argmax) — white star.
    inc = log[r].best_so_far_x
    if inc is not None:
        ax.scatter(inc[0], inc[1], marker="*", s=240, facecolor="white",
                   edgecolors="black", lw=1.0, zorder=9)

    # True per-basin optima — cyan ✕.
    for ox, oy in optima:
        ax.scatter(ox, oy, marker="x", s=70, color=_C_OPT, lw=1.8, zorder=8)

    # Basin split.
    ax.axvline(_SPLIT_VALUE, color=_C_SPLIT, ls="--", lw=1.0, alpha=0.7, zorder=1)

    ax.set_xlim(float(BOUNDS[0, 0]), float(BOUNDS[1, 0]))
    ax.set_ylim(float(BOUNDS[0, 1]), float(BOUNDS[1, 1]))
    ax.set_xlabel("x0 (basin axis)")
    ax.set_ylabel("x1 (ridge axis)")


def _legend_handles(has_jump: bool):
    handles = [
        Line2D([], [], marker="o", ls="", color=_C_BASIN[0], markeredgecolor="white",
               markersize=7, label="winner (basin A)"),
        Line2D([], [], marker="o", ls="", color=_C_BASIN[1], markeredgecolor="white",
               markersize=7, label="winner (basin B)"),
        Line2D([], [], marker="o", ls="", color=_C_LOSER, markersize=6, label="unselected"),
        Line2D([], [], marker="*", ls="", markerfacecolor="white",
               markeredgecolor="black", markersize=13, label="incumbent"),
        Line2D([], [], marker="x", ls="", color=_C_OPT, markersize=8, label="true optimum"),
    ]
    if has_jump:
        handles.append(Line2D([], [], color=_C_FORK, ls=(0, (4, 2)), lw=2.0,
                              marker=">", markersize=6, label="branch switch"))
    return handles


def plot_round(tree, log, r, flip, true_contour, optima, out_path: Path,
               arm: str = "weighted") -> None:
    """Write one two-panel round_XX.png: GP posterior mean | true utility."""
    rec = log[r]
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    post = _posterior_mean(rec.model)
    if post is not None:
        X0, X1, M = post
        cf = axl.contourf(X0, X1, M, levels=30, cmap="viridis", alpha=0.85)
        fig.colorbar(cf, ax=axl, fraction=0.046, pad=0.04)
        axl.set_title("GP posterior mean")
    else:
        axl.text(0.5, 0.5, "no model yet", ha="center", va="center",
                 transform=axl.transAxes, fontsize=12, color="gray")
        axl.set_title("GP posterior mean")
    _draw_tree(axl, tree, log, r, optima)

    X0, X1, U = true_contour
    cf = axr.contourf(X0, X1, U, levels=30, cmap="magma", alpha=0.85)
    fig.colorbar(cf, ax=axr, fraction=0.046, pad=0.04)
    axr.set_title("true utility  u*(x)")
    _draw_tree(axr, tree, log, r, optima)

    _, _, _, fork = _round_state(tree, r)
    arrows = _jump_arrows(tree, log, r)
    diag = rec.diagnostics or {}
    subtitle = (f"round {r:02d}  ·  phase={rec.phase}  ·  active basin="
                f"{'A' if rec.active_basin == 0 else 'B'}")
    if rec.jump_target is not None:
        subtitle += (f"  ·  JUMP[{rec.jump_criterion}] "
                     f"{rec.jump_from}->{rec.jump_target}")
    elif not any(getattr(x, "jump_target", None) is not None for x in log):
        # Scripted run — no jump records anywhere, so report the fork flag.
        subtitle += f"  ·  forked={rec.forked}"
    if diag:
        subtitle += (f"\nforeign edges={diag.get('n_foreign')}  "
                     f"w_foreign[min/med/max]="
                     f"{diag.get('w_foreign_min'):.2f}/{diag.get('w_foreign_median'):.2f}/"
                     f"{diag.get('w_foreign_max'):.2f}  silenced={diag.get('n_silenced')}  "
                     f"fit_ok={diag.get('fit_ok')}"
                     f"\nlineage edges={diag.get('n_lineage')}  "
                     f"w_lineage[min/med/max]="
                     f"{diag.get('w_lineage_min', float('nan')):.2f}/"
                     f"{diag.get('w_lineage_median', float('nan')):.2f}/"
                     f"{diag.get('w_lineage_max', float('nan')):.2f}  "
                     f"silenced={diag.get('n_silenced_lineage')}  "
                     f"sigma_med={diag.get('sigma_median_lineage', float('nan')):.2f}")
    fig.suptitle(f"SFR {arm} · flip={flip}  ·  {subtitle}", fontsize=11)
    fig.legend(handles=_legend_handles(bool(arrows) or fork is not None), fontsize=8,
               loc="lower center", ncol=6, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out_path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def plot_all_rounds(tree, log, flip, out_dir: Path, arm: str = "weighted") -> None:
    """Write round_XX.png for every round of one (flip, seed) weighted run.

    The true-utility contour and the per-basin optima are computed once and
    reused across every round (they depend only on ``flip``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    true_contour = _true_contour(flip)
    optima = [(float(x_star[0]), float(x_star[1]))
              for _, (x_star, _) in basin_optima(flip, per_axis=_OPT_GRID).items()]
    for r in range(len(log)):
        plot_round(tree, log, r, flip, true_contour, optima,
                   out_dir / f"round_{r:02d}.png", arm=arm)
