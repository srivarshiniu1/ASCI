"""Per-round 2-D maps for the SFR runs — scripted A->B or dynamically branched.

Four panels per round over the normalised [0, 1]^2 domain:

  top-left      the FITTED GP posterior mean μ(x) (what the model believes this
                round) — the object the weighting layer is trying to keep honest.
  top-right     the TRUE SFR utility u*(x) for this flip — the ground truth the
                model is being misled about after the fork.
  bottom-left   the posterior standard deviation σ(x) — the surface the search
                is exploring.
  bottom-right  the acquisition EI(x) = ``exp(qLogNEI)``, via
                ``backtrack.scoring.ei_over_grid`` on the same 64-per-axis grid
                the backtrack trigger scores on. Not a re-implementation — the
                panel is the decision.

The bottom row answers a question the top row cannot: *why* the acquisition
picked the point it picked. The failure it catches is a **tie**, not a wrong
answer — if μ is flat, σ is a plateau rather than a peak, and EI sits within a
percent of its maximum across most of the domain, the argmax is arbitrary and
the loop is choosing on grid quantisation rather than on the posterior. Each
panel is annotated with the number, and the 1%-of-max tie set is drawn on the
EI panel as a white contour, so its shape (a point, a ridge, or the whole
domain) is visible directly. Those statistics and the tie machinery come from
``sfr.rail_map``, which renders the same three surfaces on their own for a
single hand-picked round; this module is the every-round view of them.

μ, σ and EI share one 64² grid so they can be read against each other point for
point. The true-utility panel keeps its own denser contour grid — it is an
analytic surface, not a model one, and nothing is compared to it cell-by-cell.

Cost: the bottom row adds one posterior evaluation (chunked, μ and σ together)
and one acquisition evaluation per rendered round — the same order as the one
``ei_over_grid`` pass the loop already makes each round for the trigger. It is
charged only where rendering already happens, which is the captured arm alone.
Pass ``show_acquisition=False`` for the old two-panel figure.

All panels carry the same tree overlay so belief, truth and acquisition line up
point for point: winner nodes coloured by basin (A vs B), loser (unselected)
nodes grey,
the current incumbent as a white star, the true per-basin optima as cyan ✕, the
x0 = 0.5 basin split as a dashed line, and every branch switch drawn as a black
dashed arrow from the abandoned node to the resumed one.

Reading the selection
---------------------
The three designs compared *this* round are ringed in black — solid on the one
the oracle chose, dashed on the two it passed over. Everything else grey is a
proposal rejected in some earlier round.

That distinction is the whole point of the rings. Each comparison is between a
node and its own two siblings, never against the rest of the plot, so a grey
dot lying on a bright patch is not evidence that the oracle blundered: it was
almost certainly ranked in a different round against different company. Only
the ringed triple can be judged, and even there the oracle is a *probit* — it
ranks true utility plus N(0, noise_scale²), so on the SFR defaults it picks
something other than the true best of its three about a third of the time.
That is the simulated designer's fallibility, which is the thing being
modelled, not a defect to tune away.

The star is the incumbent: the posterior-argmax over nodes the run has
actually stood on (``run_branching._best_so_far``). It is never placed on a
rejected proposal — a design the designer declined is not a design it holds.

Weights
-------
Each node carries the combined weight ``w = f_topo · g_spatial`` of the
comparison it won, highlighted when ``w < 0.5``. That single number is what
reaches the GP, as ``σ_e = σ_base / w``: 1.00 is a fully trusted comparison,
0.05 is one the fit has all but discarded (σ_e = 20 σ_base). Lineage edges
read 1.00 under the exemption, so a run's own history should be a row of
1.00s — anything else there is the double-discounting bug returning.

The values come from ``diagnostics["w_by_node"]``, recorded during the run,
and are therefore the weights the GP was genuinely fitted with. They are not
recomputed here: ``d_topo`` depends on which nodes are branch points, and a
node becomes one only when its second child is explored, so evaluating round
r against the final tree would report forks that did not exist at round r.
They appear only on rounds captured with ``capture_models=True``.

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
_C_ROUND = "#111111"                        # rings on this round's comparison
_SPLIT_VALUE = 0.5

_GRID_N = 90        # contour resolution for the true-utility panel
_OPT_GRID = 201     # per-axis grid for the true per-basin optima markers
# Model-surface resolution for the mu/sd/EI panels. Matched to
# ``dynamic_loop.BT_GRID_PER_AXIS`` (and to ``rail_map._GRID_N``) on purpose:
# the EI panel is then literally the grid the backtrack trigger scores on
# rather than a prettier rendering of a different one.
_ACQ_GRID_N = 64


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


def _model_surfaces(model, per_axis: int = _ACQ_GRID_N):
    """``dict`` of μ / σ / EI over one shared grid, or None with no model.

    ``sfr.rail_map`` is imported at call time rather than at module scope
    because it imports this module's colour constants and overlay helpers — a
    top-level import here would close the cycle. The dependency genuinely runs
    that way round (rail_map is the specialist built on these primitives), so
    the local import borrows its surfaces back without inverting the layering.

    The statistics come from ``rail_map.surface_stats`` rather than being
    recomputed, so the per-round figure and the hand-picked ``rail_probe``
    figure report the same numbers for the same round by construction.
    """
    if model is None:
        return None
    from backtrack.scoring import ei_over_grid
    from sfr.rail_map import (
        basin_mask, build_grid, posterior_mean_sd, surface_stats,
    )

    X0, X1, flat = build_grid(per_axis)
    mu_f, sd_f = posterior_mean_sd(model, flat)
    ei_f = ei_over_grid(model, flat).numpy()
    shape = (per_axis, per_axis)
    mu, sd, ei = mu_f.reshape(shape), sd_f.reshape(shape), ei_f.reshape(shape)
    # basin_lock=False — run_dynamic_sfr has no basin clip, so the region the
    # loop may propose in is the whole domain and the tie statistics are scoped
    # to it. Reading a basin-locked scripted run is what rail_map is for.
    mask = basin_mask(None, flat).reshape(shape)
    return dict(
        X0=X0, X1=X1, mu=mu, sd=sd, ei=ei, mask=mask,
        argmax=tuple(float(v) for v in flat[int(ei_f.argmax())]),
        stats=surface_stats(X0, X1, mu, sd, ei, mask),
    )


def _round_state(tree, r: int, log=None):
    """Reconstruct the tree as of round ``r`` from the edge log.

    Returns (visible, winner_ids, loser_ids, fork) where ``fork`` is
    (root_id, b_id) once a B-node (a non-root child of the root) exists among the
    visible nodes, else None.

    ``winner_ids`` means *the design the designer selected* — the node the run
    actually moved to — because that is what the caller draws as the search
    trajectory: a thick basin-coloured line and a coloured marker.

    Why it is read off ``log`` and not off the edges
    ------------------------------------------------
    "Winner of some comparison" and "design the designer chose" are the same set
    only under pick-one elicitation. Under rank-three the middle design wins the
    loser-vs-loser comparison — ``c`` beats ``b`` in ``[a, c, b]`` — so deriving
    winners from ``e.winner`` marks *two* nodes per round as selected and draws a
    trajectory branch into ``c``, which the run never visited. ``c`` is a
    rejected proposal that happens to have outranked another rejected proposal.

    Falls back to the edge-derived set when ``log`` is absent or its records
    predate ``winner_id``; that path is exact for pick-mode logs and is what
    every pre-existing figure was drawn with.
    """
    winner_ids: set[int] = set()
    loser_ids: set[int] = set()
    for e in tree.edges:
        if e.round <= r:
            winner_ids.add(e.winner)
            loser_ids.add(e.loser)

    selected = {
        w for rec in (log or [])[: r + 1]
        if (w := getattr(rec, "winner_id", None)) is not None
    }
    if selected:
        # Anything that only ever "won" a loser-vs-loser comparison is a
        # rejected proposal: keep it visible, but as a loser.
        loser_ids |= winner_ids - selected
        winner_ids = selected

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


def _draw_weight_labels(ax, tree, log, r) -> None:
    """Print each node's combined weight ``w = f_topo · g_spatial`` beside it.

    The number is the *combined* weight — the one that actually reaches the GP
    as ``σ_e = σ_base / w`` — not its two factors, so what is shown is the
    trust the fit placed in that comparison. Lineage edges read 1.00 by the
    exemption; foreign ones carry the discount.

    Read off ``diagnostics["w_by_node"]``, captured during the run. Nodes with
    no entry anchor no comparison (a childless loser is only ever an edge's
    *loser*, and an edge is localized at its winner), so there is no weight to
    show and nothing is drawn.
    """
    diag = log[r].diagnostics or {}
    w_by_node = diag.get("w_by_node") or {}
    for nid, entry in w_by_node.items():
        if nid not in tree.nodes:
            continue
        w = entry[0] if isinstance(entry, (tuple, list)) else float(entry)
        x = tree.node(nid).x
        # Weight ~1 means "fully trusted", which is the unremarkable case; the
        # eye should be drawn to what got discounted, so only the muted labels
        # are given a background.
        muted = w < 0.5
        # Proposals pile up against the domain edges, so a fixed offset pushes
        # those labels outside the panel where they overlap the title. Place
        # them back into the plot when the node is within a label's width of a
        # boundary.
        dx = -19.0 if x[0] > 0.93 else 4.5
        dy = -8.5 if x[1] > 0.94 else 4.5
        ax.annotate(
            f"{w:.2f}", xy=(x[0], x[1]), xytext=(dx, dy),
            textcoords="offset points", fontsize=5.6, zorder=10,
            annotation_clip=True,
            color="#111111" if muted else "#3c3c3c",
            fontweight="bold" if muted else "normal",
            bbox=(dict(boxstyle="round,pad=0.12", fc="#fff6b0", ec="none",
                       alpha=0.85) if muted else
                  dict(boxstyle="round,pad=0.1", fc="white", ec="none",
                       alpha=0.55)),
        )


def _draw_current_comparison(ax, tree, log, r) -> None:
    """Ring the three designs compared this round; solid ring on the winner.

    Reads ``winner_id`` / ``loser_ids`` off the round record rather than
    re-deriving the triple from the edge log, so it stays correct on rounds
    where the loop's bookkeeping and the log disagree. Silently draws nothing
    when the record predates those fields.
    """
    rec = log[r]
    win = getattr(rec, "winner_id", None)
    lose = getattr(rec, "loser_ids", None) or ()
    if win is None:
        return

    for nid in lose:
        if nid in tree.nodes:
            x = tree.node(nid).x
            ax.scatter(x[0], x[1], s=150, facecolor="none",
                       edgecolors=_C_ROUND, lw=1.6, ls=(0, (2, 1.5)), zorder=7)
    if win in tree.nodes:
        x = tree.node(win).x
        ax.scatter(x[0], x[1], s=190, facecolor="none",
                   edgecolors=_C_ROUND, lw=2.4, zorder=8)


def _draw_tree(ax, tree, log, r, optima):
    """Overlay the round-r tree, incumbent, optima and split line onto ax.

    ``optima`` is a precomputed list of (x0, x1) true per-basin optima so the
    dense optima grid is not recomputed per panel/round.
    """
    visible, winner_ids, loser_ids, fork = _round_state(tree, r, log)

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

    # THIS round's comparison — the only three points the oracle actually ranked.
    # Without this every loser ever proposed is an identical grey dot, so a grey
    # dot sitting on a bright patch reads as "the oracle passed over the good
    # one" when it is usually just a leftover from a different round: the
    # comparison it lost was against its own two siblings, not against whatever
    # happens to be near it now. Ringing the current triple makes the round's
    # decision the only one on offer, and therefore judgeable.
    _draw_current_comparison(ax, tree, log, r)

    # Per-node combined weight, drawn last so its labels sit above the markers.
    _draw_weight_labels(ax, tree, log, r)

    # Incumbent — best design the run has actually selected (posterior-argmax
    # over visited nodes; see run_branching._best_so_far). White star.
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


def _legend_handles(has_jump: bool, has_acq: bool = False):
    handles = [
        Line2D([], [], marker="o", ls="", color=_C_BASIN[0], markeredgecolor="white",
               markersize=7, label="winner (basin A)"),
        Line2D([], [], marker="o", ls="", color=_C_BASIN[1], markeredgecolor="white",
               markersize=7, label="winner (basin B)"),
        Line2D([], [], marker="o", ls="", color=_C_LOSER, markersize=6, label="unselected"),
        Line2D([], [], marker="*", ls="", markerfacecolor="white",
               markeredgecolor="black", markersize=13, label="incumbent"),
        Line2D([], [], marker="x", ls="", color=_C_OPT, markersize=8, label="true optimum"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none",
               markeredgecolor=_C_ROUND, markeredgewidth=2.0, markersize=11,
               label="this round: chosen"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none",
               markeredgecolor=_C_ROUND, markeredgewidth=1.0, markersize=9,
               label="this round: passed over"),
    ]
    if has_jump:
        handles.append(Line2D([], [], color=_C_FORK, ls=(0, (4, 2)), lw=2.0,
                              marker=">", markersize=6, label="branch switch"))
    if has_acq:
        # Borrowed from rail_map so the two figures mark the same thing the
        # same colour — a reader moving between them should not have to relearn
        # the key.
        from sfr.rail_map import _C_ARGMAX_GLOBAL, _TIE_FRAC, _TIE_STROKE
        handles += [
            Line2D([], [], marker="o", ls="", markerfacecolor="none",
                   markeredgecolor=_C_ARGMAX_GLOBAL, markeredgewidth=2.2,
                   markersize=11, label="EI argmax"),
            Line2D([], [], color="white", lw=1.4, path_effects=_TIE_STROKE,
                   label=f"EI ≥ {_TIE_FRAC:.0%} of max"),
        ]
    return handles


def plot_round(tree, log, r, flip, true_contour, optima, out_path: Path,
               arm: str = "weighted", show_acquisition: bool = True) -> None:
    """Write one round_XX.png: μ | true utility over σ | EI.

    Drops to the original two panels (μ | true utility) when
    ``show_acquisition`` is False, or on a round with no fitted model — σ and
    EI are both functions of the posterior and there is nothing to draw without
    one.
    """
    rec = log[r]
    surf = _model_surfaces(rec.model) if show_acquisition else None

    if surf is not None:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.2))
        (axl, axr), (axsd, axei) = axes
    else:
        fig, (axl, axr) = plt.subplots(1, 2, figsize=(13.5, 5.6))
        axsd = axei = None

    # ── posterior mean ──────────────────────────────────────────────────────
    # Taken from the shared 64² grid when the acquisition row is drawn, so μ
    # and EI are the same cells; otherwise the standalone denser evaluation.
    post = ((surf["X0"], surf["X1"], surf["mu"]) if surf is not None
            else _posterior_mean(rec.model))
    if post is not None:
        X0, X1, M = post
        cf = axl.contourf(X0, X1, M, levels=30, cmap="viridis", alpha=0.85)
        fig.colorbar(cf, ax=axl, fraction=0.046, pad=0.04)
    else:
        axl.text(0.5, 0.5, "no model yet", ha="center", va="center",
                 transform=axl.transAxes, fontsize=12, color="gray")
    title = "GP posterior mean  μ(x)"
    if surf is not None:
        st = surf["stats"]
        title += (f"\nptp = {st['mu_ptp_domain']:.3g} over the domain")
    axl.set_title(title, fontsize=9.5 if surf is not None else 10)
    _draw_tree(axl, tree, log, r, optima)

    X0, X1, U = true_contour
    cf = axr.contourf(X0, X1, U, levels=30, cmap="magma", alpha=0.85)
    fig.colorbar(cf, ax=axr, fraction=0.046, pad=0.04)
    axr.set_title("true utility  u*(x)", fontsize=9.5 if surf is not None else 10)
    _draw_tree(axr, tree, log, r, optima)

    # ── posterior sd and acquisition ────────────────────────────────────────
    if surf is not None:
        from sfr.rail_map import _C_ARGMAX_GLOBAL, _TIE_STROKE, _tie_set

        st = surf["stats"]
        pc = axsd.pcolormesh(surf["X0"], surf["X1"], surf["sd"], cmap="cividis",
                             shading="gouraud")
        fig.colorbar(pc, ax=axsd, fraction=0.046, pad=0.04)
        axsd.set_title(
            f"posterior sd  σ(x)\n"
            f"σ ∈ [{st['sd_min_basin']:.3g}, {st['sd_max_basin']:.3g}]   "
            f"plateau = {st['sd_plateau_frac']:.1%} within 1% of σ_max",
            fontsize=9.5)
        _draw_tree(axsd, tree, log, r, optima)

        pc = axei.pcolormesh(surf["X0"], surf["X1"], surf["ei"], cmap="magma",
                             shading="gouraud")
        fig.colorbar(pc, ax=axei, fraction=0.046, pad=0.04)
        axei.set_title(
            f"acquisition  EI(x) = exp qLogNEI\n"
            f"tie = {st['ei_tie_frac']:.1%} within 1% of EI_max   "
            f"span = {st['ei_tie_span']:.3g} "
            f"({st['ei_tie_span_frac']:.0%} of the domain diagonal)",
            fontsize=9.5)
        _draw_tree(axei, tree, log, r, optima)
        # The tie set, drawn where it can be read against the surface that
        # produced it: a contour hugging one peak is a decisive round, one
        # spanning the panel means EI is telling the loop nothing.
        ei_tie, thr = _tie_set(surf["ei"], surf["mask"])
        if np.isfinite(thr) and ei_tie.any():
            cs = axei.contour(surf["X0"], surf["X1"], surf["ei"], levels=[thr],
                              colors="white", linewidths=1.4, zorder=7)
            cs.set(path_effects=_TIE_STROKE)
        # Where the proposer is actually pointed this round. Unringed on the
        # other panels on purpose — it is a fact about EI, and putting it on μ
        # would invite reading it as the incumbent, which is the white star.
        axei.scatter(surf["argmax"][0], surf["argmax"][1], marker="o", s=150,
                     facecolor="none", edgecolors=_C_ARGMAX_GLOBAL, lw=2.2,
                     zorder=9)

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
    if surf is not None and diag:
        # The hyperparameters are what the sigma/EI row is usually being read
        # against: a tie on those panels and a lengthscale on its bound are the
        # same event seen from two directions.
        ls = diag.get("lengthscale")
        os_ = diag.get("outputscale")
        subtitle += (
            f"\nlengthscale="
            + ("[" + ", ".join(f"{v:.3f}" for v in ls) + "]" if ls else "-")
            + f"  outputscale={'-' if os_ is None else f'{os_:.3f}'}"
            + f"  n_eff={diag.get('n_eff', float('nan')):.1f}"
              f" of {diag.get('n_edges', 0)} edges")
    fig.suptitle(f"SFR {arm} · flip={flip}  ·  {subtitle}", fontsize=11)
    fig.legend(handles=_legend_handles(bool(arrows) or fork is not None,
                                       has_acq=surf is not None),
               fontsize=8, loc="lower center", ncol=6, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))
    # The suptitle grows by a line with the acquisition row and the figure is
    # twice as tall, so the reserved band is a fraction of a larger canvas.
    fig.tight_layout(rect=(0, 0.03, 1, 0.95 if surf is not None else 0.94))
    fig.savefig(out_path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def plot_all_rounds(tree, log, flip, out_dir: Path, arm: str = "weighted",
                    show_acquisition: bool = True) -> None:
    """Write round_XX.png for every round of one (flip, seed) weighted run.

    The true-utility contour and the per-basin optima are computed once and
    reused across every round (they depend only on ``flip``).

    ``show_acquisition`` adds the σ / EI row — one posterior and one
    acquisition evaluation per round on top of the mean the figure already
    needed. Pass False for the original two-panel figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    true_contour = _true_contour(flip)
    optima = [(float(x_star[0]), float(x_star[1]))
              for _, (x_star, _) in basin_optima(flip, per_axis=_OPT_GRID).items()]
    for r in range(len(log)):
        plot_round(tree, log, r, flip, true_contour, optima,
                   out_dir / f"round_{r:02d}.png", arm=arm,
                   show_acquisition=show_acquisition)
