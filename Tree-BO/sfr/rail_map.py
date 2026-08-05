"""Three-panel μ / σ / EI heatmaps for a single round — the railing diagnostic.

``sfr.tree_plot`` answers "where did the run go, and what did the model believe
about it". This answers a narrower and sharper question: on a round where the
GP fit ended on a hyperparameter bound, *why* did the acquisition pick the point
it picked? Three panels over the same [0,1]^2 grid, sharing one overlay:

  μ(x)     posterior mean of the fitted PairwiseGP — the surface the search is
           climbing.
  σ(x)     posterior standard deviation — the surface the search is exploring.
  EI(x)    ``exp(qLogNEI)``, exactly ``backtrack.scoring.ei_over_grid``: the
           same acquisition, on the same 64-per-axis grid, that the loop scores
           with. Not a re-implementation — the panel is the decision.

Overlay (identical on all three, so the surfaces can be read against each other
point for point)

  observed x     every node in the tree as of this round: winners coloured by
                 basin, unselected proposals grey. These are the GP's
                 ``datapoints``, so they are where σ is pinned down.
  x_B            the active node — this round's winner, the frontier the
                 weights are computed against (``weight_fn(edges, x_B, ...)``).
                 It is no longer where the next proposals come from:
                 ``dynamic_loop`` optimises qNEI over the whole domain, so x_B
                 constrains the *weights* and nothing else. White-ringed diamond.
  basin wall     the x0 = 0.5 split. Drawn as a reference line for reading the
                 latent's two basins, not as a constraint — ``dynamic_loop`` no
                 longer clips proposals to the active node's basin, so a round
                 may propose on either side of it.
  argmax         two of them, and under the current loop they coincide by
                 construction: ``global`` = argmax EI over the whole domain is
                 what the proposer actually targets. ``in-basin`` = argmax EI on
                 the active side of the split is retained for reading older runs
                 (and via ``basin_lock=True``, which no loop now sets); a gap
                 between them means the run was basin-locked, which is now only
                 true of ``scripted_loop``.

Reading the panels
------------------
The failure this plot exists to catch is a *tie*, not a wrong answer. If μ is
flat, σ is a plateau rather than a peak, and EI is within a percent of its
maximum across most of the basin, then the argmax is arbitrary: the acquisition
is not choosing a better point, it is breaking a tie, and where it breaks it is
decided by grid quantisation and optimiser noise rather than by the posterior.

Eyeballing that is unreliable, so each panel is annotated with the number.
"Basin" below means the active node's side of x0 = 0.5:

  μ    ptp over the basin, and as a fraction of ptp over the whole domain. A
       small fraction means the run is standing on a flat.
  σ    ``plateau`` = fraction of the basin within 1% of σ_max there. Near 1.0 is
       a plateau; a genuine exploration peak reads a few percent.
  EI   ``tie`` = fraction of the basin within 1% of EI_max, and ``span`` = the
       diagonal of that tie set's bounding box, as a fraction of the basin's own
       diagonal. A tie fraction near 1 with a span near 1 is the degenerate
       case: EI is telling the loop nothing about where to go.

The 1%-of-max tie set is also drawn on the EI panel as a white contour, so its
shape (a point, a ridge, or the whole basin) is visible directly.

Choosing the round
------------------
``railed_rounds`` reports the rounds whose fit ended with a hyperparameter on a
constraint bound, reading ``diagnostics["lengthscale"]`` /
``["outputscale"]`` against ``baseline.LENGTHSCALE_BOUNDS`` /
``OUTPUTSCALE_BOUNDS``. Both are checked rather than just the lengthscale
because which parameter is free is a property of ``baseline._make_covar_module``
and has already changed once: the outputscale is currently *pinned* at
``OUTPUTSCALE_FIXED`` with ``requires_grad=False``, so it sits strictly inside
its interval and can no longer rail, and lengthscale railing is what remains.
Hard-coding that assumption here would silently stop detecting outputscale
railing the moment the pin is lifted.

Requires a run captured with ``capture_models=True`` — the panels need the
round's model object and its diagnostics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from torch import Tensor

from backtrack.scoring import ei_over_grid
from baseline import LENGTHSCALE_BOUNDS, OUTPUTSCALE_BOUNDS
from sfr.oracle import BOUNDS
from sfr.scripted_loop import _basin_bounds
from sfr.tree_plot import _C_BASIN, _C_LOSER, _C_OPT, _C_SPLIT, _SPLIT_VALUE, _basin

# Matched to ``dynamic_loop.BT_GRID_PER_AXIS`` on purpose: the EI panel is then
# literally the grid the backtrack trigger scores on, not a prettier rendering
# of a different one. 64^2 = 4096 points, the same count the per-round argmax
# diagnostics already push through the posterior.
_GRID_N = 64

# Posterior evaluation chunk. A single ``posterior(grid)`` call over all 4096
# points would materialise a 4096x4096 joint covariance (~134 MB in float64)
# for the sake of its diagonal; chunking keeps the peak bounded and costs
# nothing, since the panels only ever use marginals.
_CHUNK = 512

# "Within 1% of the maximum" — the tie band. Deliberately tight: the claim being
# tested is that the acquisition surface is *flat*, and a looser band would
# report a tie for a surface with a real but modest peak.
_TIE_FRAC = 0.99

# Relative slack for calling a hyperparameter railed, as a fraction of its
# constraint interval's width. The optimiser stops on the sigmoid transform's
# asymptote rather than exactly on the bound, so an equality test finds nothing.
_RAIL_TOL = 1e-3

_C_XB = "#ffffff"
_C_ARGMAX_BASIN = "#39ff14"     # in-basin EI argmax — what the loop can propose
_C_ARGMAX_GLOBAL = "#ff2ec4"    # unconstrained EI argmax — where it would go

# The tie contour is white so it reads on the dark end of magma, which makes it
# invisible against the legend's own background. A black stroke under it fixes
# both places at once, and is applied to the contour and its legend handle from
# the same constant so they cannot drift apart.
_TIE_STROKE = [pe.Stroke(linewidth=3.0, foreground="#111111"), pe.Normal()]


# ── grids and surfaces ────────────────────────────────────────────────────────

def build_grid(per_axis: int = _GRID_N, bounds: Tensor = BOUNDS):
    """``(X0, X1, flat)`` — meshgrid plus the ``(per_axis**2, 2)`` flat form.

    ``X0``/``X1`` are ``indexing="xy"``, so any ``(per_axis**2,)`` vector
    evaluated on ``flat`` reshapes to ``(per_axis, per_axis)`` in alignment with
    them. Every surface below relies on that, so they all share this one grid.
    """
    xs0 = torch.linspace(float(bounds[0, 0]), float(bounds[1, 0]), per_axis,
                         dtype=torch.float64)
    xs1 = torch.linspace(float(bounds[0, 1]), float(bounds[1, 1]), per_axis,
                         dtype=torch.float64)
    gx, gy = torch.meshgrid(xs0, xs1, indexing="xy")
    flat = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    return gx.numpy(), gy.numpy(), flat


def posterior_mean_sd(model, flat: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """``(mu, sd)`` marginals of ``model`` over ``flat``, evaluated in chunks."""
    mus, sds = [], []
    with torch.no_grad():
        for i in range(0, flat.shape[0], _CHUNK):
            post = model.posterior(flat[i:i + _CHUNK])
            mus.append(post.mean.reshape(-1))
            sds.append(post.variance.reshape(-1).clamp_min(0.0).sqrt())
    return torch.cat(mus).numpy(), torch.cat(sds).numpy()


def basin_mask(x_b, flat: Tensor, bounds: Tensor = BOUNDS,
               basin_lock: bool = False) -> np.ndarray:
    """Boolean mask of the active node's basin.

    Defaults to the whole domain, which is what ``run_dynamic_sfr`` now
    proposes over — it has no basin clip. Pass ``basin_lock=True`` to restrict
    to the active node's side of the split, which is still ``scripted_loop``'s
    behaviour and is how older basin-locked runs should be read.
    """
    if not basin_lock:
        return np.ones(flat.shape[0], dtype=bool)
    xb = torch.as_tensor(x_b, dtype=torch.float64).reshape(-1)
    lo, hi = _basin_bounds(xb, bounds)
    return ((flat >= lo) & (flat <= hi)).all(dim=-1).numpy()


# ── the tie statistics ────────────────────────────────────────────────────────

def _span(X0, X1, sel: np.ndarray) -> float:
    """Bounding-box diagonal of the selected grid cells, in x units.

    Used instead of a true diameter because it is O(n) and monotone in the same
    direction: what the number has to distinguish is "the tie set is a point"
    from "the tie set is most of the basin", and the bounding box does that
    without a pairwise pass.
    """
    if not sel.any():
        return 0.0
    xs, ys = X0[sel], X1[sel]
    return float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))


def _tie_set(vals: np.ndarray, mask: np.ndarray, frac: float = _TIE_FRAC):
    """``(tie_mask, threshold)`` for a non-negative surface over ``mask``.

    Only defined for quantities where "close to the maximum" is a ratio — σ and
    EI, both non-negative. μ is affine-unidentifiable in a pairwise model (see
    ``bench.metrics.rank_correlation``), so a ratio to its maximum is
    meaningless and it is summarised by its range instead.
    """
    if not mask.any():
        return np.zeros_like(mask), float("nan")
    vmax = float(vals[mask].max())
    if not np.isfinite(vmax) or vmax <= 0.0:
        return np.zeros_like(mask), float("nan")
    thr = frac * vmax
    return (mask & (vals >= thr)), thr


def surface_stats(X0, X1, mu, sd, ei, mask) -> dict:
    """The numbers the panel titles carry — computed once, reported and returned.

    Returned as well as drawn so a probe can write them to a CSV and compare
    rounds without re-reading the PNGs: the whole point of the figure is a
    quantity ("is this a tie"), and a quantity should be tabulable.
    """
    n = int(mask.sum())
    out = {
        "n_basin_cells": n,
        "mu_ptp_basin": float(np.ptp(mu[mask])) if n else float("nan"),
        "mu_ptp_domain": float(np.ptp(mu)),
        "sd_min_basin": float(sd[mask].min()) if n else float("nan"),
        "sd_max_basin": float(sd[mask].max()) if n else float("nan"),
        "ei_max_basin": float(ei[mask].max()) if n else float("nan"),
        "ei_max_domain": float(ei.max()),
    }
    out["mu_flatness"] = (out["mu_ptp_basin"] / out["mu_ptp_domain"]
                          if out["mu_ptp_domain"] > 0 else float("nan"))
    sd_tie, _ = _tie_set(sd, mask)
    ei_tie, _ = _tie_set(ei, mask)
    out["sd_plateau_frac"] = (float(sd_tie.sum()) / n) if n else float("nan")
    out["ei_tie_frac"] = (float(ei_tie.sum()) / n) if n else float("nan")
    out["ei_tie_span"] = _span(X0, X1, ei_tie)
    # Normalised by the basin's own bounding-box diagonal, so 1.0 means the tie
    # set reaches corner to corner of the region the loop may propose in — the
    # degenerate case — independently of how the basin is shaped.
    basin_diag = _span(X0, X1, mask)
    out["ei_tie_span_frac"] = (out["ei_tie_span"] / basin_diag
                               if basin_diag > 0 else float("nan"))
    return out


# ── round selection ───────────────────────────────────────────────────────────

def _rail_hits(value, bounds: tuple[float, float], name: str,
               tol: float = _RAIL_TOL) -> list[tuple[str, float, str]]:
    """``[(param, value, "lower"|"upper")]`` for one scalar-or-vector hyperparameter."""
    if value is None:
        return []
    vals = [float(value)] if np.isscalar(value) else [float(v) for v in value]
    lo, hi = bounds
    width = hi - lo
    hits = []
    for i, v in enumerate(vals):
        label = name if len(vals) == 1 else f"{name}[{i}]"
        if abs(v - lo) <= tol * width:
            hits.append((label, v, "lower"))
        elif abs(v - hi) <= tol * width:
            hits.append((label, v, "upper"))
    return hits


def rail_report(rec) -> tuple[list[tuple[str, float, str]], float]:
    """``(hits, proximity)`` for one round record.

    ``proximity`` is how close the *closest-to-railing* free hyperparameter got,
    on a 0–1 scale where 1.0 is sitting on a bound. It exists so a run with no
    railed round at all still has a "worst" round to render, which matters now
    that the outputscale is pinned and only the ARD lengthscales are free —
    "nothing railed" should produce a plot of the nearest thing, not nothing.
    """
    diag = rec.diagnostics or {}
    ls, os_ = diag.get("lengthscale"), diag.get("outputscale")
    hits = (_rail_hits(ls, LENGTHSCALE_BOUNDS, "lengthscale")
            + _rail_hits(os_, OUTPUTSCALE_BOUNDS, "outputscale"))

    prox = 0.0
    for value, (lo, hi) in ((ls, LENGTHSCALE_BOUNDS), (os_, OUTPUTSCALE_BOUNDS)):
        if value is None:
            continue
        vals = [float(value)] if np.isscalar(value) else [float(v) for v in value]
        for v in vals:
            # 0 at the interval's midpoint, 1 on either bound.
            prox = max(prox, abs(v - 0.5 * (lo + hi)) / (0.5 * (hi - lo)))
    return hits, float(prox)


def railed_rounds(log) -> list[int]:
    """Rounds whose fit ended with a free hyperparameter on a constraint bound."""
    return [rec.round for rec in log if rail_report(rec)[0]]


def closest_to_rail(log) -> Optional[int]:
    """Round with the most extreme hyperparameter, railed or not (None if no fits)."""
    scored = [(rail_report(rec)[1], rec.round) for rec in log
              if (rec.diagnostics or {}).get("lengthscale") is not None]
    return max(scored)[1] if scored else None


# ── drawing ───────────────────────────────────────────────────────────────────

def _draw_overlay(ax, tree, rec, x_b, x_basin, x_global, basin_lock: bool) -> None:
    """Observations, x_B, the basin wall and both argmaxes onto one panel."""
    visible = {nid for e in tree.edges if e.round <= rec.round
               for nid in (e.winner, e.loser)}
    winners = {e.winner for e in tree.edges if e.round <= rec.round}

    losers = [nid for nid in visible if nid not in winners]
    if losers:
        ax.scatter([tree.node(n).x[0] for n in losers],
                   [tree.node(n).x[1] for n in losers],
                   s=14, color=_C_LOSER, alpha=0.85, lw=0.4,
                   edgecolors="black", zorder=4)
    for b in (0, 1):
        ids = [n for n in winners if _basin(tree.node(n).x) == b]
        if ids:
            ax.scatter([tree.node(n).x[0] for n in ids],
                       [tree.node(n).x[1] for n in ids],
                       s=34, color=_C_BASIN[b], edgecolors="white", lw=0.6,
                       zorder=5)

    if basin_lock:
        ax.axvline(_SPLIT_VALUE, color=_C_SPLIT, ls="--", lw=1.4, alpha=0.9,
                   zorder=6)

    ax.scatter(x_b[0], x_b[1], marker="D", s=115, facecolor=_C_XB,
               edgecolors="black", lw=1.3, zorder=8)
    ax.scatter(x_global[0], x_global[1], marker="o", s=150, facecolor="none",
               edgecolors=_C_ARGMAX_GLOBAL, lw=2.2, zorder=9)
    ax.scatter(x_basin[0], x_basin[1], marker="*", s=300,
               facecolor=_C_ARGMAX_BASIN, edgecolors="black", lw=1.0, zorder=10)

    ax.set_xlim(float(BOUNDS[0, 0]), float(BOUNDS[1, 0]))
    ax.set_ylim(float(BOUNDS[0, 1]), float(BOUNDS[1, 1]))
    # Square: the tie ``span`` is reported in x units and compared against the
    # basin diagonal, so an anisotropic panel would make the number and the
    # picture disagree about how big the tie set is.
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x0 (basin axis)")


def _legend_handles():
    return [
        Line2D([], [], marker="o", ls="", color=_C_BASIN[0],
               markeredgecolor="white", markersize=7, label="observed (winner, A)"),
        Line2D([], [], marker="o", ls="", color=_C_BASIN[1],
               markeredgecolor="white", markersize=7, label="observed (winner, B)"),
        Line2D([], [], marker="o", ls="", color=_C_LOSER, markersize=5,
               label="observed (unselected)"),
        Line2D([], [], marker="D", ls="", markerfacecolor=_C_XB,
               markeredgecolor="black", markersize=9, label="$x_B$ (active node)"),
        Line2D([], [], color=_C_SPLIT, ls="--", lw=1.4, label="basin split"),
        Line2D([], [], marker="*", ls="", markerfacecolor=_C_ARGMAX_BASIN,
               markeredgecolor="black", markersize=15,
               label="EI argmax (in basin)"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none",
               markeredgecolor=_C_ARGMAX_GLOBAL, markeredgewidth=2.2,
               markersize=11, label="EI argmax (whole domain)"),
        Line2D([], [], color="white", lw=1.4, path_effects=_TIE_STROKE,
               label=f"EI ≥ {_TIE_FRAC:.0%} of max"),
        Line2D([], [], marker="x", ls="", color=_C_OPT, markersize=8,
               label="true optimum"),
    ]


def plot_rail_maps(tree, log, r: int, out_path: Path, *,
                   flip: Optional[float] = None, optima=(), arm: str = "",
                   seed: Optional[int] = None, basin_lock: bool = False,
                   per_axis: int = _GRID_N) -> dict:
    """Write the μ | σ | EI figure for round ``r``; return its statistics dict.

    ``optima`` is an optional list of ``(x0, x1)`` true per-basin optima, marked
    on every panel — the same cyan ✕ ``sfr.tree_plot`` uses. Passed in rather
    than computed so a caller rendering several rounds pays for the dense optima
    sweep once.

    ``basin_lock`` defaults to False to match ``run_dynamic_sfr``, which does
    not clip proposals to a basin. Set True to read a basin-locked run
    (``scripted_loop``, or anything produced before the clip was removed).

    Raises ``ValueError`` when round ``r`` carries no model, since every panel
    is a function of it and a placeholder figure would be worse than an error:
    the caller asked for a specific round's posterior.
    """
    rec = log[r]
    if rec.model is None:
        raise ValueError(
            f"round {r} has no captured model — rerun with capture_models=True")

    X0, X1, flat = build_grid(per_axis)
    shape = (per_axis, per_axis)
    mu_f, sd_f = posterior_mean_sd(rec.model, flat)
    ei_f = ei_over_grid(rec.model, flat).numpy()

    x_b = tuple(float(v) for v in rec.active_x)
    mask_f = basin_mask(x_b, flat, basin_lock=basin_lock)
    # With basin_lock=False these two argmaxes coincide, which is the honest
    # picture of an unclipped proposer. They separate only when reading a
    # basin-locked run, where the gap shows the lock binding.
    basin_idx = (int(np.flatnonzero(mask_f)[ei_f[mask_f].argmax()])
                 if mask_f.any() else int(ei_f.argmax()))
    x_basin = tuple(float(v) for v in flat[basin_idx])
    x_global = tuple(float(v) for v in flat[int(ei_f.argmax())])

    mu, sd, ei = mu_f.reshape(shape), sd_f.reshape(shape), ei_f.reshape(shape)
    mask = mask_f.reshape(shape)
    stats = surface_stats(X0, X1, mu, sd, ei, mask)
    stats.update(round=r, x_b0=x_b[0], x_b1=x_b[1],
                 ei_argmax_basin0=x_basin[0], ei_argmax_basin1=x_basin[1],
                 ei_argmax_global0=x_global[0], ei_argmax_global1=x_global[1],
                 ei_argmax_gap=float(np.hypot(x_basin[0] - x_global[0],
                                              x_basin[1] - x_global[1])))

    hits, prox = rail_report(rec)
    diag = rec.diagnostics or {}

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4))
    panels = [
        (mu, "viridis", "posterior mean  μ(x)",
         f"ptp over basin = {stats['mu_ptp_basin']:.3g}   "
         f"({stats['mu_flatness']:.1%} of the domain's {stats['mu_ptp_domain']:.3g})"),
        (sd, "cividis", "posterior sd  σ(x)",
         f"basin σ ∈ [{stats['sd_min_basin']:.3g}, {stats['sd_max_basin']:.3g}]   "
         f"plateau = {stats['sd_plateau_frac']:.1%} within 1% of σ_max"),
        (ei, "magma", "acquisition  EI(x) = exp qLogNEI",
         f"tie = {stats['ei_tie_frac']:.1%} of basin within 1% of EI_max   "
         f"span = {stats['ei_tie_span']:.3g} "
         f"({stats['ei_tie_span_frac']:.0%} of the basin diagonal)"),
    ]
    for ax, (Z, cmap, title, note) in zip(axes, panels):
        pc = ax.pcolormesh(X0, X1, Z, cmap=cmap, shading="gouraud")
        fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"{title}\n{note}", fontsize=9.5)
        _draw_overlay(ax, tree, rec, x_b, x_basin, x_global, basin_lock)
        for ox, oy in optima:
            ax.scatter(ox, oy, marker="x", s=70, color=_C_OPT, lw=1.8, zorder=8)
    axes[0].set_ylabel("x1 (ridge axis)")

    # The tie set, drawn where it can be read against the surface that produced
    # it. NaN outside the basin so the contour traces the tie the loop is
    # actually choosing among, not an unreachable band across the split.
    ei_tie, thr = _tie_set(ei, mask)
    if np.isfinite(thr) and ei_tie.any():
        cs = axes[2].contour(X0, X1, np.where(mask, ei, np.nan), levels=[thr],
                             colors="white", linewidths=1.4, zorder=7)
        cs.set(path_effects=_TIE_STROKE)

    ls = diag.get("lengthscale")
    ls_s = "[" + ", ".join(f"{v:.3f}" for v in ls) + "]" if ls else "-"
    os_ = diag.get("outputscale")
    rail_s = ("RAILED: " + ", ".join(f"{n}={v:.3g} @ {side}" for n, v, side in hits)
              if hits else f"no hyperparameter on a bound (max proximity {prox:.3f})")
    head = "SFR μ/σ/EI maps"
    if arm:
        head += f" · {arm}"
    if flip is not None:
        head += f" · flip={flip}"
    if seed is not None:
        head += f" · seed={seed}"
    jump_s = ("" if rec.jump_target is None else
              f" · JUMP[{rec.jump_criterion}] {rec.jump_from}->{rec.jump_target}")
    fig.suptitle(
        f"{head} · round {r:02d} · phase={rec.phase} · "
        f"basin={'A' if rec.active_basin == 0 else 'B'}{jump_s}"
        f"\nlengthscale={ls_s}  outputscale="
        f"{'-' if os_ is None else f'{os_:.3f}'}  fit_ok={diag.get('fit_ok')}  "
        f"n_eff={diag.get('n_eff', float('nan')):.1f} of {diag.get('n_edges', 0)} edges"
        f"\n{rail_s}",
        fontsize=10.5,
    )
    fig.legend(handles=_legend_handles(), fontsize=8, loc="lower center", ncol=5,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return stats
