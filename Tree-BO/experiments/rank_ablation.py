"""Stage 6 — does the third edge earn its place?

Rank-three elicitation adds one comparison per round: the loser-vs-loser edge
``b≻c``. This experiment asks whether that edge does *branching-specific* work
or merely adds data, and it crosses that question with the stage-3 spatial
anchor, because the two interact — the extra edge is the only edge in a round
whose winner is a rejected design, so it is also the only one the anchor choice
materially moves.

Arms
----
``elicitation`` ∈ {pick, rank}   2 edges/round vs 3
``anchor``      ∈ {winner, midpoint}   where a foreign edge is measured from

Four cells. The anchor is a property of the weight function, so it is only
meaningful on a weighted arm; ``pick``/``winner`` is the control that every
existing result under ``results/sfr/`` was generated with.

The two reported metrics
------------------------
1. **Overall sample efficiency** — incumbent simple regret vs round, the usual
   curve, meaned across seeds.

2. **Backtrack-conditional regret** — mean incumbent regret over the first
   ``k = 3`` rounds *following* each backtrack, pooled across every backtrack
   event in every seed.

(2) is the result that matters, and (1) is reported mainly so that (2) can be
read against it. The mechanism argument for the third edge is specifically
about the resumed node: after a backtrack onto a rejected design, ``a≻c`` and
``a≻b`` both point back at the branch the run has just abandoned, while ``b≻c``
is the only comparison in the round that gives a *forward* direction among the
designs the run is now choosing between. If the third edge only added data, the
two gaps would move together. If the gap in (2) is materially larger than the
gap in (1), the edge is doing work that is specific to branching — that is the
claim worth writing up.

A gap in (1) with none in (2) is the interesting negative result and is
reported just as prominently: it would say the third edge is ordinary extra
data and the branching story is wrong.

Reading the output
------------------
``regret.csv``      one row per (cell, seed, round) — the curve behind (1)
``backtrack.csv``   one row per backtrack event — the pooled sample behind (2)
``summary.csv``     one row per cell — both headline numbers and the deltas

Nothing here writes to an existing results directory: ``--tag`` defaults to a
new ``rank_ablation`` folder and the runner refuses to overwrite one that
already holds a ``summary.csv``.

    python -m experiments.rank_ablation --quick     # 4 seeds x 14 rounds
    python -m experiments.rank_ablation             # 20 seeds x 30 rounds
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import itertools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from backtrack.policy import BacktrackPolicy
from experiments.sfr_sweep import (
    CENTER_A, NOISE_SCALE, POLICY_FORCED, POLICY_TAU, POLICY_WARM,
    FULL as SWEEP_FULL, QUICK as SWEEP_QUICK, _print_round_diagnostics,
)
from sfr.dynamic_loop import run_dynamic_sfr
from sfr.oracle import BOUNDS, f_star_global, utility
from sfr.tree_plot import plot_all_rounds
from weighted_gp import LAMBDA_RANK3, SIGMA_BASE
from weights import ANCHOR_MIDPOINT, ANCHOR_WINNER, ExpProductWeight

RESULTS_BASE = Path(__file__).resolve().parent.parent / "results" / "rank"

#: Rounds after a backtrack that count toward the conditional metric. Three is
#: the shortest window that can show a *recovery* rather than a single landing
#: point: the resumed node's own round, plus two in which the refit weights can
#: actually steer. Widening it dilutes the effect with rounds where the run has
#: already left the resumed neighbourhood; narrowing it to 1 measures where the
#: jump landed, which is the policy's doing and not the edge's.
POST_BACKTRACK_K = 3

#: The weighting arm both elicitation modes run under. Fixed across all four
#: cells so elicitation and anchor are the only things that vary — beta/gamma
#: are not re-fitted per cell, because a per-cell fit would let the weight
#: function absorb the very difference the experiment is trying to measure.
BETA = 1.0
GAMMA = 1.0

#: The backtrack policy, imported from ``sfr_sweep`` rather than re-specified.
#: These runs are only comparable to the existing SFR results if the trigger is
#: configured identically, and a second copy of the constants is how that
#: silently stops being true. ``kg_m=0`` is the EI-only path the sweep uses:
#: the EI ratio test both fires the jump and picks the target.
def _policy() -> BacktrackPolicy:
    """Fresh instance per run — ``BacktrackPolicy`` is stateful."""
    return BacktrackPolicy(tau=POLICY_TAU, warm_rounds=POLICY_WARM,
                           forced_rounds=POLICY_FORCED, kg_m=0)


@dataclass(frozen=True)
class Config:
    n_rounds: int
    n_seeds: int
    flips: tuple[float, ...]
    warmup_rounds: int
    trust_radius: float


def _cfg(sweep_cfg: dict, n_seeds: int) -> Config:
    """Loop geometry taken from ``sfr_sweep``, never restated here.

    n_rounds, warmup_rounds and trust_radius all have to match the sweep exactly
    or a ``rank`` arm cannot be read against an existing ``results/sfr/`` run as
    its pick control. Copying the numbers into this file is how they silently
    stop matching, so they are imported.
    """
    return Config(
        n_rounds=sweep_cfg["n_rounds"],
        n_seeds=n_seeds,
        flips=(0.0, 1.0),
        warmup_rounds=sweep_cfg["warmup_rounds"],
        trust_radius=sweep_cfg["trust_radius"],
    )


QUICK = _cfg(SWEEP_QUICK, n_seeds=4)
FULL = _cfg(SWEEP_FULL, n_seeds=20)

#: Spatial term for the weight function. "l1" is the current shipped default;
#: "kernel" is the older rho_hat-coupled form that ``results/sfr/
#: sweep_coupled_weight`` was generated under (logged there as the now-removed
#: name "on"). Selectable because reusing an existing sweep as the pick control
#: requires reproducing whichever form that sweep used.
SPATIAL_MODE = "l1"


ALL_CELLS = list(itertools.product(("pick", "rank"), (ANCHOR_WINNER, ANCHOR_MIDPOINT)))

#: Cells this run will execute. Narrowed by ``--cells``; the deltas in
#: ``summary.csv`` are always taken against whichever cell comes first, so
#: dropping pick/winner from the selection makes them deltas against a
#: different control — ``_report`` says which.
SELECTED_CELLS = list(ALL_CELLS)


def _cells() -> list[tuple[str, str]]:
    """(elicitation, anchor) for this run, control first."""
    return list(SELECTED_CELLS)


def _parse_cells(spec: str) -> list[tuple[str, str]]:
    """"rank/winner,pick/winner" -> the cell list, in the order given."""
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            elicitation, anchor = item.split("/")
        except ValueError:
            raise SystemExit(f"bad cell {item!r}; expected <pick|rank>/<winner|midpoint>")
        if (elicitation, anchor) not in ALL_CELLS:
            raise SystemExit(
                f"unknown cell {item!r}; choose from "
                + ", ".join(f"{e}/{a}" for e, a in ALL_CELLS)
            )
        out.append((elicitation, anchor))
    if not out:
        raise SystemExit("--cells selected nothing")
    return out


def _regret_curve(log, f_star: float, true_fn) -> np.ndarray:
    """Incumbent simple regret per round.

    Read off ``best_so_far_x`` — the posterior argmax over *visited* nodes —
    rather than ``active_x``. The active node is where the search is standing,
    which after a backtrack is deliberately not the best thing found; reporting
    it as regret would charge the method for exploring on purpose.
    """
    xs = torch.tensor(np.array([rec.best_so_far_x for rec in log], dtype=float),
                      dtype=torch.float64)
    with torch.no_grad():
        u = true_fn(xs).reshape(-1).numpy()
    return f_star - u


def _backtrack_windows(log, regret: np.ndarray, k: int = POST_BACKTRACK_K):
    """(event_round, mean regret over the k rounds from the jump) per backtrack.

    The window *includes* the jump round itself: the resumed node becomes active
    before that round's candidates are generated, so the round is already being
    steered by the resumed neighbourhood's weights.

    A window is truncated at the end of the run rather than dropped, and its
    true length is returned, so a late backtrack contributes a shorter but still
    honest sample instead of silently vanishing from the pool.
    """
    out = []
    for i, rec in enumerate(log):
        if rec.jump_target is None:
            continue
        window = regret[i:i + k]
        if window.size:
            out.append((rec.round, float(np.mean(window)), int(window.size)))
    return out


def run_cell(elicitation: str, anchor: str, flip: float, seed: int,
             cfg: Config, capture_models: bool = False):
    """One (cell, flip, seed) run.

    Returns ``(regret curve, backtrack windows, seconds, tree, log)``.
    ``capture_models`` keeps a fitted PairwiseGP on every round record, which is
    what the per-round maps are drawn from; it is off unless those maps are
    being written, because it holds ``n_rounds`` models per run in memory.
    """
    true_fn = utility(flip=flip)
    f_star = f_star_global(flip=flip)
    weight_fn = ExpProductWeight(beta=BETA, gamma=GAMMA,
                                 spatial_mode=SPATIAL_MODE, anchor=anchor)

    t0 = time.perf_counter()
    tree, log = run_dynamic_sfr(
        cfg.n_rounds, BOUNDS, true_fn, CENTER_A,
        policy=_policy(),
        weight_fn=weight_fn,
        warmup_rounds=cfg.warmup_rounds,
        trust_radius=cfg.trust_radius,
        noise_scale=NOISE_SCALE,
        seed=seed,
        elicitation=elicitation,
        capture_models=capture_models,
    )
    secs = time.perf_counter() - t0

    regret = _regret_curve(log, f_star, true_fn)
    return regret, _backtrack_windows(log, regret), secs, tree, log


#: Per-round diagnostic columns lifted onto ``trajectory.csv``. Scalars only —
#: ``w_by_node`` and ``post_argmax_x`` are per-node/vector and belong in the
#: round maps, not in a flat table. Appended, never reordered, so a newer file
#: stays diffable against an older one.
_DIAG_COLS = (
    "n_edges", "n_foreign", "n_lineage", "d_topo_max",
    "w_foreign_min", "w_foreign_median", "w_foreign_max",
    "w_lineage_min", "w_lineage_median", "w_lineage_max",
    "n_silenced", "n_silenced_lineage",
    "sigma_min", "sigma_median", "sigma_max", "sigma_median_lineage",
    "outputscale", "fit_ok", "n_eff", "n_eff_frac",
    "post_argmax_gap", "post_argmax_basin",
)


def _trajectory_rows(elicitation, anchor, flip, seed, regret, log) -> list[dict]:
    """One row per round: where the run was, and what the weights looked like.

    The same numbers ``_print_round_diagnostics`` puts in the log, in a form you
    can group and plot. Populated only when ``capture_models`` was on for the
    run — otherwise ``rec.diagnostics`` is None and the diagnostic columns are
    blank, while the trajectory columns (basin, phase, regret, jumps) are always
    written, because those cost nothing and are what the log is usually read for.
    """
    rows = []
    for i, rec in enumerate(log):
        d = rec.diagnostics or {}
        row = dict(
            elicitation=elicitation, anchor=anchor, flip=flip, seed=seed,
            round=rec.round, phase=rec.phase, basin=rec.active_basin,
            regret=float(regret[i]),
            active_x=";".join(f"{v:.6f}" for v in rec.active_x),
            best_so_far_x=";".join(f"{v:.6f}" for v in (rec.best_so_far_x or ())),
            winner_id=rec.winner_id,
            jumped=int(rec.jump_target is not None),
            jump_target=rec.jump_target if rec.jump_target is not None else -1,
            jump_criterion=rec.jump_criterion or "",
        )
        ls = d.get("lengthscale")
        row["lengthscale"] = ";".join(f"{v:.6f}" for v in ls) if ls else ""
        for k in _DIAG_COLS:
            v = d.get(k)
            row[k] = "" if v is None else v
        rows.append(row)
    return rows


def _print_hyperparameters(cfg: Config, seeds: list[int],
                           round_plot_seeds: int) -> None:
    """Everything needed to reproduce the run, before any of it happens.

    Same shape as ``sfr_sweep``'s header and for the same reason: a log whose
    configuration has to be reconstructed from the code at the commit it was run
    at is not a record of anything.
    """
    print("=" * 66)
    print("HYPERPARAMETERS")
    print("=" * 66)
    print("\n[loop]")
    print(f"  {'n_rounds':16s} = {cfg.n_rounds}")
    # Both imported from sfr_sweep and both load-bearing for comparability, so
    # both are on the record — a header that omits a parameter it inherited is
    # exactly as unreproducible as one that never had it.
    print(f"  {'warmup_rounds':16s} = {cfg.warmup_rounds}")
    print(f"  {'trust_radius':16s} = {cfg.trust_radius}")
    print(f"  {'noise_scale':16s} = {NOISE_SCALE}")
    print(f"  {'n_seeds':16s} = {cfg.n_seeds}")
    print(f"  {'seeds':16s} = {seeds}")
    print(f"  {'flips':16s} = {list(cfg.flips)}")
    print(f"  {'bounds':16s} = [{BOUNDS[0].tolist()}, {BOUNDS[1].tolist()}]")
    print(f"  {'root':16s} = {CENTER_A.tolist()}  (basin A centre)")

    print("\n[branching]  BacktrackPolicy — max_n score(n) > tau * score(active)")
    print(f"  {'tau':16s} = {POLICY_TAU}")
    print(f"  {'warm_rounds':16s} = {POLICY_WARM}")
    print(f"  {'forced_rounds':16s} = {POLICY_FORCED}")
    print(f"  {'kg_m':16s} = 0  (EI-only; KG refinement never runs)")
    print("  imported from experiments.sfr_sweep, not restated — these runs are")
    print("  only comparable to results/sfr/ if the trigger is configured the same.")

    print(f"\n[cells]  {len(_cells())} of {len(ALL_CELLS)} run; "
          f"deltas are against {_cell_label(*_cells()[0])}")
    for elicitation, anchor in _cells():
        edges = 3 if elicitation == "rank" else 2
        lam = LAMBDA_RANK3 if elicitation == "rank" else 1.0
        print(f"  {_cell_label(elicitation, anchor):16s} "
              f"{edges} edges/round   lambda={lam:.4f}   x_e={anchor}"
              f"{'   <- CONTROL' if (elicitation, anchor) == _cells()[0] else ''}")

    print("\n[weights]  ExpProductWeight  w = exp(-beta*d_topo*delta**gamma)")
    print(f"  {'beta':16s} = {BETA}")
    print(f"  {'gamma':16s} = {GAMMA}")
    print(f"  {'spatial_mode':16s} = {SPATIAL_MODE}")
    print(f"  {'sigma_base':16s} = {SIGMA_BASE}")
    print("  beta/gamma are fixed across all four cells and never re-fitted per")
    print("  cell — a per-cell fit would let the weight function absorb the very")
    print("  difference being measured.")

    print("\n[metrics]")
    print(f"  {'post_backtrack_k':16s} = {POST_BACKTRACK_K}  "
          f"(rounds from the jump, inclusive)")
    print("  regret is read off best_so_far_x (posterior argmax over visited")
    print("  nodes), not active_x — after a backtrack the active node is")
    print("  deliberately not the best thing found.")

    print("\n[output]")
    print(f"  {'round maps':16s} = first {round_plot_seeds} seed(s) per cell/flip"
          if round_plot_seeds else
          f"  {'round maps':16s} = off (--round-plots N to enable)")
    print()


def main(cfg: Config, out_dir: Path, make_plots: bool = True,
         round_plot_seeds: int = 0) -> None:
    seeds = [s * 17 + 3 for s in range(cfg.n_seeds)]   # == sfr_sweep's
    regret_rows: list[dict] = []
    bt_rows: list[dict] = []
    traj_rows: list[dict] = []
    _print_hyperparameters(cfg, seeds, round_plot_seeds)

    for elicitation, anchor in _cells():
        cell = _cell_label(elicitation, anchor)
        print("=" * 66)
        print(f"CELL  {cell}"
              f"{'   (control)' if (elicitation, anchor) == _cells()[0] else ''}")
        print("=" * 66, flush=True)
        for flip in cfg.flips:
            print(f"\nflip = {flip:.0f}", flush=True)
            for i, seed in enumerate(seeds, start=1):
                # Per-round maps are drawn for the first ``round_plot_seeds``
                # seeds only. Every cell is rendered rather than a single
                # designated arm, because the comparison this experiment is for
                # is *between* cells — a map of one arm alone answers nothing.
                print(f"  seed {i:02d}/{cfg.n_seeds} (seed={seed})", flush=True)
                want_maps = i <= round_plot_seeds
                regret, windows, secs, tree, log = run_cell(
                    elicitation, anchor, flip, seed, cfg,
                    capture_models=want_maps,
                )
                print(f"    final_regret={regret[-1]:.4f}  "
                      f"backtracks={len(windows)}  "
                      f"edges/round={3 if elicitation == 'rank' else 2}  "
                      f"{secs:.1f}s", flush=True)
                if windows:
                    detail = "  ".join(
                        f"r{ev}:{val:.4f}(k={n})" for ev, val, n in windows
                    )
                    print(f"    backtrack windows: {detail}", flush=True)

                if want_maps:
                    # Free with capture_models, and the reason to turn it on.
                    _print_round_diagnostics(flip, seed, cell, log)
                    seed_dir = (out_dir / "rounds"
                                / f"{elicitation}_{anchor}"
                                / f"flip{int(flip)}" / f"seed_{seed:04d}")
                    plot_all_rounds(tree, log, flip, seed_dir,
                                    arm=_cell_label(elicitation, anchor))
                    print(f"      wrote {cfg.n_rounds} round maps -> {seed_dir}/",
                          flush=True)

                for r, val in enumerate(regret):
                    regret_rows.append(dict(
                        elicitation=elicitation, anchor=anchor, flip=flip,
                        seed=seed, round=r, regret=float(val),
                    ))
                traj_rows.extend(_trajectory_rows(
                    elicitation, anchor, flip, seed, regret, log))
                for event_round, mean_regret, n in windows:
                    bt_rows.append(dict(
                        elicitation=elicitation, anchor=anchor, flip=flip,
                        seed=seed, event_round=event_round,
                        post_regret=mean_regret, window=n,
                    ))

    _write(out_dir / "regret.csv", regret_rows)
    _write(out_dir / "trajectory.csv", traj_rows)
    _write(out_dir / "backtrack.csv", bt_rows)
    _write(out_dir / "summary_by_flip.csv",
           _summarise_by_flip(regret_rows, bt_rows, cfg))
    summary = _summarise(regret_rows, bt_rows, cfg)
    _write(out_dir / "summary.csv", summary)

    if make_plots:
        for flip in cfg.flips:
            _plot_flip(flip, regret_rows, bt_rows, cfg,
                       out_dir / f"flip{flip:.0f}.png")

    _report(summary)


#: Categorical slots 1-4, assigned to cells in the fixed order ``_cells()``
#: returns and never cycled or reassigned. Validated as a set: worst adjacent
#: CVD ΔE 9.1 (>= 8 target), worst normal-vision ΔE 22.9 (>= 15 floor).
#:
#: Aqua and yellow sit below 3:1 against a light surface, so the *relief rule*
#: applies and both figures carry direct labels — the line ends on the curve
#: panel, the value on each bar — plus ``summary_by_flip.csv`` as the table
#: view. Identity is therefore never colour-alone.
CELL_COLORS = {
    ("pick", ANCHOR_WINNER):   "#2a78d6",   # blue
    ("pick", ANCHOR_MIDPOINT): "#eb6834",   # orange
    ("rank", ANCHOR_WINNER):   "#1baf7a",   # aqua
    ("rank", ANCHOR_MIDPOINT): "#eda100",   # yellow
}
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#dcdcd8"


def _cell_label(elicitation: str, anchor: str) -> str:
    return f"{elicitation}/{anchor}"


def _mean_se(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    a = np.asarray(vals, dtype=float)
    se = float(np.std(a, ddof=1) / np.sqrt(a.size)) if a.size > 1 else float("nan")
    return float(a.mean()), se


def _plot_flip(flip: float, regret_rows, bt_rows, cfg: Config, out_path: Path) -> None:
    """Both metrics for one flip: the regret curve, and the backtrack bars.

    Two panels rather than one: regret-vs-round and post-backtrack regret are
    different measures on the same units, and overlaying them on twin axes is
    the mistake that makes a chart unreadable. Side by side they share nothing
    but the y-label, which is exactly the relationship being claimed.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_curve, ax_bar) = plt.subplots(
        1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.7, 1]}
    )
    fig.patch.set_facecolor("white")

    # ---- panel 1: incumbent regret vs round -------------------------------- #
    ends: list[tuple[float, str, str]] = []   # (final y, label, colour)
    last_round = 0
    for elicitation, anchor in _cells():
        colour = CELL_COLORS[(elicitation, anchor)]
        by_round: dict[int, list[float]] = {}
        for r in regret_rows:
            if (r["elicitation"] == elicitation and r["anchor"] == anchor
                    and r["flip"] == flip):
                by_round.setdefault(r["round"], []).append(r["regret"])
        if not by_round:
            continue
        rounds = sorted(by_round)
        stats = [_mean_se(by_round[k]) for k in rounds]
        mean = np.array([m for m, _ in stats])
        se = np.array([0.0 if np.isnan(s) else s for _, s in stats])

        ax_curve.fill_between(rounds, mean - se, mean + se,
                              color=colour, alpha=0.13, linewidth=0)
        ax_curve.plot(rounds, mean, color=colour, linewidth=2.0,
                      label=_cell_label(elicitation, anchor))
        last_round = max(last_round, rounds[-1])
        ends.append((float(mean[-1]), _cell_label(elicitation, anchor), colour))

    # Direct labels at the line ends — the relief rule for the low-contrast
    # slots. Curves that finish close together would stack their labels on one
    # another, so labels are pushed apart to a minimum vertical gap and a short
    # leader line reconnects any label that had to move: an overlapping label is
    # not a label, and a displaced one without a leader belongs to no curve.
    if ends:
        # The gap has to clear a *line of text*, so it is derived from the axis
        # range (which is display space) rather than from the spread of the
        # series (which can be arbitrarily small while the labels stay 8.5pt).
        # ~6% of the visible y-range is one comfortable line at this figure size.
        y_lo, y_hi = ax_curve.get_ylim()
        gap = (y_hi - y_lo) * 0.062
        placed: float | None = None
        for y, label, colour in sorted(ends, key=lambda e: e[0]):
            target = y if placed is None else max(y, placed + gap)
            placed = target
            ax_curve.annotate(
                label, xy=(last_round, target), xytext=(9, 0),
                textcoords="offset points", va="center", fontsize=8.5,
                color=colour, fontweight="bold", annotation_clip=False,
            )
            if abs(target - y) > 1e-9:
                ax_curve.plot(
                    [last_round, last_round + 0.4], [y, target],
                    color=colour, linewidth=0.8, alpha=0.6, clip_on=False,
                )

    ax_curve.set_xlabel("Round", color=INK_MUTED, fontsize=9.5)
    ax_curve.set_ylabel("Incumbent simple regret", color=INK_MUTED, fontsize=9.5)
    ax_curve.set_title(
        f"Sample efficiency  ·  flip = {flip:.0f}",
        color=INK, fontsize=11, fontweight="bold", loc="left", pad=10,
    )
    ax_curve.legend(frameon=False, fontsize=8.5, labelcolor=INK_MUTED, loc="upper right")
    ax_curve.set_xlim(0, last_round * 1.22 if last_round else 1)

    # ---- panel 2: post-backtrack regret ------------------------------------ #
    labels, means, ses, colours, counts = [], [], [], [], []
    for elicitation, anchor in _cells():
        vals = [r["post_regret"] for r in bt_rows
                if r["elicitation"] == elicitation and r["anchor"] == anchor
                and r["flip"] == flip]
        m, se = _mean_se(vals)
        labels.append(_cell_label(elicitation, anchor))
        means.append(m)
        ses.append(0.0 if np.isnan(se) else se)
        colours.append(CELL_COLORS[(elicitation, anchor)])
        counts.append(len(vals))

    xs = np.arange(len(labels))
    ax_bar.bar(xs, means, width=0.62, color=colours,
               yerr=ses, capsize=3.5,
               error_kw=dict(ecolor=INK_MUTED, elinewidth=1.2))
    # Value + event count on every bar: the relief rule again, and n is what
    # decides whether any of these bars mean anything.
    for x, m, se, n in zip(xs, means, ses, counts):
        if np.isnan(m):
            ax_bar.annotate("no events", xy=(x, 0), xytext=(0, 6),
                            textcoords="offset points", ha="center",
                            fontsize=8, color=INK_MUTED)
            continue
        # Anchored above the error-bar cap, not the bar top: at the bar top the
        # whisker runs straight through the digits.
        ax_bar.annotate(f"{m:.3f}\nn={n}", xy=(x, m + se), xytext=(0, 7),
                        textcoords="offset points", ha="center",
                        fontsize=8, color=INK)

    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels(labels, fontsize=8.5, color=INK_MUTED, rotation=18,
                           ha="right")
    ax_bar.set_ylabel(f"Mean regret, {POST_BACKTRACK_K} rounds after backtrack",
                      color=INK_MUTED, fontsize=9.5)
    ax_bar.set_title(
        f"Backtrack-conditional  ·  flip = {flip:.0f}",
        color=INK, fontsize=11, fontweight="bold", loc="left", pad=10,
    )
    tops = [m + se for m, se in zip(means, ses) if not np.isnan(m)]
    if tops:
        ax_bar.set_ylim(0, max(tops) * 1.30)

    for ax in (ax_curve, ax_bar):
        ax.set_facecolor("white")
        ax.grid(True, color=GRID, linewidth=0.7, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_MUTED, labelsize=8.5, length=3)

    fig.suptitle(
        f"Rank ablation — {cfg.n_seeds} seeds x {cfg.n_rounds} rounds "
        f"(lower is better in both panels)",
        color=INK_MUTED, fontsize=9.5, x=0.008, ha="left", y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out_path.name}")


def _summarise_by_flip(regret_rows, bt_rows, cfg: Config) -> list[dict]:
    """Per-(cell, flip) rows — the table view the relief rule requires."""
    out = []
    for flip in cfg.flips:
        for elicitation, anchor in _cells():
            finals = [r["regret"] for r in regret_rows
                      if r["elicitation"] == elicitation and r["anchor"] == anchor
                      and r["flip"] == flip and r["round"] == cfg.n_rounds - 1]
            posts = [r["post_regret"] for r in bt_rows
                     if r["elicitation"] == elicitation and r["anchor"] == anchor
                     and r["flip"] == flip]
            fm, fse = _mean_se(finals)
            pm, pse = _mean_se(posts)
            out.append(dict(
                flip=flip, elicitation=elicitation, anchor=anchor,
                n_runs=len(finals), final_regret=fm, final_regret_se=fse,
                n_backtracks=len(posts),
                post_backtrack_regret=pm, post_backtrack_se=pse,
            ))
    return out


def _write(path: Path, rows: list[dict]) -> None:
    if not rows:
        print(f"(no rows for {path.name})")
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _summarise(regret_rows: list[dict], bt_rows: list[dict], cfg: Config) -> list[dict]:
    """One row per cell: final regret, post-backtrack regret, and both deltas.

    Deltas are against the ``pick``/``winner`` control, and are stated so that
    **positive means the cell is better** (lower regret than control), which is
    the opposite sign convention to the raw columns. Written out explicitly
    rather than left to the reader, because a table where "bigger is better" in
    one column and "smaller is better" in the next is how a result gets read
    backwards.
    """
    out = []
    control: Optional[dict] = None
    for elicitation, anchor in _cells():
        finals = [r["regret"] for r in regret_rows
                  if r["elicitation"] == elicitation and r["anchor"] == anchor
                  and r["round"] == cfg.n_rounds - 1]
        posts = [r["post_regret"] for r in bt_rows
                 if r["elicitation"] == elicitation and r["anchor"] == anchor]
        row = dict(
            elicitation=elicitation, anchor=anchor,
            n_runs=len(finals),
            final_regret=float(np.mean(finals)) if finals else float("nan"),
            final_regret_se=(float(np.std(finals, ddof=1) / np.sqrt(len(finals)))
                             if len(finals) > 1 else float("nan")),
            n_backtracks=len(posts),
            post_backtrack_regret=float(np.mean(posts)) if posts else float("nan"),
            post_backtrack_se=(float(np.std(posts, ddof=1) / np.sqrt(len(posts)))
                               if len(posts) > 1 else float("nan")),
        )
        if control is None:
            control = row
        row["delta_final_vs_control"] = control["final_regret"] - row["final_regret"]
        row["delta_backtrack_vs_control"] = (
            control["post_backtrack_regret"] - row["post_backtrack_regret"]
        )
        out.append(row)
    return out


def _report(summary: list[dict]) -> None:
    print(f"\n{'=' * 78}\nStage 6 — rank ablation "
          f"(delta > 0 means better than the pick/winner control)\n{'=' * 78}")
    print(f"  {'elicit':6s} {'anchor':9s} {'runs':>5s} {'final':>9s} {'+/-':>7s} "
          f"{'d_final':>9s} {'bt_n':>5s} {'post_bt':>9s} {'+/-':>7s} {'d_bt':>9s}")
    for r in summary:
        print(f"  {r['elicitation']:6s} {r['anchor']:9s} {r['n_runs']:>5d} "
              f"{r['final_regret']:>9.4f} {r['final_regret_se']:>7.4f} "
              f"{r['delta_final_vs_control']:>+9.4f} {r['n_backtracks']:>5d} "
              f"{r['post_backtrack_regret']:>9.4f} {r['post_backtrack_se']:>7.4f} "
              f"{r['delta_backtrack_vs_control']:>+9.4f}")

    # The verdict compares rank against a pick control. If the run selected no
    # pick cell there is nothing to compare against — every delta is against a
    # rank cell, so a "rank is better" claim would be circular. Say so instead.
    if summary and summary[0]["elicitation"] != "pick":
        print(f"\n  Control for these deltas is "
              f"{summary[0]['elicitation']}/{summary[0]['anchor']}, not a pick "
              f"cell.\n  No pick baseline in this run — compare against your "
              f"existing sweep\n  only if its n_rounds, trust_radius, "
              f"spatial_mode and seeds all match\n  the header above.")
        return

    # Cells with no backtracks at all carry a nan delta. Excluded rather than
    # ranked: max() over nan returns whatever happens to come first, which would
    # print a confident verdict drawn from an empty sample.
    rank = [r for r in summary
            if r["elicitation"] == "rank"
            and not np.isnan(r["delta_backtrack_vs_control"])]
    if not rank:
        print("\n  No backtracks recorded on the rank arms — metric (2) has no "
              "sample.\n  Raise n_rounds or n_seeds; do not read the final-regret "
              "column as the result.")
        return
    best = max(rank, key=lambda r: r["delta_backtrack_vs_control"])
    d_bt = best["delta_backtrack_vs_control"]
    d_fin = best["delta_final_vs_control"]
    print(f"\n  Best rank cell: anchor={best['anchor']}   "
          f"d_backtrack={d_bt:+.4f}   d_final={d_fin:+.4f}")
    # The claim in the module docstring, evaluated rather than assumed. Stated
    # as a reading of the numbers, not as a verdict: the standard errors above
    # are what decide whether either gap is real.
    if d_bt > 0 and d_bt > abs(d_fin):
        print("  -> backtrack-conditional gap exceeds the overall gap: consistent "
              "with\n     the third edge doing branching-specific work. Check the "
              "standard errors.")
    elif d_fin > 0 and d_bt <= abs(d_fin):
        print("  -> the gap is not concentrated after backtracks: consistent with "
              "the\n     third edge being ordinary extra data.")
    else:
        print("  -> no advantage to rank in either metric on this sample.")


_TEXT_COLS = ("elicitation", "anchor")
_INT_COLS = ("n_runs", "n_backtracks")


def _coerce(key: str, value: str):
    """Restore a summary.csv cell to the type ``_report`` formats it with.

    csv gives back strings; ``_report`` uses ``:d`` on the counts, which raises
    on a float. Round-tripping through the file has to reproduce the types the
    in-process call had, not merely parseable numbers.
    """
    if key in _TEXT_COLS:
        return value
    if key in _INT_COLS:
        return int(float(value))
    return float(value)


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6 rank-vs-pick ablation.")
    p.add_argument("--quick", action="store_true",
                   help="4 seeds x 14 rounds (default: 20 seeds x 28 rounds, matching experiments.sfr_sweep)")
    p.add_argument("--tag", default=None,
                   help="output folder under results/rank/ "
                        "(default 'ablation', or 'ablation_quick' with --quick)")
    p.add_argument("--no-plots", action="store_true",
                   help="skip the per-flip summary figures")
    p.add_argument("--round-plots", type=int, default=0, metavar="N",
                   help="also write per-round GP maps for the first N seeds of "
                        "every selected cell and flip (N x cells x 2 flips x n_rounds "
                        "PNGs; off by default because that is a lot of files)")
    p.add_argument("--cells", default=None, metavar="LIST",
                   help="comma-separated cells to run, e.g. 'rank/winner' or "
                        "'pick/winner,rank/winner'. Default: all four. The "
                        "first one listed is the control the deltas are taken "
                        "against.")
    p.add_argument("--spatial-mode", default=SPATIAL_MODE,
                   choices=("l1", "kernel", "off"),
                   help="weight-function spatial term. Use 'kernel' to "
                        "reproduce results/sfr/sweep_coupled_weight, which was "
                        "run under the rho_hat form (logged as 'on').")
    p.add_argument("--force", action="store_true",
                   help="allow writing into a tag that already holds a summary.csv")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    cfg = QUICK if args.quick else FULL
    globals()["SPATIAL_MODE"] = args.spatial_mode
    if args.cells:
        globals()["SELECTED_CELLS"] = _parse_cells(args.cells)
    tag = args.tag or ("ablation_quick" if args.quick else "ablation")
    out_dir = RESULTS_BASE / tag
    # A completed run is a result, and results are not overwritten by accident.
    if (out_dir / "summary.csv").exists() and not args.force:
        raise SystemExit(
            f"{out_dir} already holds a summary.csv. Pass --tag to write "
            f"somewhere new, or --force to overwrite deliberately."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "rank_ablation.log"
    with open(log_path, "w") as fh, contextlib.redirect_stdout(fh):
        main(cfg=cfg, out_dir=out_dir, make_plots=not args.no_plots,
             round_plot_seeds=args.round_plots)

    # The per-run chatter goes to the log; the table goes to the terminal too,
    # so a run is readable without opening a file.
    with open(out_dir / "summary.csv") as fh:
        _report([
            {k: _coerce(k, v) for k, v in row.items()}
            for row in csv.DictReader(fh)
        ])
    print(f"\nLog written to {log_path}")
