"""Step 3 — full sweep of the scripted A->B arms on
.

Three arms, differing *only* in ``(fork_round, weight_fn)`` (see
``sfr.scripted_loop`` — every algorithmic component is shared, so this is the
cleanest possible isolation of the weighting layer):

    chain      fork_round=None   UniformWeight()          never leaves basin A
    backtrack  fork_round=FORK   UniformWeight()          forks, no weighting
    weighted   fork_round=FORK   ExpProductWeight(b, l)   forks + downweights A

Design
------
  20 seeds × {flip=0, flip=1} × 3 arms.  seed = s*17 + 3 (project convention).
  Config: n_rounds=16, fork_round=8, warmup=3, TR=0.25, post_fork_warmup=0.

Run
---
  python -m experiments.sfr_sweep            # full 20 seeds × 16 rounds
  python -m experiments.sfr_sweep --quick    # 4 seeds × 8 rounds, fork@4
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import torch

from bench.sign_flipped_ridge import (
    CENTER_A, CENTER_B, BASIN_W, G, K, RHO, RIDGE_AXIS, SEP,
)
from bench.metrics import simple_regret
from sfr.oracle import BOUNDS, f_star_global, utility
from sfr.scripted_loop import run_scripted_sfr, _SPLIT_AXIS, _SPLIT_VALUE
from sfr.tree_plot import plot_all_rounds
from weights import ExpProductWeight, UniformWeight


RESULTS_BASE = Path(__file__).parent.parent / "results" / "sfr"
FLIPS = [0.0, 1.0]
NOISE_SCALE = 0.1

# Post-fork warm-up: a couple of ball-uniform rounds that seed the basin-B edges

POST_FORK_WARMUP = 2

FORK_LANDING = torch.tensor([0.6, 0.85], dtype=torch.float64)


FULL = dict(n_rounds=28, fork_round=8, warmup_rounds=3, trust_radius=0.25)
QUICK = dict(n_rounds=14, fork_round=6, warmup_rounds=2, trust_radius=0.25)

_COLOURS = {"chain": "#888888", "backtrack": "#1f77b4", "weighted": "#c0392b"}


def _arms(beta: float, ell: float):
    """(name, fork_round, weight_fn) for the three arms; weight_fn built fresh."""
    return [
        ("chain", None, UniformWeight()),
        ("backtrack", "FORK", UniformWeight()),
        ("weighted", "FORK", ExpProductWeight(beta=beta, ell_trust=ell)),
    ]


def _run_one(flip, seed, fork_round, weight_fn, cfg, capture_models=False):
    """One arm × one (flip, seed). Returns (final_regret, regret_curve, tree, log)."""
    true_fn = utility(flip)
    f_star = f_star_global(flip)
    tree, log = run_scripted_sfr(
        cfg["n_rounds"], BOUNDS, true_fn, CENTER_A, FORK_LANDING,
        fork_round=fork_round,
        weight_fn=weight_fn,
        warmup_rounds=cfg["warmup_rounds"],
        post_fork_warmup=POST_FORK_WARMUP,
        trust_radius=cfg["trust_radius"],
        noise_scale=NOISE_SCALE,
        seed=seed,
        capture_models=capture_models,
    )
    curve = np.array(
        [simple_regret(rec.best_so_far_x, true_fn, f_star) for rec in log]
    )
    return float(curve[-1]), curve, tree, log


def _print_hyperparams(cfg, seeds, beta, ell, out_dir) -> None:
    """Dump every knob that determines a run — loop config + SFR latent + weights."""
    print("=" * 66)
    print("HYPERPARAMETERS")
    print("=" * 66)
    print("\n[loop]")
    for k in ("n_rounds", "fork_round", "warmup_rounds", "trust_radius"):
        print(f"  {k:16s} = {cfg[k]}")
    print(f"  {'post_fork_warmup':16s} = {POST_FORK_WARMUP}")
    print(f"  {'noise_scale':16s} = {NOISE_SCALE}")
    print(f"  {'n_seeds':16s} = {len(seeds)}")
    print(f"  {'seeds':16s} = {seeds}")
    print(f"  {'flips':16s} = {FLIPS}")
    print(f"  {'bounds':16s} = [{BOUNDS[0].tolist()}, {BOUNDS[1].tolist()}]")

    print("\n[weights]  ExpProductWeight  w = exp(-beta*d_topo) * "
          "exp(-||x_e - x_B||^2 / (2*ell^2))")
    print(f"  {'beta':16s} = {beta}")
    print(f"  {'ell_trust':16s} = {ell}")

    print("\n[SFR latent]  (benchmark defaults, only flip is swept)")
    for name, val in (("sep", SEP), ("basin_w", BASIN_W), ("rho", RHO),
                      ("k", K), ("g", G), ("ridge_axis", RIDGE_AXIS),
                      ("split_axis", _SPLIT_AXIS), ("split_value", _SPLIT_VALUE),
                      ("center_A", CENTER_A.tolist()), ("center_B", CENTER_B.tolist()),
                      ("fork_landing", FORK_LANDING.tolist())):
        print(f"  {name:16s} = {val}")
    print(f"\n[output]  out_dir = {out_dir}")
    print("=" * 66, flush=True)


def _print_round_diagnostics(flip, seed, log) -> None:
    """Per-round debug table for one weighted (flip, seed) run."""
    print(f"    --- per-round diagnostics  flip={flip} seed={seed} "
          f"(weighted arm) ---", flush=True)
    hdr = (f"    {'r':>2}  {'phase':10s} {'bas':3s} {'fork':4s} "
           f"{'edges':>5} {'forgn':>5} {'dmax':>4} "
           f"{'wf_min':>7} {'wf_med':>7} {'wf_max':>7} {'sil':>3} "
           f"{'sig_med':>8} {'ls':>18} {'os':>7} {'fit':>3}")
    print(hdr)
    for rec in log:
        d = rec.diagnostics or {}
        ls = d.get("lengthscale")
        ls_s = "[" + ",".join(f"{v:.2f}" for v in ls) + "]" if ls else "-"
        os = d.get("outputscale")
        os_s = f"{os:.2f}" if os is not None else "-"
        print(f"    {rec.round:>2}  {rec.phase:10s} "
              f"{'A' if rec.active_basin == 0 else 'B':3s} "
              f"{str(rec.forked):4s} "
              f"{d.get('n_edges', 0):>5} {d.get('n_foreign', 0):>5} "
              f"{d.get('d_topo_max', 0):>4} "
              f"{d.get('w_foreign_min', float('nan')):>7.3f} "
              f"{d.get('w_foreign_median', float('nan')):>7.3f} "
              f"{d.get('w_foreign_max', float('nan')):>7.3f} "
              f"{d.get('n_silenced', 0):>3} "
              f"{d.get('sigma_median', float('nan')):>8.3f} "
              f"{ls_s:>18} {os_s:>7} {str(d.get('fit_ok', '-')):>3}")
    print(flush=True)


def main(n_seeds: int, cfg: dict, beta: float, ell: float, out_dir: Path) -> None:
    seeds = [s * 17 + 3 for s in range(n_seeds)]
    fork = cfg["fork_round"]
    arms = _arms(beta, ell)

    out_dir.mkdir(parents=True, exist_ok=True)
    _print_hyperparams(cfg, seeds, beta, ell, out_dir)

    # final_regret[flip][arm] -> (n_seeds,) ; curves[flip][arm] -> (n_seeds, R)
    final_regret = {f: {a: np.zeros(n_seeds) for a, _, _ in arms} for f in FLIPS}
    curves = {
        f: {a: np.zeros((n_seeds, cfg["n_rounds"])) for a, _, _ in arms}
        for f in FLIPS
    }
    rows: list[dict] = []

    for flip in FLIPS:
        print(f"\n{'='*66}\nflip = {flip}\n{'='*66}", flush=True)
        for s, seed in enumerate(seeds):
            print(f"  seed {s+1:02d}/{n_seeds} (seed={seed})", flush=True)
            for name, fr_tok, wfn in arms:
                fork_round = None if fr_tok is None else fork
                # Fresh weight_fn instance is stateless, but rebuild anyway to be safe.
                wfn = (
                    UniformWeight()
                    if isinstance(wfn, UniformWeight)
                    else ExpProductWeight(beta=beta, ell_trust=ell)
                )
                # Capture per-round models only for the weighted arm — the one we
                # render + diagnose. Dropped right after this run so memory stays
                # bounded to a single (flip, seed)'s worth of GP snapshots.
                capture = name == "weighted"
                t0 = time.perf_counter()
                fr, curve, tree, log = _run_one(
                    flip, seed, fork_round, wfn, cfg, capture_models=capture
                )
                dt = time.perf_counter() - t0
                final_regret[flip][name][s] = fr
                curves[flip][name][s] = curve
                rows.append(dict(flip=flip, seed=seed, arm=name, final_regret=fr,
                                 runtime_s=dt))
                print(f"      {name:10s} regret={fr:.4f}  t={dt:.1f}s", flush=True)

                if capture:
                    _print_round_diagnostics(flip, seed, log)
                    seed_dir = (out_dir / "rounds" / "weighted"
                                / f"flip{int(flip)}" / f"seed_{seed:04d}")
                    plot_all_rounds(tree, log, flip, seed_dir)
                    print(f"      wrote {cfg['n_rounds']} round plots -> "
                          f"{seed_dir}/", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "final.csv", index=False)

    _curve_csv(curves, cfg["n_rounds"], n_seeds, out_dir)
    _print_stats(final_regret, n_seeds)
    _plot(curves, final_regret, cfg, n_seeds, beta, ell, out_dir)
    print(f"\nSaved CSVs + plots in {out_dir}/")


def _curve_csv(curves, n_rounds, n_seeds, out_dir) -> None:
    rows = []
    for flip in FLIPS:
        for arm, mat in curves[flip].items():
            mu = mat.mean(0)
            se = mat.std(0) / np.sqrt(n_seeds)
            for r in range(n_rounds):
                rows.append(dict(flip=flip, arm=arm, round=r,
                                 mean_regret=mu[r], se_regret=se[r]))
    pd.DataFrame(rows).to_csv(out_dir / "regret.csv", index=False)


def _paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired Wilcoxon of (a − b). Negative median => a has lower regret."""
    diff = a - b
    n_better = int((diff < 0).sum())      # a strictly better
    n_worse = int((diff > 0).sum())
    if np.allclose(diff, 0):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
        except ValueError:
            p = 1.0
    return dict(median_diff=float(np.median(diff)), n_better=n_better,
                n_worse=n_worse, p=p)


def _print_stats(final_regret, n_seeds) -> None:
    print(f"\n{'='*66}\nFinal incumbent regret — mean ± SE  (n={n_seeds} seeds)\n{'='*66}")
    for flip in FLIPS:
        print(f"\nflip = {flip}")
        for arm in ("chain", "backtrack", "weighted"):
            v = final_regret[flip][arm]
            print(f"  {arm:10s}  {v.mean():.4f} ± {v.std()/np.sqrt(n_seeds):.4f}"
                  f"   median={np.median(v):.4f}")

    print(f"\n{'='*66}\nPaired Wilcoxon (weighted − comparator; negative => weighted wins)\n{'='*66}")
    for label, comp in (("PRIMARY   weighted vs chain", "chain"),
                        ("ISOLATION weighted vs backtrack", "backtrack")):
        print(f"\n{label}")
        for flip in FLIPS:
            r = _paired(final_regret[flip]["weighted"], final_regret[flip][comp])
            verdict = "sig" if r["p"] < 0.05 else "n.s."
            print(f"  flip={flip}:  median Δ={r['median_diff']:+.4f}  "
                  f"weighted better {r['n_better']}/{n_seeds}  "
                  f"(worse {r['n_worse']})  p={r['p']:.4f}  [{verdict}]")

    print("\nHypothesis (difference of differences): weighted should win at "
          "flip=1\nand be neutral at flip=0.")


def _plot(curves, final_regret, cfg, n_seeds, beta, ell, out_dir) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"SignFlippedRidge scripted A→B  ·  {n_seeds} seeds × {cfg['n_rounds']} "
        f"rounds  ·  fork@{cfg['fork_round']}  ·  ExpProduct(β={beta}, ℓ={ell})",
        fontsize=12,
    )
    order = ["chain", "backtrack", "weighted"]
    for col, flip in enumerate(FLIPS):
        # Top row: regret curves.
        ax = axes[0][col]
        for arm in order:
            mat = curves[flip][arm]
            mu = mat.mean(0)
            se = mat.std(0) / np.sqrt(n_seeds)
            r = np.arange(cfg["n_rounds"])
            ax.plot(r, mu, color=_COLOURS[arm], lw=2, label=arm)
            ax.fill_between(r, mu - se, mu + se, color=_COLOURS[arm], alpha=0.15)
        ax.axvline(cfg["fork_round"], ls="--", color="gray", lw=1, alpha=0.7)
        ax.set_title(f"flip = {flip}  —  incumbent regret over rounds")
        ax.set_xlabel("Round")
        ax.set_ylabel("Incumbent regret (posterior-argmax)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # Bottom row: final-regret box plot.
        ax = axes[1][col]
        data = [final_regret[flip][arm] for arm in order]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                        medianprops=dict(color="black", lw=2))
        for patch, arm in zip(bp["boxes"], order):
            patch.set_facecolor(_COLOURS[arm]); patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(order, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Final incumbent regret")
        ax.set_title(f"flip = {flip}  —  final regret")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = out_dir / "sfr_sweep.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Step 3 SFR scripted-arm sweep.")
    p.add_argument("--quick", action="store_true",
                   help="4 seeds × 8 rounds, fork@4 (fast sanity check).")
    p.add_argument("--beta", type=float, default=1.0,
                   help="ExpProductWeight topological decay (default 1.0).")
    p.add_argument("--ell", type=float, default=0.25,
                   help="ExpProductWeight spatial trust radius (default 0.25).")
    p.add_argument("--tag", default=None,
                   help="namespaces outputs under results/sfr/<tag>/ "
                        "(default: 'sweep', or 'sweep_quick' with --quick).")
    args = p.parse_args()

    n_seeds = 4 if args.quick else 20
    cfg = QUICK if args.quick else FULL

    tag = args.tag or ("sweep_quick" if args.quick else "sweep")
    out_dir = RESULTS_BASE / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "sfr_sweep.log"
    with open(log_path, "w") as fh, contextlib.redirect_stdout(fh):
        main(n_seeds=n_seeds, cfg=cfg, beta=args.beta, ell=args.ell, out_dir=out_dir)
    print(f"Log written to {log_path}")
