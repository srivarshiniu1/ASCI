"""Step 3 — full sweep of the dynamically-branching arms on SignFlippedRidge.

Branching is a *decision*, not a script. Every arm runs the identical loop
(``sfr.dynamic_loop.run_dynamic_sfr``) and differs only in two knobs — the
shared ``BacktrackPolicy`` and the per-edge ``weight_fn`` — so the sweep still
isolates the weighting layer, but now on top of branch switches the policy chose
for itself rather than a fork spliced in at a fixed round and a fixed landing
point.

Arms (with --criterion both; ``tau=inf`` never fires)

    chain         tau=inf              UniformWeight       never branches
    branch-EI     tau=TAU, kg_m=0      UniformWeight       EI trigger, no weighting
    weighted-EI   tau=TAU, kg_m=0      ExpProductWeight    EI trigger + weighting
    branch-KG     tau=TAU, kg_m=KG_M   UniformWeight       KG-refined target
    weighted-KG   tau=TAU, kg_m=KG_M   ExpProductWeight    KG-refined + weighting

The EI/KG pairs are the criterion comparison: both fire on the same EI ratio
test, but KG re-ranks the top-``kg_m`` targets by the value of one fantasy
comparison, so it can prefer an informative resume node over the merely
highest-EI one.

Design
------
  20 seeds × {flip=0, flip=1} × arms.  seed = s*17 + 3 (project convention).
  Config: n_rounds=28, warmup=5 (= baseline.WARMUP_ROUNDS, so the trigger is
  live from the first post-warm-up round), TR=0.25.

Run
---
  python -m experiments.sfr_sweep                    # 20 seeds, EI + KG arms
  python -m experiments.sfr_sweep --criterion ei     # skip the KG arms
  python -m experiments.sfr_sweep --quick            # 4 seeds × 14 rounds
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

from backtrack.policy import BacktrackPolicy
from baseline import WARMUP_ROUNDS
from bench.sign_flipped_ridge import (
    CENTER_A, CENTER_B, BASIN_W, G, K, RHO, RIDGE_AXIS, SEP,
)
from bench.metrics import simple_regret
from sfr.oracle import BOUNDS, f_star_global, utility
from sfr.dynamic_loop import BT_GRID_PER_AXIS, run_dynamic_sfr
from sfr.scripted_loop import _SPLIT_AXIS, _SPLIT_VALUE
from sfr.tree_plot import plot_all_rounds
from weights import ExpProductWeight, UniformWeight


RESULTS_BASE = Path(__file__).parent.parent / "results" / "sfr"
FLIPS = [0.0, 1.0]
NOISE_SCALE = 0.1

# BacktrackPolicy: a foreign node must beat the active trust region's max-NEI by
# TAU x before the trigger fires; firing then commits WARM random-in-TR rounds
# followed by FORCED GP-guided ones, with the trigger suspended throughout.
POLICY_TAU = 2.0
POLICY_WARM = 3
POLICY_FORCED = 3
KG_M = 3          # KG arms re-rank the top-3 EI targets

# warmup_rounds is pinned to the shared WARMUP_ROUNDS: BacktrackPolicy gates the
# trigger on that constant, so a shorter loop warm-up would only leave the
# trigger idle for the difference.
FULL = dict(n_rounds=28, warmup_rounds=WARMUP_ROUNDS, trust_radius=0.25)
QUICK = dict(n_rounds=14, warmup_rounds=WARMUP_ROUNDS, trust_radius=0.25)

_COLOURS = {
    "chain": "#888888",
    "branch-EI": "#1f77b4",
    "weighted-EI": "#c0392b",
    "branch-KG": "#ff7f0e",
    "weighted-KG": "#8e44ad",
}


def _arms(criterion: str) -> list[tuple[str, float, int, bool]]:
    """(name, tau, kg_m, weighted) per arm, in plot/report order."""
    arms: list[tuple[str, float, int, bool]] = [("chain", float("inf"), 0, False)]
    if criterion in ("ei", "both"):
        arms += [("branch-EI", POLICY_TAU, 0, False),
                 ("weighted-EI", POLICY_TAU, 0, True)]
    if criterion in ("kg", "both"):
        arms += [("branch-KG", POLICY_TAU, KG_M, False),
                 ("weighted-KG", POLICY_TAU, KG_M, True)]
    return arms


def _build(arm, beta: float, ell: float):
    """Fresh (policy, weight_fn) for one run — BacktrackPolicy is stateful."""
    _, tau, kg_m, weighted = arm
    policy = BacktrackPolicy(tau=tau, warm_rounds=POLICY_WARM,
                             forced_rounds=POLICY_FORCED, kg_m=kg_m)
    weight_fn = (ExpProductWeight(beta=beta, ell_trust=ell) if weighted
                 else UniformWeight())
    return policy, weight_fn


def _primary_weighted_arm(arms) -> Optional[str]:
    """Arm whose per-round GP maps get rendered (first weighted arm present)."""
    return next((name for name, _, _, w in arms if w), None)


def _run_one(flip, seed, arm, beta, ell, cfg, capture_models=False):
    """One arm × one (flip, seed). Returns (final_regret, regret_curve, tree, log)."""
    true_fn = utility(flip)
    f_star = f_star_global(flip)
    policy, weight_fn = _build(arm, beta, ell)
    tree, log = run_dynamic_sfr(
        cfg["n_rounds"], BOUNDS, true_fn, CENTER_A,
        policy=policy,
        weight_fn=weight_fn,
        warmup_rounds=cfg["warmup_rounds"],
        trust_radius=cfg["trust_radius"],
        noise_scale=NOISE_SCALE,
        seed=seed,
        capture_models=capture_models,
    )
    curve = np.array(
        [simple_regret(rec.best_so_far_x, true_fn, f_star) for rec in log]
    )
    return float(curve[-1]), curve, tree, log


def _jump_summary(log) -> dict:
    """Branch-switch behaviour of one run — what the scripted fork used to fix."""
    jumps = [rec for rec in log if rec.jump_target is not None]
    basins = np.array([rec.active_basin for rec in log])
    return dict(
        n_jumps=len(jumps),
        first_jump_round=jumps[0].round if jumps else -1,
        n_kg_jumps=sum(1 for rec in jumps if rec.jump_criterion == "KG"),
        n_kg_override=sum(1 for rec in jumps
                          if (rec.jump_scores or {}).get("kg_overrode")),
        reached_B=int(bool((basins == 1).any())),
        frac_rounds_in_B=float((basins == 1).mean()),
        final_basin=int(basins[-1]),
    )


def _print_hyperparams(cfg, seeds, arms, beta, ell, out_dir) -> None:
    """Dump every knob that determines a run — loop, policy, weights, latent."""
    print("=" * 66)
    print("HYPERPARAMETERS")
    print("=" * 66)
    print("\n[loop]")
    for k in ("n_rounds", "warmup_rounds", "trust_radius"):
        print(f"  {k:16s} = {cfg[k]}")
    print(f"  {'noise_scale':16s} = {NOISE_SCALE}")
    print(f"  {'n_seeds':16s} = {len(seeds)}")
    print(f"  {'seeds':16s} = {seeds}")
    print(f"  {'flips':16s} = {FLIPS}")
    print(f"  {'bounds':16s} = [{BOUNDS[0].tolist()}, {BOUNDS[1].tolist()}]")
    print(f"  {'root':16s} = {CENTER_A.tolist()}  (basin A centre)")

    print("\n[branching]  BacktrackPolicy — max_n score(n) > tau * score(active)")
    print(f"  {'tau':16s} = {POLICY_TAU}")
    print(f"  {'warm_rounds':16s} = {POLICY_WARM}")
    print(f"  {'forced_rounds':16s} = {POLICY_FORCED}")
    print(f"  {'kg_m (KG arms)':16s} = {KG_M}")
    print(f"  {'bt_grid_per_axis':16s} = {BT_GRID_PER_AXIS}")

    print("\n[arms]")
    for name, tau, kg_m, weighted in arms:
        tau_s = "inf" if np.isinf(tau) else f"{tau}"
        print(f"  {name:14s} tau={tau_s:5s} kg_m={kg_m}  "
              f"weight={'ExpProduct' if weighted else 'Uniform'}")

    print("\n[weights]  ExpProductWeight  w = exp(-beta*d_topo) * "
          "exp(-||x_e - x_B||^2 / (2*ell^2))")
    print(f"  {'beta':16s} = {beta}")
    print(f"  {'ell_trust':16s} = {ell}")

    print("\n[SFR latent]  (benchmark defaults, only flip is swept)")
    for name, val in (("sep", SEP), ("basin_w", BASIN_W), ("rho", RHO),
                      ("k", K), ("g", G), ("ridge_axis", RIDGE_AXIS),
                      ("split_axis", _SPLIT_AXIS), ("split_value", _SPLIT_VALUE),
                      ("center_A", CENTER_A.tolist()), ("center_B", CENTER_B.tolist())):
        print(f"  {name:16s} = {val}")
    print(f"\n[output]  out_dir = {out_dir}")
    print("=" * 66, flush=True)


def _print_round_diagnostics(flip, seed, arm_name, log) -> None:
    """Per-round debug table for one captured (flip, seed) run."""
    print(f"    --- per-round diagnostics  flip={flip} seed={seed} "
          f"({arm_name} arm) ---", flush=True)
    # Columns are appended, never reordered: the wl_*/sil_l/sig_med_l group
    # trails the pre-existing ones so older saved logs stay diffable.
    hdr = (f"    {'r':>2}  {'phase':16s} {'bas':3s} {'jump':>12s} "
           f"{'edges':>5} {'forgn':>5} {'dmax':>4} "
           f"{'wf_min':>7} {'wf_med':>7} {'wf_max':>7} {'sil':>3} "
           f"{'sig_med':>8} {'ls':>18} {'os':>7} {'fit':>3} "
           f"{'lin':>5} {'wl_min':>7} {'wl_med':>7} {'wl_max':>7} "
           f"{'sil_l':>5} {'sig_med_l':>9}")
    print(hdr)
    for rec in log:
        d = rec.diagnostics or {}
        ls = d.get("lengthscale")
        ls_s = "[" + ",".join(f"{v:.2f}" for v in ls) + "]" if ls else "-"
        os = d.get("outputscale")
        os_s = f"{os:.2f}" if os is not None else "-"
        jump_s = ("-" if rec.jump_target is None
                  else f"{rec.jump_criterion}:{rec.jump_from}->{rec.jump_target}")
        print(f"    {rec.round:>2}  {rec.phase:16s} "
              f"{'A' if rec.active_basin == 0 else 'B':3s} "
              f"{jump_s:>12s} "
              f"{d.get('n_edges', 0):>5} {d.get('n_foreign', 0):>5} "
              f"{d.get('d_topo_max', 0):>4} "
              f"{d.get('w_foreign_min', float('nan')):>7.3f} "
              f"{d.get('w_foreign_median', float('nan')):>7.3f} "
              f"{d.get('w_foreign_max', float('nan')):>7.3f} "
              f"{d.get('n_silenced', 0):>3} "
              f"{d.get('sigma_median', float('nan')):>8.3f} "
              f"{ls_s:>18} {os_s:>7} {str(d.get('fit_ok', '-')):>3} "
              f"{d.get('n_lineage', 0):>5} "
              f"{d.get('w_lineage_min', float('nan')):>7.3f} "
              f"{d.get('w_lineage_median', float('nan')):>7.3f} "
              f"{d.get('w_lineage_max', float('nan')):>7.3f} "
              f"{d.get('n_silenced_lineage', 0):>5} "
              f"{d.get('sigma_median_lineage', float('nan')):>9.3f}")

    for rec in log:
        if rec.jump_scores is None:
            continue
        js = rec.jump_scores
        target_ei = js.get("target_ei")
        line = (f"    round={rec.round:>2} JUMP criterion={js['criterion']} "
                f"active_score={js['active_score']:.4g} "
                f"target_ei={'-' if target_ei is None else f'{target_ei:.4g}'}")
        if js.get("runner_up_ei") is not None:
            line += f" runner_up_ei={js['runner_up_ei']:.4g}"
        if js.get("target_kg") is not None:
            line += (f" target_kg={js['target_kg']:.4g} "
                     f"p_win={js['target_win_prob']:.3f}")
        line += f" candidates={js['n_candidates']}"
        print(line)
    print(flush=True)


def main(n_seeds: int, cfg: dict, beta: float, ell: float, criterion: str,
         out_dir: Path) -> None:
    seeds = [s * 17 + 3 for s in range(n_seeds)]
    arms = _arms(criterion)
    arm_names = [a[0] for a in arms]
    capture_arm = _primary_weighted_arm(arms)

    out_dir.mkdir(parents=True, exist_ok=True)
    _print_hyperparams(cfg, seeds, arms, beta, ell, out_dir)

    # final_regret[flip][arm] -> (n_seeds,) ; curves/basins[flip][arm] -> (n_seeds, R)
    final_regret = {f: {a: np.zeros(n_seeds) for a in arm_names} for f in FLIPS}
    curves = {f: {a: np.zeros((n_seeds, cfg["n_rounds"])) for a in arm_names}
              for f in FLIPS}
    basins = {f: {a: np.zeros((n_seeds, cfg["n_rounds"])) for a in arm_names}
              for f in FLIPS}
    rows: list[dict] = []

    for flip in FLIPS:
        print(f"\n{'='*66}\nflip = {flip}\n{'='*66}", flush=True)
        for s, seed in enumerate(seeds):
            print(f"  seed {s+1:02d}/{n_seeds} (seed={seed})", flush=True)
            for arm in arms:
                name = arm[0]
                # Capture per-round models only for the primary weighted arm —
                # the one we render + diagnose. Dropped right after this run so
                # memory stays bounded to a single (flip, seed)'s GP snapshots.
                capture = name == capture_arm
                t0 = time.perf_counter()
                fr, curve, tree, log = _run_one(
                    flip, seed, arm, beta, ell, cfg, capture_models=capture
                )
                dt = time.perf_counter() - t0
                final_regret[flip][name][s] = fr
                curves[flip][name][s] = curve
                basins[flip][name][s] = [rec.active_basin for rec in log]
                js = _jump_summary(log)
                rows.append(dict(flip=flip, seed=seed, arm=name, final_regret=fr,
                                 runtime_s=dt, **js))
                print(f"      {name:12s} regret={fr:.4f}  jumps={js['n_jumps']}"
                      f"  first@{js['first_jump_round']}"
                      f"  reachedB={js['reached_B']}  t={dt:.1f}s", flush=True)

                if capture:
                    _print_round_diagnostics(flip, seed, name, log)
                    seed_dir = (out_dir / "rounds" / name
                                / f"flip{int(flip)}" / f"seed_{seed:04d}")
                    plot_all_rounds(tree, log, flip, seed_dir, arm=name)
                    print(f"      wrote {cfg['n_rounds']} round plots -> "
                          f"{seed_dir}/", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "final.csv", index=False)

    _curve_csv(curves, arm_names, cfg["n_rounds"], n_seeds, out_dir)
    _print_branch_stats(df, arm_names, n_seeds)
    _print_stats(final_regret, arm_names, n_seeds)
    _plot(curves, basins, final_regret, arm_names, cfg, n_seeds, beta, ell, out_dir)
    print(f"\nSaved CSVs + plots in {out_dir}/")


def _curve_csv(curves, arm_names, n_rounds, n_seeds, out_dir) -> None:
    rows = []
    for flip in FLIPS:
        for arm in arm_names:
            mat = curves[flip][arm]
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


def _print_branch_stats(df, arm_names, n_seeds) -> None:
    """Did the trigger fire, when, and did it find the other basin?"""
    print(f"\n{'='*66}\nBranch behaviour  (n={n_seeds} seeds per flip)\n{'='*66}")
    for flip in FLIPS:
        print(f"\nflip = {flip}")
        print(f"  {'arm':14s} {'jumps/seed':>11s} {'seeds jumped':>13s} "
              f"{'median 1st':>11s} {'reached B':>10s} {'rounds in B':>12s}")
        for arm in arm_names:
            sub = df[(df.flip == flip) & (df.arm == arm)]
            jumped = sub[sub.n_jumps > 0]
            first = (np.median(jumped.first_jump_round) if len(jumped) else float("nan"))
            print(f"  {arm:14s} {sub.n_jumps.mean():>11.2f} "
                  f"{len(jumped):>8d}/{n_seeds:<4d} {first:>11.1f} "
                  f"{int(sub.reached_B.sum()):>7d}/{n_seeds:<2d} "
                  f"{sub.frac_rounds_in_B.mean():>12.2f}")
    kg_arms = [a for a in arm_names if a.endswith("-KG")]
    if kg_arms:
        # n_kg_jumps counts jumps where the KG pass ran (all of them, by
        # construction); n_kg_override counts the ones where KG actually
        # resumed a different node than the EI ranking would have. Only the
        # latter says whether the criterion is doing anything.
        print("\n  KG jumps that overrode the EI top-ranked target:")
        for flip in FLIPS:
            for arm in kg_arms:
                sub = df[(df.flip == flip) & (df.arm == arm)]
                tot = int(sub.n_jumps.sum())
                ovr = int(sub.n_kg_override.sum())
                frac = ovr / tot if tot else float("nan")
                print(f"    flip={flip}  {arm:14s} {ovr:>3d}/{tot:<3d} ({frac:.2f})")


def _print_stats(final_regret, arm_names, n_seeds) -> None:
    print(f"\n{'='*66}\nFinal incumbent regret — mean ± SE  (n={n_seeds} seeds)\n{'='*66}")
    for flip in FLIPS:
        print(f"\nflip = {flip}")
        for arm in arm_names:
            v = final_regret[flip][arm]
            print(f"  {arm:14s}  {v.mean():.4f} ± {v.std()/np.sqrt(n_seeds):.4f}"
                  f"   median={np.median(v):.4f}")

    # Weighting isolation: each weighted arm against chain and against the
    # same-criterion unweighted arm (identical policy, weight_fn the only diff).
    comparisons = []
    for arm in arm_names:
        if not arm.startswith("weighted-"):
            continue
        comparisons.append((f"PRIMARY   {arm} vs chain", arm, "chain"))
        twin = arm.replace("weighted-", "branch-")
        if twin in arm_names:
            comparisons.append((f"ISOLATION {arm} vs {twin}", arm, twin))
    # Criterion comparison: KG target selection against EI, weighting held fixed.
    for kg_arm in [a for a in arm_names if a.endswith("-KG")]:
        ei_arm = kg_arm[:-2] + "EI"
        if ei_arm in arm_names:
            comparisons.append((f"CRITERION {kg_arm} vs {ei_arm}", kg_arm, ei_arm))

    print(f"\n{'='*66}\nPaired Wilcoxon (arm − comparator; negative => arm wins)"
          f"\n{'='*66}")
    for label, arm, comp in comparisons:
        print(f"\n{label}")
        for flip in FLIPS:
            r = _paired(final_regret[flip][arm], final_regret[flip][comp])
            verdict = "sig" if r["p"] < 0.05 else "n.s."
            print(f"  flip={flip}:  median Δ={r['median_diff']:+.4f}  "
                  f"better {r['n_better']}/{n_seeds}  "
                  f"(worse {r['n_worse']})  p={r['p']:.4f}  [{verdict}]")

    print("\nHypothesis (difference of differences): the weighted arms should win "
          "at flip=1\nand be neutral at flip=0 — conditional on the trigger "
          "actually firing (see\nthe branch-behaviour table; no jump means no "
          "foreign edges to downweight).")


def _plot(curves, basins, final_regret, arm_names, cfg, n_seeds, beta, ell,
          out_dir) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 13))
    fig.suptitle(
        f"SignFlippedRidge dynamic branching  ·  {n_seeds} seeds × "
        f"{cfg['n_rounds']} rounds  ·  BacktrackPolicy(τ={POLICY_TAU}, "
        f"warm={POLICY_WARM}, forced={POLICY_FORCED})  ·  "
        f"ExpProduct(β={beta}, ℓ={ell})",
        fontsize=12,
    )
    r = np.arange(cfg["n_rounds"])
    for col, flip in enumerate(FLIPS):
        # Row 0: regret curves.
        ax = axes[0][col]
        for arm in arm_names:
            mat = curves[flip][arm]
            mu = mat.mean(0)
            se = mat.std(0) / np.sqrt(n_seeds)
            ax.plot(r, mu, color=_COLOURS[arm], lw=2, label=arm)
            ax.fill_between(r, mu - se, mu + se, color=_COLOURS[arm], alpha=0.15)
        ax.axvline(cfg["warmup_rounds"], ls=":", color="gray", lw=1, alpha=0.7)
        ax.set_title(f"flip = {flip}  —  incumbent regret over rounds")
        ax.set_xlabel("Round")
        ax.set_ylabel("Incumbent regret (posterior-argmax)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # Row 1: fraction of seeds whose active node sits in basin B. This is
        # what the scripted fork used to force to 1.0 at fork_round.
        ax = axes[1][col]
        for arm in arm_names:
            ax.plot(r, (basins[flip][arm] == 1).mean(0), color=_COLOURS[arm],
                    lw=2, label=arm)
        ax.axvline(cfg["warmup_rounds"], ls=":", color="gray", lw=1, alpha=0.7)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"flip = {flip}  —  seeds active in basin B")
        ax.set_xlabel("Round")
        ax.set_ylabel("Fraction of seeds")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # Row 2: final-regret box plot.
        ax = axes[2][col]
        data = [final_regret[flip][arm] for arm in arm_names]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                        medianprops=dict(color="black", lw=2))
        for patch, arm in zip(bp["boxes"], arm_names):
            patch.set_facecolor(_COLOURS[arm]); patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(arm_names) + 1))
        ax.set_xticklabels(arm_names, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Final incumbent regret")
        ax.set_title(f"flip = {flip}  —  final regret")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = out_dir / "sfr_sweep.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Step 3 SFR dynamic-branching sweep.")
    p.add_argument("--quick", action="store_true",
                   help="4 seeds × 14 rounds (fast sanity check).")
    p.add_argument("--criterion", choices=["ei", "kg", "both"], default="both",
                   help="which branch-target criteria to run (default both).")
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

    tag = args.tag or ("sweep_quick" if args.quick else "sweep_sim_backtrack")
    out_dir = RESULTS_BASE / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "sfr_sweep.log"
    with open(log_path, "w") as fh, contextlib.redirect_stdout(fh):
        main(n_seeds=n_seeds, cfg=cfg, beta=args.beta, ell=args.ell,
             criterion=args.criterion, out_dir=out_dir)
    print(f"Log written to {log_path}")
