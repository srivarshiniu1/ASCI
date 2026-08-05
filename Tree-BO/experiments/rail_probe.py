"""Render the μ / σ / EI maps for the railed rounds of one SFR run.

The sweep reports railing as a column in a table — ``ls=[2.00,2.00]`` on some
rounds and not others — which says a fit ended on a bound but not what that did
to the surfaces the loop is steering by. This runs *one* (arm, flip, seed) with
``capture_models=True``, finds the rounds whose fit railed, and writes
``sfr.rail_map``'s three-panel figure for each: posterior mean, posterior sd,
and the acquisition, with the observations, x_B, the basin wall and both EI
argmaxes overlaid, plus the tie statistics that say whether the argmax is
choosing something better or breaking a tie across a flat.

The run is the sweep's run: the policy and weight function come from
``sfr_sweep._build`` and the loop configuration from ``sfr_sweep.FULL`` /
``QUICK``, so a round rendered here is the same round the sweep produced under
the same seed — not a re-tuned reproduction of it.

If no round rails, that is reported and the closest round is rendered instead,
labelled as such in the figure. Note the outputscale is currently pinned
(``baseline.OUTPUTSCALE_FIXED``, ``requires_grad=False``) and can no longer
rail, so on current code "railed" means an ARD lengthscale on
``LENGTHSCALE_BOUNDS``.

Run
---
  python -m experiments.rail_probe                       # weighted-EI, flip=1, seed=3
  python -m experiments.rail_probe --flip 0 --seed 20
  python -m experiments.rail_probe --round 11 --round 12 # specific rounds
  python -m experiments.rail_probe --quick               # 14 rounds
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import pandas as pd

from experiments.sfr_sweep import (
    FULL, QUICK, RESULTS_BASE, _arms, _run_one, _primary_weighted_arm,
)
from sfr.oracle import basin_optima
from sfr.rail_map import closest_to_rail, plot_rail_maps, rail_report, railed_rounds

# Matches sfr_sweep's per-round renders, which read the same 401^2 sweep.
_OPT_GRID = 201


def _pick_arm(name: str | None):
    arms = _arms("both")
    if name is None:
        name = _primary_weighted_arm(arms)
    for arm in arms:
        if arm[0] == name:
            return arm
    raise SystemExit(f"unknown arm {name!r}; choose from "
                     + ", ".join(a[0] for a in arms))


def main(flip: float, seed: int, arm_name: str | None, rounds: list[int],
         max_rounds: int, cfg: dict, beta: float, gamma: float,
         out_dir: Path) -> None:
    arm = _pick_arm(arm_name)
    print(f"running {arm[0]}  flip={flip}  seed={seed}  "
          f"n_rounds={cfg['n_rounds']} ...", flush=True)
    fr, _, tree, log = _run_one(flip, seed, arm, beta, gamma, cfg,
                               capture_models=True)
    print(f"  final regret = {fr:.4f}", flush=True)

    railed = railed_rounds(log)
    print(f"\nrailed rounds: {railed if railed else 'none'}")
    for rec in log:
        hits, prox = rail_report(rec)
        if hits:
            print(f"  round {rec.round:>2}  "
                  + ", ".join(f"{n}={v:.4g} @ {side}" for n, v, side in hits))

    if rounds:
        chosen = [r for r in rounds if 0 <= r < len(log)]
        bad = sorted(set(rounds) - set(chosen))
        if bad:
            print(f"  ignoring out-of-range rounds {bad}")
    elif railed:
        chosen = railed[:max_rounds]
    else:
        # Not an error: with the outputscale pinned, a run can legitimately keep
        # every hyperparameter interior. Rendering the most extreme round still
        # answers the question the plot exists for — the figure says in its own
        # title that nothing railed, so the output cannot be misread as one that
        # did.
        fallback = closest_to_rail(log)
        if fallback is None:
            raise SystemExit("no round produced a fit — nothing to plot")
        print(f"  no round railed; rendering the closest, round {fallback}")
        chosen = [fallback]

    optima = [(float(x_star[0]), float(x_star[1]))
              for _, (x_star, _) in basin_optima(flip, per_axis=_OPT_GRID).items()]

    rows = []
    for r in chosen:
        out = out_dir / f"maps_round_{r:02d}.png"
        stats = plot_rail_maps(tree, log, r, out, flip=flip, optima=optima,
                               arm=arm[0], seed=seed)
        rows.append(dict(flip=flip, seed=seed, arm=arm[0],
                         railed=bool(rail_report(log[r])[0]), **stats))
        print(f"\nround {r:02d} -> {out}")
        print(f"  mu   ptp(basin)={stats['mu_ptp_basin']:.4g}  "
              f"({stats['mu_flatness']:.1%} of domain ptp)")
        print(f"  sd   [{stats['sd_min_basin']:.4g}, {stats['sd_max_basin']:.4g}]  "
              f"plateau={stats['sd_plateau_frac']:.1%}")
        print(f"  EI   max={stats['ei_max_basin']:.4g}  "
              f"tie={stats['ei_tie_frac']:.1%}  "
              f"span={stats['ei_tie_span']:.3g} "
              f"({stats['ei_tie_span_frac']:.0%} of basin diagonal)")
        print(f"  argmax in-basin=({stats['ei_argmax_basin0']:.3f}, "
              f"{stats['ei_argmax_basin1']:.3f})  global=("
              f"{stats['ei_argmax_global0']:.3f}, "
              f"{stats['ei_argmax_global1']:.3f})  gap={stats['ei_argmax_gap']:.3f}")

    csv = out_dir / "rail_map.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"\nWrote {len(rows)} rows -> {csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--flip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=3,
                   help="run seed (sweep convention: s*17 + 3).")
    p.add_argument("--arm", default=None,
                   help="arm name (default: the sweep's primary weighted arm).")
    p.add_argument("--round", type=int, action="append", default=[],
                   dest="rounds",
                   help="render this round instead of the railed ones; repeatable.")
    p.add_argument("--max-rounds", type=int, default=3,
                   help="cap on how many railed rounds to render (default 3).")
    p.add_argument("--quick", action="store_true", help="14 rounds instead of 28.")
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--tag", default="rail_map",
                   help="outputs land in results/sfr/<tag>/ (default rail_map).")
    p.add_argument("--force", action="store_true",
                   help="allow writing into a tag directory that already has "
                        "results in it.")
    args = p.parse_args()

    out_dir = RESULTS_BASE / args.tag
    # Same rule the sweep follows: a results directory is not a scratch pad, and
    # a diagnostic that quietly replaces the figures you were comparing against
    # is worse than one that refuses.
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise SystemExit(
            f"{out_dir} already has results in it — pass --tag <new> to write "
            f"somewhere else, or --force to overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    main(flip=args.flip, seed=args.seed, arm_name=args.arm, rounds=args.rounds,
         max_rounds=args.max_rounds, cfg=QUICK if args.quick else FULL,
         beta=args.beta, gamma=args.gamma, out_dir=out_dir)
