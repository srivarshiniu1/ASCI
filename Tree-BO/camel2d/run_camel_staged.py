"""Staged tree-BO on the 2-D Six-Hump Camel: chain / backtrack / weights.

Same tree loop as the Forrester runs (backtrack.run_branching_simulation), which
composes the three stages from two independent optional knobs:

    stage       policy                       weight_fn
    ---------   --------------------------   -----------------------
    chain       None                         None
    backtrack   BacktrackPolicy(...)         None
    weights     BacktrackPolicy(...)         ExpProductWeight(...)

Run each stage independently; outputs are namespaced by --tag under results/.

    python camel2d/run_camel_staged.py --stage chain     --tag chain_v1
    python camel2d/run_camel_staged.py --stage backtrack --tag bt_v1
    python camel2d/run_camel_staged.py --stage weights   --tag wt_v1
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

from backtrack.policy import BacktrackPolicy
from weights import ExpProductWeight
from camel2d.staged_loop import run_staged_nd
from bench.metrics import simple_regret
from camel2d.camel import six_hump_camel, BOUNDS, F_GLOBAL
from camel2d.run_camel import plot_regret, plot_trajectory
from camel2d.tree_plot import plot_tree_rounds, plot_tree_grid

RESULTS = Path(__file__).parent / "results"

# --- Domain-scaled knobs (see run_camel.py for the trust-radius rationale) ---
TRUST_RADIUS_2D = 0.6
NOISE_SCALE = 0.1          # near-noiseless vs the ~[-163, +1] utility spread
BT_GRID_PER_AXIS = 64      # backtrack scoring grid: 64x64 = 4096 points

# BacktrackPolicy: EI-only trigger (kg_m=0), foreign node must beat the active
# trust region's max-NEI by tau x before a jump fires.
POLICY_TAU = 2.0
POLICY_WARM = 3
POLICY_FORCED = 3

# ExpProductWeight: w = exp(-beta*d_topo) * exp(-||x_e - x_B||^2 / (2*ell^2)).
# ell_trust scaled to the 2-D trust region (default 0.25 was tuned for [0,1]).
WEIGHT_BETA = 1.0
WEIGHT_ELL_TRUST = 0.6


def build_bt_grid(per_axis: int = BT_GRID_PER_AXIS) -> torch.Tensor:
    """Dense (per_axis^2, 2) meshgrid over BOUNDS for backtrack EI scoring."""
    xs = torch.linspace(BOUNDS[0, 0], BOUNDS[1, 0], per_axis, dtype=torch.float64)
    ys = torch.linspace(BOUNDS[0, 1], BOUNDS[1, 1], per_axis, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)


def make_stage(stage: str):
    """Return (policy, weight_fn) for the named stage."""
    if stage == "chain":
        return None, None
    policy = BacktrackPolicy(
        tau=POLICY_TAU, warm_rounds=POLICY_WARM,
        forced_rounds=POLICY_FORCED, kg_m=0,
    )
    if stage == "backtrack":
        return policy, None
    if stage == "weights":
        weight_fn = ExpProductWeight(beta=WEIGHT_BETA, ell_trust=WEIGHT_ELL_TRUST)
        return policy, weight_fn
    raise ValueError(f"unknown stage {stage!r}")


def run_all(stage: str, tag: str, n_rounds: int, seeds: list[int]):
    """Run the staged loop for each seed; return (regret_df, runs, total_jumps).

    runs is a list of {seed, tree, log, jumps}, one per seed, in seed order.
    """
    bt_grid = build_bt_grid()
    rows = []
    runs = []
    total_jumps = 0
    for seed in seeds:
        policy, weight_fn = make_stage(stage)   # fresh policy per seed (stateful)
        tree, log = run_staged_nd(
            n_rounds,
            BOUNDS,
            six_hump_camel,
            bt_grid,
            noise_scale=NOISE_SCALE,
            trust_radius=TRUST_RADIUS_2D,
            seed=seed,
            policy=policy,
            weight_fn=weight_fn,
        )
        seed_jumps = sum(rec.jumped for rec in log)
        total_jumps += seed_jumps
        runs.append({"seed": seed, "tree": tree, "log": log, "jumps": seed_jumps})
        best = float("inf")
        for rec in log:
            best = min(best, simple_regret(rec.active_x, six_hump_camel, F_GLOBAL))
            rows.append({
                "stage": stage, "tag": tag, "seed": seed,
                "round": rec.round, "best_regret": best, "jumped": int(rec.jumped),
            })
    return pd.DataFrame(rows), runs, total_jumps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True,
                        choices=["chain", "backtrack", "weights"])
    parser.add_argument("--tag", required=True, help="namespaces outputs under results/<tag>/")
    parser.add_argument("--quick", action="store_true",
                        help="3 seeds x 12 rounds (default: 10 x 25)")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=None,
                        help="run seeds 0..N-1 (default 10, or 3 with --quick)")
    parser.add_argument("--no-tree-maps", action="store_true",
                        help="skip per-round tree frames + per-seed grid")
    parser.add_argument("--map-seed", type=int, default=None,
                        help="seed for the per-round frames (default: most jumps)")
    parser.add_argument("--map-all-seeds", action="store_true",
                        help="per-round frames for EVERY seed -> tree_rounds/seed_XX/")
    args = parser.parse_args()

    if args.quick:
        n_rounds, n_seeds = 12, 3
    else:
        n_rounds, n_seeds = 25, 10
    if args.rounds is not None:
        n_rounds = args.rounds
    if args.seeds is not None:
        n_seeds = args.seeds
    seeds = list(range(n_seeds))

    out_dir = RESULTS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    df, runs, total_jumps = run_all(args.stage, args.tag, n_rounds, seeds)

    df.to_csv(out_dir / "regret.csv", index=False)
    plot_regret(df, out_dir / "regret.png")
    plot_trajectory(runs[0]["tree"], runs[0]["log"], out_dir / "trajectory.png")

    if not args.no_tree_maps:
        if args.map_all_seeds:
            # Per-round frames for EVERY seed, one subfolder each.
            for run in runs:
                plot_tree_rounds(run["tree"], run["log"],
                                 out_dir / "tree_rounds" / f"seed_{run['seed']:02d}",
                                 run["seed"], args.stage)
            print(f"[{args.tag}] per-round tree frames for all {len(runs)} seeds "
                  f"-> {out_dir}/tree_rounds/seed_XX/")
        else:
            # Per-round frames for the most illustrative seed (most jumps; the
            # first seed when nothing jumped, e.g. the chain arm).
            if args.map_seed is not None:
                map_run = next(r for r in runs if r["seed"] == args.map_seed)
            else:
                map_run = max(runs, key=lambda r: r["jumps"])
            plot_tree_rounds(map_run["tree"], map_run["log"],
                             out_dir / "tree_rounds", map_run["seed"], args.stage)
            print(f"[{args.tag}] per-round tree frames for seed {map_run['seed']} "
                  f"({map_run['jumps']} jumps) -> {out_dir}/tree_rounds/")
        plot_tree_grid(runs, out_dir / "trees_all_seeds.png", args.stage, n_rounds)

    final = df[df["round"] == n_rounds - 1]["best_regret"]
    print(f"[{args.tag}] stage={args.stage}  seeds={n_seeds}  rounds={n_rounds}  "
          f"F*={F_GLOBAL:.4f}")
    print(f"[{args.tag}] final best regret — mean {final.mean():.4f}, "
          f"min {final.min():.4f}, max {final.max():.4f}")
    if args.stage != "chain":
        print(f"[{args.tag}] total backtrack jumps across all seeds: {total_jumps}")
    print(f"[{args.tag}] wrote results to {out_dir}/")


if __name__ == "__main__":
    main()
