"""Benchmark-validation sweep for SignFlippedRidge — the GATE before any arm.

Sweeps ``flip`` and reports ``foreign_edge_accuracy`` at each: fit the stock
(w == 1) weighted GP on basin-A comparisons only, then score held-out basin-B
comparisons. The benchmark is only worth running downstream if flip=1 drives
foreign-edge accuracy *below 0.5* — the regime where a foreign edge is actively
wrong and suppressing it can beat using it.

Expected shape: ~0.7+ at flip=0, monotonically decreasing, <0.5 at flip=1.
If it never drops below 0.5, rho is too weak relative to the basin term.

Run:  python -m experiments.validate_sfr
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from bench.metrics import foreign_edge_accuracy
from bench.sign_flipped_ridge import DIM, RHO, region, sign_flipped_ridge

FLIPS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_POOL = 800          # candidate points; ~half land in each basin
SEED = 0
RESULTS_DIR = "results"


def _make_edges(flip: float, rho: float):

    rng = np.random.default_rng(SEED)
    pool = torch.as_tensor(rng.random((N_POOL, DIM)), dtype=torch.float64)
    u = sign_flipped_ridge(pool, flip=flip, rho=rho)
    order = rng.permutation(N_POOL)
    edges = []
    for a, b in zip(order[0::2], order[1::2]):
        ua, ub = float(u[a]), float(u[b])
        if ua == ub:
            continue
        w, l = (a, b) if ua > ub else (b, a)
        edges.append((pool[w].tolist(), pool[l].tolist()))
    return edges


def main(rho: float = RHO) -> list[float]:
    accs: list[float] = []
    print(f"SignFlippedRidge foreign-edge-accuracy sweep  (rho={rho}, seed={SEED})")
    for flip in FLIPS:
        edges = _make_edges(flip, rho)
        acc = foreign_edge_accuracy(edges, region, target_region=1, run_seed=SEED)
        accs.append(acc)
        print(f"  flip={flip:.2f}   foreign_edge_accuracy={acc:.3f}   (n_edges={len(edges)})")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(FLIPS, accs, "o-", color="#c0392b")
    ax.axhline(0.5, ls="--", color="gray", lw=1)
    ax.set_xlabel("flip")
    ax.set_ylabel("foreign-edge accuracy (train A -> predict B)")
    ax.set_title(f"SignFlippedRidge gate  (rho={rho})")
    ax.set_ylim(0.0, 1.0)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "validate_sfr.png")
    fig.savefig(out, dpi=130)
    print(f"  plot -> {out}")

    flip1 = accs[-1]
    monotone = all(a >= b - 1e-9 for a, b in zip(accs, accs[1:]))
    print("\nGATE:")
    print(f"  flip=1 accuracy = {flip1:.3f}  ->  {'PASS (<0.5)' if flip1 < 0.5 else 'FAIL (>=0.5)'}")
    print(f"  monotonically non-increasing: {monotone}")
    if flip1 >= 0.5:
        print("  Foreign edges are not actively wrong at defaults. Raise rho and")
        print("  re-check the mode-equality test before proceeding to any arm.")
    return accs


if __name__ == "__main__":
    main()
