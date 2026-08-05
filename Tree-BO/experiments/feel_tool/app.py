"""feel_tool — an interactive "feel" for the weighting layer's two knobs.

Re-runs the *exact* scripted-SFR weighted arm from ``experiments.sfr_sweep``
whenever (β, ℓ_trust) change, then lets you scrub through the rounds of that one
run in the browser. The heavy work (28 GP fits) happens once per (β, ℓ) on the
server; round-scrubbing is pure client-side replay of the returned array.

The run is *not* a parallel loop: ``/run`` calls ``sfr_sweep._run_one`` with the
same arguments the sweep's weighted arm uses —

    _run_one(flip=1, seed=54, fork_round=FULL["fork_round"],
             weight_fn=ExpProductWeight(beta, ell_trust=ell),
             cfg=FULL, capture_models=True)

so what you scrub is byte-for-byte the trajectory the sweep would have logged.

Per round we return, off that round's captured GP snapshot and reconstructed
round-r tree:
  * posterior mean+var on a 200-pt slice along RIDGE_AXIS through the active node
  * the per-edge weight decomposition recomputed at round r against round r's
    active x_B: {x_e, d_topo, dist_to_xB, f_topo, g_spatial, w}
  * active node / phase / basin / forked / incumbent regret + the loop's own
    per-round diagnostics (w_foreign_*, n_silenced, d_topo_max, sigma_median).

Run:
    python -m experiments.feel_tool.app            # serve on http://127.0.0.1:8765
    python -m experiments.feel_tool.app --port 9000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

warnings.filterwarnings("ignore")

# experiments/feel_tool/app.py  ->  Tree-BO  (three dirnames up)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from baseline import qLogNoisyExpectedImprovement
from bench.sign_flipped_ridge import RIDGE_AXIS
from branch_tree import Tree
from experiments.sfr_sweep import FULL, _run_one
from sfr.oracle import basin_optima, utility
from weights import ExpProductWeight, edge_features, W_MAX, W_MIN

FLIP = 1.0
SEED = 54              # sweep seed s*17+3 with s=3 (results dir seed_0054)
SLICE_N = 200          # points on the 1-D ridge-axis posterior slice
GRID_N = 64            # per-axis resolution of the truth / GP-mean maps
EI_GRID_N = 32         # coarser grid for the (pricier) acquisition surface
EI_MC_SAMPLES = 32     # QMC samples for qNEI — small keeps the grid interactive
EI_FLOOR_PCT = 80      # display floor: show only the top (100-pct)% of the surface
TRUST_RADIUS = FULL["trust_radius"]   # ball the loop proposes within (0.25)
_SPLIT_VALUE = 0.5     # x0 basin split (sfr.scripted_loop._SPLIT_VALUE)

_STATIC = Path(__file__).parent / "static"

# Cache runs by (β, ℓ) rounded to 2 decimals — one compiled trajectory per knob
# setting. Guarded by a lock because the run itself is not re-entrant (global
# torch RNG seeding) and ThreadingHTTPServer may overlap requests.
_cache: dict[tuple[float, float], dict] = {}
_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Round-r tree reconstruction
# --------------------------------------------------------------------------- #

def _reconstruct_tree_at_round(full_tree: Tree, log, r: int) -> tuple[Tree, dict]:
    """Rebuild the tree exactly as it stood when round ``r``'s weights were computed.

    The loop computes ``weight_fn(tree.edges, x_B, tree)`` *after* setting the
    round-r winner active, with the tree holding every node/edge through round r
    and nothing later. Reconstructing that state (rather than reusing the final
    tree) matters because ``is_branch_point`` — and therefore ``d_topo`` — depends
    on how many children were explored, which keeps growing after round r.

    Node ids encode creation order (parent before child, rounds non-decreasing),
    so we keep every node whose creation round <= r and replay them in id order.
    Structural nodes (root, the scripted fork B-node) never appear in an edge;
    their creation round is inferred from their earliest child's round.
    """
    node_round: dict[int, int] = {}
    for e in full_tree.edges:
        for nid in (e.winner, e.loser):
            node_round[nid] = min(node_round.get(nid, e.round), e.round)

    def creation_round(nid: int) -> int:
        if nid in node_round:
            return node_round[nid]
        child_rounds = [node_round[c] for c in full_tree.children(nid) if c in node_round]
        return min(child_rounds) if child_rounds else 0

    keep = [nid for nid in sorted(full_tree.nodes) if creation_round(nid) <= r]

    new = Tree()
    remap: dict[int, int] = {}
    for nid in keep:  # ascending id ⇒ parent already remapped
        node = full_tree.node(nid)
        parent = None if node.parent is None else remap[node.parent]
        remap[nid] = new.add_node(node.x, parent)
    for e in full_tree.edges:
        if e.round <= r:
            new.add_edge(remap[e.winner], remap[e.loser], e.round)
    new.set_active(remap[log[r].winner_id])
    return new, remap


def _tree_nodes(full_tree: Tree) -> list:
    """Flat node list for the tree overlay — positions, role, parent, birth round.

    Node position / role / parent are append-only facts (they never change over
    rounds), so one global list is emitted and the client filters it to
    ``round <= r``. ``role`` is ``winner`` (was selected in its comparison),
    ``loser`` (was rejected), or ``node`` (structural: root and the scripted fork
    B-node, which never compete). ``r`` is the round the node was created — used
    client-side to paint the *current* round's losers a distinct dark grey.
    """
    node_round: dict[int, int] = {}
    for e in full_tree.edges:
        for nid in (e.winner, e.loser):
            node_round[nid] = min(node_round.get(nid, e.round), e.round)
    winners = {e.winner for e in full_tree.edges}
    losers = {e.loser for e in full_tree.edges}

    def creation_round(nid: int) -> int:
        if nid in node_round:
            return node_round[nid]
        crs = [node_round[c] for c in full_tree.children(nid) if c in node_round]
        return min(crs) if crs else 0

    out = []
    for nid in sorted(full_tree.nodes):
        node = full_tree.node(nid)
        px = full_tree.node(node.parent).x if node.parent is not None else None
        role = "winner" if nid in winners else ("loser" if nid in losers else "node")
        out.append({
            "x": [_finite(node.x[0]), _finite(node.x[1])],
            "p": [_finite(px[0]), _finite(px[1])] if px is not None else None,
            "role": role,
            "r": int(creation_round(nid)),
        })
    return out


# --------------------------------------------------------------------------- #
# Per-round extraction
# --------------------------------------------------------------------------- #

def _finite(x):
    """JSON-safe scalar: non-finite floats become null."""
    xf = float(x)
    return xf if math.isfinite(xf) else None


def _finite_list(arr):
    return [_finite(v) for v in np.asarray(arr, dtype=float).reshape(-1)]


def _posterior_slice(model, active_x: np.ndarray, t_grid: torch.Tensor):
    """(mean, var) of the GP posterior along RIDGE_AXIS through ``active_x``."""
    if model is None:
        return None, None
    pts = torch.tensor(active_x, dtype=torch.float64).repeat(SLICE_N, 1)
    pts[:, RIDGE_AXIS] = t_grid
    with torch.no_grad():
        post = model.posterior(pts)
        mean = post.mean.reshape(-1).cpu().numpy()
        var = post.variance.reshape(-1).cpu().numpy()
    return mean, var


def _posterior_at(model, X: np.ndarray):
    """Posterior mean at a batch of full-D points (for edge markers)."""
    if model is None or len(X) == 0:
        return np.zeros(len(X))
    with torch.no_grad():
        pts = torch.tensor(X, dtype=torch.float64)
        return model.posterior(pts).mean.reshape(-1).cpu().numpy()


# --------------------------------------------------------------------------- #
# 2-D contour maps (ground truth · GP mean · EI) — mirrors sfr.tree_plot
# --------------------------------------------------------------------------- #

def _grid_2d(n: int):
    """(axis ticks, (n*n, 2) grid) over normalised [0,1]^2, meshgrid xy order.

    z reshaped to (n, n) has z[i][j] at (x0=xs[j], x1=xs[i]) — so on the client
    x0 (basin axis) is the horizontal axis and x1 (ridge axis) the vertical,
    matching the stored results maps.
    """
    xs = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    return xs, grid


def _as_2d(vals, n: int) -> list:
    """Flat (n*n,) → nested n×n list, non-finite → null (JSON-safe heatmap z)."""
    a = np.asarray(vals, dtype=float).reshape(n, n)
    return [[(float(v) if math.isfinite(float(v)) else None) for v in row] for row in a]


def _gp_mean_grid(model, grid):
    if model is None:
        return None
    with torch.no_grad():
        m = model.posterior(grid).mean.reshape(-1).cpu().numpy()
    return _as_2d(m, GRID_N)


def _acq_grid(model, grid, active_x):
    """The loop's own acquisition — qLogNoisyExpectedImprovement — as a surface.

    This is the exact acqf ``sfr.trust_ball.propose_candidates_ball`` optimises,
    so the map shows where the loop actually *wants* to sample. Analytic LogEI
    was rejected: with a strong incumbent no grid point beats ``best_f``, so its
    improvement term vanishes and it degenerates into a monotone image of the
    posterior mean (Spearman ρ≈0.8–0.99). qNEI integrates over the *uncertain*
    incumbent, so it stays genuinely distinct from the mean (ρ≈0.4–0.6).

    Evaluated on the coarse ``EI_GRID_N`` grid with a small QMC sampler and
    ``prune_baseline`` — a dense qNEI grid is what made the naïve version hang.

    The next-sample marker is the acqf argmax **restricted to the region the loop
    may actually propose in** — the active node's basin ∩ the trust ball centred
    on it. The unconstrained argmax sits in far domain corners the loop can never
    reach, so it would misrepresent the decision. Returns (z 2-D, next [x0,x1],
    zmin = the display floor so only the informative top of the surface shows).
    """
    if model is None:
        return None, None, None
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([EI_MC_SAMPLES]), seed=0)
    acqf = qLogNoisyExpectedImprovement(
        model, X_baseline=model.datapoints, sampler=sampler, prune_baseline=True
    )
    with torch.no_grad():
        v = acqf(grid.unsqueeze(1)).reshape(-1).cpu().numpy()

    g = grid.cpu().numpy()
    ax = np.asarray(active_x, dtype=float)
    same_basin = (g[:, 0] <= _SPLIT_VALUE) == (ax[0] <= _SPLIT_VALUE)
    in_ball = np.linalg.norm(g - ax, axis=1) <= TRUST_RADIUS
    for mask in (same_basin & in_ball, same_basin, np.ones(len(g), bool)):
        if mask.any():
            j = int(np.argmax(np.where(mask, v, -np.inf)))
            break
    next_pt = [float(g[j, 0]), float(g[j, 1])]
    finite = v[np.isfinite(v)]
    zmin = _finite(np.percentile(finite, EI_FLOOR_PCT)) if finite.size else None
    return _as_2d(v, EI_GRID_N), next_pt, zmin


def _round_edges(full_tree, log, r, beta, ell):
    """Per-edge weight decomposition recomputed at round r vs round r's x_B."""
    tree_r, _ = _reconstruct_tree_at_round(full_tree, log, r)
    x_B = list(log[r].active_x)
    edges = tree_r.edges
    if not edges:
        return [], tree_r

    d_topo, sq_dist, lineage = edge_features(edges, x_B, tree_r)
    f_topo = np.exp(-beta * d_topo)
    g_spatial = np.exp(-sq_dist / (2.0 * ell ** 2))
    # Mirror the exemption. This tool reimplements the formula rather than
    # calling the weight function, so that ``f_topo``/``g_spatial`` can be shown
    # as separate columns — which means the exemption has to be applied here too
    # or the tool displays a weight no run ever used. ``lineage`` is the shipped
    # predicate (anchor is an ancestor-or-self of active), not ``d_topo == 0``.
    w = np.where(lineage, W_MAX, np.clip(f_topo * g_spatial, W_MIN, W_MAX))
    x_e = np.array([tree_r.node(e.winner).x for e in edges], dtype=float)  # (n, d)
    post_mean = _posterior_at(log[r].model, x_e)

    out = []
    for i, e in enumerate(edges):
        out.append({
            "x_e": [_finite(v) for v in x_e[i]],
            "x_axis": _finite(x_e[i][RIDGE_AXIS]),
            "post_mean": _finite(post_mean[i]),
            "d_topo": int(d_topo[i]),
            "lineage": bool(lineage[i]),
            "dist_to_xB": _finite(math.sqrt(max(0.0, float(sq_dist[i])))),
            "f_topo": _finite(f_topo[i]),
            "g_spatial": _finite(g_spatial[i]),
            "w": _finite(w[i]),
            "round": int(e.round),
        })
    return out, tree_r


# --------------------------------------------------------------------------- #
# Full run
# --------------------------------------------------------------------------- #

def compute_run(beta: float, ell: float) -> dict:
    """Run the weighted arm once and serialise the per-round scrub array."""
    # Exactly the sweep's weighted-arm invocation.
    _, curve, tree, log = _run_one(
        FLIP, SEED, FULL["fork_round"],
        ExpProductWeight(beta=beta, ell_trust=ell),
        FULL, capture_models=True,
    )

    t_grid = torch.linspace(0.0, 1.0, SLICE_N, dtype=torch.float64)

    # Static (flip-only) 2-D layer: axis ticks, true-utility contour, per-basin
    # optima — computed once and reused by every round's map overlay.
    xs2d, grid2d = _grid_2d(GRID_N)
    xs_ei, grid_ei = _grid_2d(EI_GRID_N)   # coarser grid for the acquisition
    with torch.no_grad():
        true_u = utility(FLIP)(grid2d).reshape(-1).cpu().numpy()
    optima = [[float(x[0]), float(x[1])]
              for _, (x, _) in basin_optima(FLIP).items()]

    rounds = []
    for r, rec in enumerate(log):
        active_x = np.asarray(rec.active_x, dtype=float)
        mean, var = _posterior_slice(rec.model, active_x, t_grid)
        edges, _ = _round_edges(tree, log, r, beta, ell)
        ei_2d, ei_argmax, ei_zmin = _acq_grid(rec.model, grid_ei, active_x)
        inc = rec.best_so_far_x
        diag = rec.diagnostics or {}
        rounds.append({
            "round": r,
            "phase": rec.phase,
            "basin": "A" if rec.active_basin == 0 else "B",
            "forked": bool(rec.forked),
            "active_x": [_finite(v) for v in active_x],
            "active_axis": _finite(active_x[RIDGE_AXIS]),
            "incumbent": [_finite(v) for v in inc] if inc is not None else None,
            "incumbent_regret": _finite(curve[r]),
            "has_model": rec.model is not None,
            "posterior": {
                "mean": _finite_list(mean) if mean is not None else None,
                "var": _finite_list(var) if var is not None else None,
            },
            "gp_mean_2d": _gp_mean_grid(rec.model, grid2d),
            "ei_2d": ei_2d,
            "ei_argmax": ei_argmax,
            "ei_zmin": ei_zmin,
            "edges": edges,
            "diagnostics": {
                "n_edges": diag.get("n_edges"),
                "n_foreign": diag.get("n_foreign"),
                "d_topo_max": diag.get("d_topo_max"),
                "w_foreign_min": _finite(diag.get("w_foreign_min", float("nan"))),
                "w_foreign_median": _finite(diag.get("w_foreign_median", float("nan"))),
                "w_foreign_max": _finite(diag.get("w_foreign_max", float("nan"))),
                "n_silenced": diag.get("n_silenced"),
                "sigma_median": _finite(diag.get("sigma_median", float("nan"))),
                "fit_ok": diag.get("fit_ok"),
            },
        })

    return {
        "beta": round(beta, 2),
        "ell": round(ell, 2),
        "flip": FLIP,
        "seed": SEED,
        "fork_round": FULL["fork_round"],
        "n_rounds": FULL["n_rounds"],
        "ridge_axis": RIDGE_AXIS,
        "slice_grid": [float(v) for v in t_grid.tolist()],
        "grid_n": GRID_N,
        "grid2d": [float(v) for v in xs2d.tolist()],
        "grid2d_ei": [float(v) for v in xs_ei.tolist()],
        "trust_radius": TRUST_RADIUS,
        "true_utility": _as_2d(true_u, GRID_N),
        "optima": optima,
        "nodes": _tree_nodes(tree),
        "final_regret": _finite(curve[-1]),
        "rounds": rounds,
    }


def get_run(beta: float, ell: float) -> dict:
    key = (round(float(beta), 2), round(float(ell), 2))
    with _lock:
        if key not in _cache:
            _cache[key] = compute_run(key[0], key[1])
        return _cache[key]


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter console
        sys.stderr.write("  " + (fmt % args) + "\n")

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = (_STATIC / "index.html").read_bytes()
            self._send(200, html, "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/run":
            self._send(404, b"not found", "text/plain")
            return
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
            beta = float(req.get("beta", 1.0))
            ell = float(req.get("ell", 0.25))
            if ell <= 0:
                raise ValueError("ell must be > 0")
        except Exception as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            return
        key = (round(beta, 2), round(ell, 2))
        cached = key in _cache
        print(f"  /run beta={key[0]} ell={key[1]}  ({'cache' if cached else 'RUN'})",
              flush=True)
        data = get_run(beta, ell)
        data["cached"] = cached
        self._send(200, json.dumps(data).encode(), "application/json")


def main():
    p = argparse.ArgumentParser(description="feel_tool — interactive SFR weighting scrubber.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print("=" * 60)
    print("feel_tool — scripted SFR weighted arm (flip=1, seed=54, FULL)")
    print(f"  open:  {url}")
    print("  move β / ℓ_trust sliders (fires on release) to re-run;")
    print("  the round slider scrubs the cached run instantly.")
    print("=" * 60, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
        srv.shutdown()


if __name__ == "__main__":
    main()
