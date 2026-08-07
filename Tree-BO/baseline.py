"""BO with tree structure.

Each round the designer is shown 3 candidates branching from the active node,
selects one (winner), and the two unselected designs become losers. Comparisons
are stored as an immutable edge log. From round 3 onward a single latent-utility
GP is refit and proposes the next 3 candidates via acquisition.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor
import gpytorch
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.priors import GammaPrior
from gpytorch.constraints import Interval

from botorch.fit import fit_gpytorch_mll
from botorch.exceptions.errors import ModelFittingError
from botorch.models import PairwiseGP, PairwiseLaplaceMarginalLogLikelihood
from botorch.acquisition import qLogNoisyExpectedImprovement
from botorch.optim import optimize_acqf

from branch_tree import Tree, emit_round

# Parity constants: every arm must use exactly these values so comparisons
# are not confounded by acquisition-strategy differences.
TRUST_RADIUS: float = 0.3
WARMUP_ROUNDS: int = 5

# Minimum pairwise L-inf separation enforced among a round's 3 candidates.
# optimize_acqf's q=3 joint restarts can converge multiple points to the same
# (often boundary) optimum when the acquisition surface is locally flat; a
# duplicate pair gives the oracle two identical designs to choose between,
# so the resulting edge carries zero preference information.
MIN_CANDIDATE_SEP: float = 1e-2


# ---------------------------------------------------------------------------
# GP helpers
# ---------------------------------------------------------------------------

def _tree_to_model_inputs(tree: Tree) -> tuple[Tensor, Tensor]:
    """Return (datapoints, comparisons) for PairwiseGP.

    datapoints  : (n_nodes, d) float64  — row i = node i's design location.
    comparisons : (n_edges, 2) long     — [winner_id, loser_id] per edge.
    Node ids are 0..n-1 (guaranteed by branch_tree), so they index directly
    into rows of datapoints.
    """
    nodes = tree.nodes
    d = len(next(iter(nodes.values())).x)

    datapoints = torch.zeros((len(nodes), d), dtype=torch.float64)
    for nid, node in nodes.items():
        datapoints[nid] = torch.tensor(node.x, dtype=torch.float64)

    comparisons = torch.tensor(
        [[e.winner, e.loser] for e in tree.edges], dtype=torch.long
    )
    return datapoints, comparisons


#: Hyperparameter boxes, named so the exact-bound restoration below and the
#: constraint construction cannot drift apart.
LENGTHSCALE_BOUNDS = (0.05, 2.0)
# Retained as the constraint interval even though the outputscale is no longer
# fitted: OUTPUTSCALE_FIXED must sit strictly inside it for the sigmoid
# transform to round-trip, and keeping the interval wide is what makes that
# true. See _make_covar_module for why the parameter is frozen by
# requires_grad rather than by narrowing these bounds.
OUTPUTSCALE_BOUNDS = (0.1, 10.0)
# The pinned signal scale. 1.0 with sigma_base = 1.0 sets the identified
# ratio s/sigma_e to 1 — the canonical representative of the affine equivalence
# class that preference data cannot resolve (see bench/metrics.rank_correlation
# on why utility is identified only up to a positive affine transform).
OUTPUTSCALE_FIXED: float = 1.0


def _set_exact_bounds(constraint, bounds: tuple[float, float]) -> None:
    """Rewrite an ``Interval``'s bounds as exact float64.

    ``lower_bound``/``upper_bound`` are registered buffers, so assigning a
    tensor to the attribute replaces the buffer in place on the constraint —
    which is a module we just constructed and own outright, not anything a
    caller handed us.
    """
    lower, upper = bounds
    constraint.lower_bound = torch.as_tensor(lower, dtype=torch.float64)
    constraint.upper_bound = torch.as_tensor(upper, dtype=torch.float64)


def _make_covar_module(dim: int) -> ScaleKernel:
    """Matern(5/2) kernel with lengthscale/outputscale pinned to domain scale.

    Returned in float64, converted explicitly after construction. The ``dtype=``
    keyword these kernels accept does *not* set the parameter dtype — gpytorch
    takes it into ``**kwargs`` and drops it, so passing ``torch.float64`` there
    produced float32 raw parameters and a lengthscale of 1.024999976158142
    instead of 1.025. That went unnoticed because every consumer either promoted
    the module (``PairwiseGP`` matches its float64 datapoints) or converted it at
    the point of use, so the only visible trace was float32 rounding in the
    initial hyperparameters.

    The assertion is on the *raw* parameters rather than the transformed
    lengthscale, because the transform runs in the dtype of whatever it is
    handed: a float32 raw parameter read through a float64 constraint can print
    as a convincing float64 value. Raw is where the dtype actually lives.
    """
    base_kernel = MaternKernel(
        nu=2.5,
        ard_num_dims=dim,
        lengthscale_prior=GammaPrior(3.0, 6.0),
        lengthscale_constraint=Interval(*LENGTHSCALE_BOUNDS),
    )
    covar = ScaleKernel(
        base_kernel,
        outputscale_constraint=Interval(*OUTPUTSCALE_BOUNDS),
    ).to(torch.float64)

    # ``Interval`` stores its bounds as float32 whatever it is handed — passing
    # float64 tensors makes it worse, not better, because they round-trip
    # through float32 twice. Widening the module afterwards preserves the
    # rounding rather than undoing it, so 0.05 stays 0.05000000074505806 and the
    # initial lengthscale lands on 1.025000000372529. Restore the bounds to
    # their exact float64 values so the transform is exact.
    _set_exact_bounds(covar.base_kernel.raw_lengthscale_constraint, LENGTHSCALE_BOUNDS)
    _set_exact_bounds(covar.raw_outputscale_constraint, OUTPUTSCALE_BOUNDS)

    # Outputscale is pinned, not fitted. In a probit pairwise model the data
    # constrain only the ratio s/sigma_e: P(win) = Phi(s * df_unit / sigma_e),
    # so scaling s and sigma_e together leaves the likelihood identical. Under
    # near-separation the MLE for that ratio does not exist — the likelihood
    # increases monotonically toward infinite confidence — and the optimizer
    # walks s to whichever end of OUTPUTSCALE_BOUNDS it is heading for. Measured
    # on the 4-seed quick sweep: 59 of 75 fitted rounds sat at 10.00 and 8 more
    # at 0.10, i.e. 89% of fits ended on a bound rather than at an interior
    # optimum. A flat posterior mean is the downstream symptom, and it is what
    # drives EI to the corners of the trust region — 44% of post-warmup selected
    # points landed exactly on the box boundary.
    #
    # sigma_base is already fixed at 1.0 (weighted_gp.SIGMA_BASE, never
    # optimized), so pinning s = 1.0 fixes the identified ratio at 1 and closes
    # the degree of freedom rather than moving it to the other parameter.
    #
    # requires_grad_(False) is the mechanism, deliberately: collapsing
    # OUTPUTSCALE_BOUNDS to [1, 1] would leave raw_outputscale in the graph with
    # a zero-width sigmoid transform, whose gradient is 0/0. The bounds stay as
    # they are and the parameter simply leaves the optimizer's list.
    with torch.no_grad():
        covar.outputscale = torch.as_tensor(OUTPUTSCALE_FIXED, dtype=torch.float64)
    covar.raw_outputscale.requires_grad_(False)

    for name, param in covar.named_parameters():
        if param.dtype is not torch.float64:
            raise AssertionError(
                f"{name} is {param.dtype}, expected torch.float64 — the "
                "explicit .to() after construction did not take"
            )
    return covar


def fit_model(tree: Tree) -> PairwiseGP:
    """Fit a BoTorch PairwiseGP on the full comparison log."""
    datapoints, comparisons = _tree_to_model_inputs(tree)
    model = PairwiseGP(
        datapoints, comparisons, covar_module=_make_covar_module(datapoints.shape[-1])
    )
    mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    model.eval()
    return model


_RETRY_JITTER = [1e-8, 1e-6, 1e-4, 1e-3, 1e-2]


def _fit_pairwise_gp(
    datapoints: Tensor,
    comparisons: Tensor,
    *,
    run_seed: int,
    round_idx: int,
    n_attempts: int = 5,
) -> Optional[PairwiseGP]:
    """Fit PairwiseGP with deterministic retries on ModelFittingError.

    Each attempt re-instantiates the model (fresh hyperparameter draw) . The torch seed for attempt k is derived from
    (run_seed, round_idx, k) so two callers with identical data — e.g. Arm A
    and Arm B on the same seed — recover identically and stay in parity.

    Returns the fitted model, or None if every attempt fails.
    """
    for attempt in range(n_attempts):
        retry_seed = (run_seed * 1_000_000 + round_idx * 1_000 + attempt) % (2 ** 32)
        torch.manual_seed(retry_seed)
        jitter = _RETRY_JITTER[min(attempt, len(_RETRY_JITTER) - 1)]
        try:
            model = PairwiseGP(
                datapoints, comparisons,
                covar_module=_make_covar_module(datapoints.shape[-1]),
            )
            mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
            with gpytorch.settings.cholesky_jitter(jitter):
                fit_gpytorch_mll(mll)
            model.eval()
            return model
        except ModelFittingError:
            continue
    return None


def _local_bounds(active_x: Tensor, bounds: Tensor, radius: float) -> Tensor:
    """Box of half-width `radius` centred at active_x, clipped to global bounds."""
    lo = torch.clamp(active_x - radius, bounds[0], bounds[1])
    hi = torch.clamp(active_x + radius, bounds[0], bounds[1])
    return torch.stack([lo, hi])


def _dedup_candidates(
    candidates: Tensor,
    bounds: Tensor,
    min_sep: float = MIN_CANDIDATE_SEP,
) -> Tensor:
    """Enforce a minimum pairwise L-inf separation among candidates.

    """
    kept = [candidates[0]]
    for c in candidates[1:]:
        if all((c - k).abs().max() > min_sep for k in kept):
            kept.append(c)
            continue
        for _ in range(20):
            jitter = (torch.rand_like(kept[-1]) * 2 - 1) * (5 * min_sep)
            cand = torch.clamp(kept[-1] + jitter, bounds[0], bounds[1])
            if all((cand - k).abs().max() > min_sep for k in kept):
                break
        kept.append(cand)
    return torch.stack(kept)


def _propose_candidates(
    model: PairwiseGP,
    bounds: Tensor,
    active_x: Tensor,
    trust_radius: float = TRUST_RADIUS,
) -> Tensor:
    """Optimize qNEI (q=3) within a trust region around the active node.

    qNoisyExpectedImprovement infers the current best from all training points
    internally, so no explicit best_f is needed. The trust region keeps proposals
    local to the active node rather than jumping globally.
    """
    local_bnds = _local_bounds(active_x, bounds, trust_radius)
    acqf = qLogNoisyExpectedImprovement(model, X_baseline=model.datapoints)
    candidates, _ = optimize_acqf(
        acqf, bounds=local_bnds, q=3, num_restarts=5, raw_samples=128,
    )
    return _dedup_candidates(candidates.detach(), local_bnds)


def _random_candidates(bounds: Tensor) -> Tensor:
    """3 uniform-random designs in bounds. Returns (3, d)."""
    d = bounds.shape[1]
    unit = torch.rand(3, d, dtype=torch.float64)
    return bounds[0] + (bounds[1] - bounds[0]) * unit


# ---------------------------------------------------------------------------
# Single round
# ---------------------------------------------------------------------------

def run_round(
    tree: Tree,
    model: Optional[PairwiseGP],
    bounds: Tensor,
    user_fn: Callable[[Tensor], int],
    round_num: int,
    trust_radius: float = TRUST_RADIUS,
    elicitation: str = "pick",
) -> PairwiseGP:
    """Run one round of preferential BO.

    Rounds 0-(WARMUP_ROUNDS-1) → 3 random candidates (warm-up, no GP yet).
    Round WARMUP_ROUNDS+       → 3 candidates from qNEI within a trust region
                                  around the active node.

    Appends 3 nodes, records winner > loser_0 and winner > loser_1, advances
    active to the winner, refits the GP, and returns it.
    """
    # --- generate candidates ---
    if round_num < WARMUP_ROUNDS or model is None:
        candidates = _random_candidates(bounds)
    else:
        active_x = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
        candidates = _propose_candidates(model, bounds, active_x, trust_radius)

    # --- add 3 children to the active node ---
    parent_id = tree.active
    node_ids = [tree.add_node(tuple(candidates[i].tolist()), parent_id)
                for i in range(3)]

    # --- user/oracle picks one winner; edges recorded, pointer advanced ---
    emit_round(tree, node_ids, candidates, user_fn, round_num,
               mode=elicitation)

    # --- refit GP on full comparison log ---
    return fit_model(tree)


# ---------------------------------------------------------------------------
# Full loop
# ---------------------------------------------------------------------------

def run_baseline(
    n_rounds: int,
    bounds: Tensor,
    user_fn: Callable[[Tensor], int],
    seed: Optional[int] = None,
    elicitation: str = "pick",
) -> tuple[Tree, PairwiseGP]:
    """Run the baseline loop for n_rounds.

    Returns the final Tree and fitted PairwiseGP.
    """
    if seed is not None:
        torch.manual_seed(seed)

    tree = Tree()
    # Virtual root at the centre of the design space — never compared, just
    # provides a valid parent for the first round's 3 candidates.
    center = tuple(((bounds[0] + bounds[1]) / 2).tolist())
    tree.add_node(center, None)

    model: Optional[PairwiseGP] = None

    for r in range(n_rounds):
        model = run_round(tree, model, bounds, user_fn, round_num=r,
                          elicitation=elicitation)
        print(f"Round {r}: active node {tree.active} at "
              f"x={tree.node(tree.active).x}, "
              f"total edges={len(tree.edges)}")

    return tree, model


# ---------------------------------------------------------------------------
# Oracle for simulation
# ---------------------------------------------------------------------------

def make_oracle(true_fn: Callable[[Tensor], Tensor]) -> Callable[[Tensor], int]:
    """Noiseless preference oracle: picks the highest true-utility candidate."""
    def oracle(candidates: Tensor) -> int:
        with torch.no_grad():
            return int(torch.argmax(true_fn(candidates)).item())
    return oracle


# ---------------------------------------------------------------------------
# Probit oracle + round log
# ---------------------------------------------------------------------------

@dataclass
class RoundRecord:
    """Data recorded for one round of the simulated BO loop.

    ``order`` is the round's full elicited ordering as candidate indices, best
    first. ``choice`` is kept as its first element rather than removed: several
    callers construct this record with ``choice=`` alone — including
    ``backtrack.policy``, which is frozen — and read ``rec.choice`` back. Both
    are always populated after construction, so a reader may use either, and
    ``choice`` cannot drift from ``order[0]`` because ``__post_init__`` derives
    it there.

    A record built from ``choice=`` alone gets the one-element ``[winner]``:
    that caller genuinely does not know the loser order, and inventing one would
    make a pick-mode run look like it had elicited a ranking.
    """
    round: int
    candidates: Tensor            # (3, d) — all three options presented
    choice: Optional[int] = None  # == order[0]; retained for existing callers
    incumbent_x: tuple = ()       # design coords of the new active node
    order: Optional[list[int]] = None   # full ordering, best first

    def __post_init__(self) -> None:
        if self.order is None and self.choice is None:
            raise ValueError("RoundRecord needs order= or choice=")
        if self.order is None:
            self.order = [self.choice]
        self.choice = self.order[0]


def make_probit_oracle(
    true_fn: Callable[[Tensor], Tensor],
    s: float,
    rng: Optional[torch.Generator] = None,
) -> Callable[[Tensor], int]:
    """Thurstone (probit) oracle.

    Each candidate i draws independent noise ε_i ~ N(0, s²) and the candidate
    with the highest noisy utility u_i + ε_i is selected.  Setting s=0
    collapses to the noiseless argmax (identical to make_oracle).
    """
    def oracle(candidates: Tensor) -> int:
        with torch.no_grad():
            u = true_fn(candidates).to(dtype=torch.float64)
            if s > 0.0:
                noise = torch.zeros_like(u)
                noise.normal_(generator=rng)
                u = u + s * noise
            return int(torch.argmax(u).item())
    return oracle


def invoke_round_callback(callback, *args, order: Optional[list[int]] = None) -> None:
    """Call ``callback(*args)``, adding ``order=`` only if it declares it.

    The round callbacks take the winner index positionally as their fourth
    argument and every existing consumer uses it as ``if i == choice``. Widening
    that positional to a list would not raise — ``i == [1, 2, 0]`` is simply
    always False — so the winner marker would quietly disappear from every
    diagnostic figure. A silent plotting bug is worse than a loud one, so the
    ordering is passed as a keyword that only opted-in callbacks receive, and
    the positional stays the int it has always been.

    Callbacks declaring ``**kwargs`` count as opted in. Anything whose signature
    cannot be read (builtins, C callables) is called without ``order``, which is
    the conservative branch.
    """
    try:
        params = inspect.signature(callback).parameters
    except (TypeError, ValueError):
        callback(*args)
        return

    accepts = "order" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts:
        callback(*args, order=order)
    else:
        callback(*args)


def make_probit_ranking_oracle(
    true_fn: Callable[[Tensor], Tensor],
    s: float,
    rng: Optional[torch.Generator] = None,
) -> Callable[[Tensor], list[int]]:
    """Rank-three counterpart of ``make_probit_oracle``.

    Same Thurstone noise model — one independent ε_i ~ N(0, s²) per candidate —
    but returns the full ordering of candidate indices, best first, rather than
    the argmax alone. The returned list is always a permutation of
    ``range(n_candidates)``.

    One noise draw per candidate, not one per comparison
    ----------------------------------------------------
    The whole ordering comes from a single set of ε_i, which is what makes the
    simulated designer *consistent*: the induced pairwise preferences cannot
    contain a cycle, because they are the order statistics of one vector. That
    is the modelling claim the extra edge rests on — a designer who ranks is
    reporting more of one internal judgment, not answering three independent
    questions. Drawing fresh noise per pair would instead simulate an incoherent
    designer and would make ``a≻b``, ``b≻c``, ``c≻a`` reachable.

    Because it consumes exactly the same number of normal draws in the same
    order as ``make_probit_oracle``, a fixed generator seed gives both oracles
    the same underlying ε vector; with ``s=0`` the first element equals
    ``make_oracle``'s choice on the same candidates.
    """
    def oracle(candidates: Tensor) -> list[int]:
        with torch.no_grad():
            u = true_fn(candidates).to(dtype=torch.float64)
            if s > 0.0:
                noise = torch.zeros_like(u)
                noise.normal_(generator=rng)
                u = u + s * noise
            return [int(i) for i in torch.argsort(u, descending=True)]
    return oracle


# ---------------------------------------------------------------------------
# Simulated-designer runner — linear (chain) trajectory
# ---------------------------------------------------------------------------

def run_simulation(
    n_rounds: int,
    bounds: Tensor,
    true_fn: Callable[[Tensor], Tensor],
    noise_scale: float = 0.1,
    trust_radius: float = TRUST_RADIUS,
    seed: Optional[int] = None,
    round_callback: Optional[Callable] = None,
    elicitation: str = "pick",
) -> tuple[Tree, list[RoundRecord]]:
    """Simulated preferential BO with a probit oracle andd a forced chain tree.

    The winner of every round becomes the sole parent of the next round's
    candidates
    """
    import numpy as np
    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)  # scipy (used by optimize_acqf) draws from numpy's RNG

    _make_oracle = (make_probit_ranking_oracle if elicitation == "rank"
                    else make_probit_oracle)
    oracle = _make_oracle(true_fn, noise_scale, rng)

    tree = Tree()
    center = tuple(((bounds[0] + bounds[1]) / 2).tolist())
    tree.add_node(center, None)

    model: Optional[PairwiseGP] = None
    log: list[RoundRecord] = []

    proposal_center: Optional[Tensor] = None

    for r in range(n_rounds):
        # Propose 3 candidates as children of the current active node.
        if r < WARMUP_ROUNDS or model is None:
            candidates = _random_candidates(bounds)
            proposal_center = None
        else:
            proposal_center = torch.tensor(tree.node(tree.active).x, dtype=torch.float64)
            candidates = _propose_candidates(model, bounds, proposal_center, trust_radius)

        parent_id = tree.active
        node_ids = [
            tree.add_node(tuple(candidates[i].tolist()), parent_id)
            for i in range(3)
        ]

        # Linear trajectory: winner is always the next parent, so the pointer
        # advance emit_round does by default is exactly what this loop wants.
        order = emit_round(tree, node_ids, candidates, oracle, r,
                           mode=elicitation)
        choice = order[0]
        winner_id = node_ids[choice]

        datapoints, comparisons = _tree_to_model_inputs(tree)
        fitted = _fit_pairwise_gp(datapoints, comparisons, run_seed=seed, round_idx=r)
        if fitted is not None:
            model = fitted

        if round_callback is not None and model is not None:
            invoke_round_callback(
                round_callback, r, model, candidates, choice, proposal_center,
                trust_radius, bounds, tree, order=order)

        log.append(RoundRecord(
            round=r,
            candidates=candidates.clone(),
            order=order,
            incumbent_x=tree.node(winner_id).x,
        ))

    return tree, log


def backtrack_prompt(tree: Tree, param_names: list[str]) -> None:
    """
    Offer the user a chance to backtrack before the next round.

    Walks the active path, collects loser siblings at each decision point,
    and (if any exist) lets the user move the active pointer to one of them.
    Returns without doing anything if the user declines or no siblings exist.
    """
    # Build list of (winner_id, [loser_ids]) per round, walking active path
    edges_by_winner: dict[int, list[int]] = {}
    for e in tree.edges:
        edges_by_winner.setdefault(e.winner, []).append(e.loser)

    # Ancestors of active node (root first)
    path = list(reversed(tree.ancestors(tree.active)))  # root → active
    # Decision points: ancestors that have loser siblings
    decision_points = []
    for nid in path[1:]:  # skip root (virtual, never compared)
        losers = edges_by_winner.get(nid, [])
        if losers:
            decision_points.append((nid, losers))

    if not decision_points:
        return

    print("\n" + "─" * 40)
    print("  [b] Backtrack to a previous node, or press Enter to continue.")
    raw = input("  Choice: ").strip().lower()
    if raw != "b":
        return

    # Show decision points
    print("\n  Choose a decision point:")
    for i, (winner_id, loser_ids) in enumerate(decision_points):
        x = tree.node(winner_id).x
        vals = ", ".join(f"{param_names[j]}: {x[j]:.3f}" for j in range(len(x)))
        print(f"    [{i+1}]  Round winner — {vals}  ({len(loser_ids)} sibling(s))")
    print("─" * 40)
    while True:
        raw = input(f"  Pick decision point (1–{len(decision_points)}): ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(decision_points):
            chosen_winner, loser_ids = decision_points[int(raw) - 1]
            break
        print(f"  Please enter a number between 1 and {len(decision_points)}.")

    # Show siblings
    print("\n  Choose a sibling to explore from:")
    for i, lid in enumerate(loser_ids):
        x = tree.node(lid).x
        vals = ", ".join(f"{param_names[j]}: {x[j]:.3f}" for j in range(len(x)))
        print(f"    [{i+1}]  {vals}")
    print("─" * 40)
    while True:
        raw = input(f"  Pick sibling (1–{len(loser_ids)}): ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(loser_ids):
            target = loser_ids[int(raw) - 1]
            break
        print(f"  Please enter a number between 1 and {len(loser_ids)}.")

    tree.set_active(target)
    x = tree.node(target).x
    vals = ", ".join(f"{param_names[j]}: {x[j]:.3f}" for j in range(len(x)))
    print(f"\n  Backtracked to node {target} — {vals}")


def human_input(param_names: list[str]) -> Callable[[Tensor], int]:
    """Ask the user to pick their preferred candidate from the 3 shown."""
    def ask(candidates: Tensor) -> int:
        print("\n" + "─" * 40)
        for i, c in enumerate(candidates):
            vals = ", ".join(f"{param_names[j]}: {c[j].item():.3f}"
                             for j in range(len(param_names)))
            print(f"  [{i+1}]  {vals}")
        print("─" * 40)
        while True:
            raw = input("Which design do you prefer? (1 / 2 / 3 / q to quit): ").strip()
            if raw in ("1", "2", "3"):
                return int(raw) - 1
            if raw.lower() == "q":
                raise SystemExit("Session ended by user.")
            print("  Please enter 1, 2, or 3 (or q to quit).")
    return ask


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize(tree: Tree, true_fn, bounds: Tensor, param_names: list[str],
              optimum: Tensor, save_path: str = "baseline_result.png"):
    import matplotlib.pyplot as plt
    import numpy as np
    from itertools import combinations

    nodes = tree.nodes
    d = len(next(iter(nodes.values())).x)
    coords = {nid: node.x for nid, node in nodes.items()}
    lineage = set(tree.ancestors(tree.active))

    # utility of each winner per round
    edges_by_round: dict[int, list] = {}
    for e in tree.edges:
        edges_by_round.setdefault(e.round, []).append(e)
    round_winners = []
    for r in sorted(edges_by_round):
        winner = edges_by_round[r][0].winner
        x = torch.tensor([coords[winner]], dtype=torch.float64)
        round_winners.append((r, true_fn(x).item()))
    rounds_idx = [rw[0] for rw in round_winners]
    utilities  = [rw[1] for rw in round_winners]
    best_so_far = [max(utilities[:i+1]) for i in range(len(utilities))]

    # pairwise dimension panels + convergence
    pairs = list(combinations(range(d), 2))
    n_panels = len(pairs) + 1
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    lo, hi = bounds[0].numpy(), bounds[1].numpy()
    opt = optimum.numpy()

    for ax, (i, j) in zip(axes[:-1], pairs):
        # draw tree edges in this projection
        for nid, node in nodes.items():
            if node.parent is not None:
                p = coords[node.parent]
                c = node.x
                is_lineage = nid in lineage and node.parent in lineage
                ax.plot([p[i], c[i]], [p[j], c[j]],
                        color="#ff6b35" if is_lineage else "#dddddd",
                        lw=2.0 if is_lineage else 0.7, zorder=2)

        # draw nodes
        for nid, x in coords.items():
            if nid == 0:
                ax.scatter(x[i], x[j], s=80, color="white", edgecolors="gray",
                           lw=1.5, zorder=4, marker="s")
            elif nid in lineage:
                ax.scatter(x[i], x[j], s=50, color="#ff6b35", zorder=5)
            else:
                ax.scatter(x[i], x[j], s=30, color="#aaaaaa", zorder=3)

        # best found and true optimum
        bx = coords[tree.active]
        ax.scatter(bx[i], bx[j], s=220, color="#ff6b35", marker="*",
                   zorder=6, label="Best found")
        ax.scatter(opt[i], opt[j], s=220, color="white", marker="*",
                   edgecolors="black", lw=1.5, zorder=6, label="True optimum")

        ax.set_xlim(lo[i], hi[i])
        ax.set_ylim(lo[j], hi[j])
        ax.set_xlabel(param_names[i])
        ax.set_ylabel(param_names[j])
        ax.set_title(f"{param_names[i]} vs {param_names[j]}")
        ax.legend(fontsize=7, loc="lower right")

    # convergence panel
    ax2 = axes[-1]
    ax2.plot(rounds_idx, utilities, "o--", color="#aaaaaa", label="Winner utility")
    ax2.plot(rounds_idx, best_so_far, "o-", color="#ff6b35", lw=2, label="Best so far")
    ax2.axhline(0.0, color="black", linestyle=":", lw=1, label="True optimum")
    ax2.set_xlabel("Round")
    ax2.set_ylabel("True utility")
    ax2.set_title("Convergence")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Baseline Preference BO — Tree Exploration", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Demo  —  3 parameters, all normalised to [0, 1]
#
#   x0 : Sintering temperature  (0 = 800 °C,  1 = 1200 °C)
#   x1 : Dwell time             (0 = 1 h,     1 = 24 h)
#   x2 : Composition A          (0 = 0.1,     1 = 0.9 fraction)
#
# Ground-truth utility peaks at (0.625, 0.478, 0.625) in normalised space,
# corresponding to (1050 °C, 12 h, 0.6).
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    param_names = ["Font Size", "Colour"]
    d = 2
    bounds = torch.stack([torch.zeros(d), torch.ones(d)]).to(torch.float64)

    user_fn = human_input(param_names)

    torch.manual_seed(42)
    tree = Tree()
    center = tuple(((bounds[0] + bounds[1]) / 2).tolist())
    tree.add_node(center, None)
    model = None

    active_trace = []   # (round, x0, x1)
    try:
        for r in range(20):
            backtrack_prompt(tree, param_names)
            model = run_round(tree, model, bounds, user_fn, round_num=r)
            ax = tree.node(tree.active).x
            active_trace.append((r, ax[0], ax[1]))
            x_t = torch.tensor([ax], dtype=torch.float64)
            acqf_trace = qLogNoisyExpectedImprovement(model, X_baseline=model.datapoints)
            with torch.no_grad():
                ei_val = acqf_trace(x_t.unsqueeze(0)).exp().item()
            print(f"Round {r}: x={[f'{v:.3f}' for v in ax]}, EI={ei_val:.4f}")
    except SystemExit:
        print("\nSession ended — generating plot...")

    if not active_trace:
        print("No rounds completed, nothing to plot.")
        raise SystemExit

    # --- 2D plot ---
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import numpy as np

    rounds, xs, ys = zip(*active_trace)

    # EI over the full space
    res = 50
    g = np.linspace(0, 1, res)
    G0, G1 = np.meshgrid(g, g)
    grid = torch.tensor(np.stack([G0.ravel(), G1.ravel()], axis=1), dtype=torch.float64)
    acqf_plot = qLogNoisyExpectedImprovement(model, X_baseline=model.datapoints)
    with torch.no_grad():
        Z = acqf_plot(grid.unsqueeze(1)).exp().numpy().reshape(res, res)

    fig, ax1 = plt.subplots(1, 1, figsize=(7, 6))
    cf = ax1.contourf(G0, G1, Z, levels=40, cmap="viridis", alpha=0.7)
    fig.colorbar(cf, ax=ax1, label="Expected Improvement")

    # all tree nodes
    coords = {nid: node.x for nid, node in tree.nodes.items()}
    for nid, x in coords.items():
        if nid == 0:
            ax1.scatter(x[0], x[1], s=60, color="white", edgecolors="gray",
                        marker="s", zorder=3)
        else:
            ax1.scatter(x[0], x[1], s=25, color="#cccccc", zorder=2, alpha=0.6)

    # active trajectory coloured by round
    colors = cm.plasma(np.linspace(0.1, 0.9, len(xs)))
    for i in range(len(xs) - 1):
        ax1.plot([xs[i], xs[i+1]], [ys[i], ys[i+1]],
                 color=colors[i], lw=1.5, zorder=4)
    sc = ax1.scatter(xs, ys, c=rounds, cmap="plasma", s=70,
                     zorder=5, edgecolors="white", lw=0.5)
    fig.colorbar(sc, ax=ax1, label="Round")
    ax1.scatter(xs[-1], ys[-1], s=250, color="#ff6b35", marker="*",
                zorder=6, label="Final choice")
    ax1.set_xlabel(param_names[0]); ax1.set_ylabel(param_names[1])
    ax1.set_title("\n(dark → light = early → late)")
    ax1.legend(fontsize=8)

    plt.suptitle("Preference BO", fontsize=13)
    plt.tight_layout()
    plt.savefig("improvement_2d.png", dpi=150, bbox_inches="tight")
    print("\nSaved improvement_2d.png")
    plt.show()

