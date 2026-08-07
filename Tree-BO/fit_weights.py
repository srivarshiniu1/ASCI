"""
Two exams
---------
``forward_chaining`` (primary)
    Expanding window over comparison rounds: train on rounds ≤ k, predict the
    comparisons of round k+1, for every k. This is how the weights are actually
    used — to interpret the next round given everything so far — and it never
    trains on an edge that post-dates the one it is scored on.

``stratified`` (secondary diagnostic)
    A single split holding out a fraction of edges from both the active-lineage
    and foreign strata (``Tree.is_lineage_edge``, the predicate the weight
    exemption keys on — not ``d_topo == 0``). Useful for checking that a fit is
    not carried by one stratum.

When the two exams agree on the fitted parameters, that is a robustness result.
**When they disagree, forward chaining is the criterion.**

Scoring
-------
For each candidate ``params``: weights → ``σ_e = σ_base / w(e)`` → Laplace
posterior over f on the training edges (~5 ms, kernel hyperparameters frozen) →
probit-predict every held-out comparison using **that edge's own σ_e** → mean
log-likelihood (primary) and accuracy (reported).

Using σ_e rather than a constant σ_base in the held-out probit is essential and
was not obvious; ``weighted_gp.predict_pair_probabilities`` documents why. In
short: with a constant denominator the weights reach the objective only through
``f``, the noise parameters are unidentifiable, and the ground truth scores
*below* uniform weights.

``σ_base`` is fixed at 1.0 and never optimized (``weighted_gp.SIGMA_BASE``).

Because all edges are stored winner-first, every held-out label is "the winner
won". Mean held-out log-likelihood is therefore ``mean(log P(w ≻ l))``, and
accuracy is the fraction of held-out edges whose posterior ranks the winner
above the loser. A model that predicts nothing scores ``log 0.5 = −0.693`` and
50% — the number to beat.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from scipy.optimize import minimize

from baseline import _tree_to_model_inputs
from branch_tree import Edge, Tree
from weights import (
    ExpProductWeight,
    LineageOnlyWeight,
    SigmoidWeight,
    UniformWeight,
    WeightFunction,
)
from weighted_gp import (
    LAMBDA_RANK3,
    SIGMA_BASE,
    _frozen_covar_module,
    fit_kernel_hyperparameters,
    laplace_model,
    predict_pair_probabilities,
    sigma_from_weights,
)

try:  # pragma: no cover - the fallback path is exercised by monkeypatching HAS_CMA
    import cma

    HAS_CMA = True
except ImportError:  # pragma: no cover
    cma = None
    HAS_CMA = False


LINEAGE = "lineage"
FOREIGN = "foreign"

FORWARD_CHAINING = "forward_chaining"
STRATIFIED = "stratified"

# Returned when a Laplace fit fails to converge. Finite, because CMA-ES ranks
# badly on inf/nan, and large enough that no honest parameter setting (worst
# case ≈ +log 2) competes with it.
_PENALTY = 1e6


# --------------------------------------------------------------------------- #
# Folds
# --------------------------------------------------------------------------- #

def edge_stratum(tree: Tree, edge: Edge) -> str:
    """``LINEAGE`` if the edge is the run's own history, else ``FOREIGN``.

    Uses ``Tree.is_lineage_edge`` — the same predicate the weight exemption keys
    on. It was ``d_topo(edge) == 0``, which strays from the exemption one round
    after a backtrack (see ``Tree.is_lineage_edge``); a stratified fold that
    splits on a different rule than the weights use would be checking that a fit
    is not carried by one stratum while mislabelling which stratum an edge is in.
    """
    return LINEAGE if tree.is_lineage_edge(edge) else FOREIGN


@dataclass(frozen=True)
class Fold:
    """Indices into the edge log. ``label`` names the fold for reporting."""

    train: tuple[int, ...]
    holdout: tuple[int, ...]
    label: str

    def __post_init__(self) -> None:
        if not self.train:
            raise ValueError(f"fold {self.label!r} has no training edges")
        if not self.holdout:
            raise ValueError(f"fold {self.label!r} has no held-out edges")
        if set(self.train) & set(self.holdout):
            raise ValueError(f"fold {self.label!r} leaks: train ∩ holdout ≠ ∅")


def forward_chaining_folds(
    tree: Tree,
    edges: Sequence[Edge],
    *,
    min_train_rounds: int = 2,
    max_folds: Optional[int] = None,
) -> list[Fold]:
    """Expanding-window folds over ``Edge.round``: train on ≤ r_k, test on r_{k+1}.

    The active pointer is *not* rewound per fold. The weights are being fitted
    for the frontier the tree is at now; a fold changes only which comparisons
    are known, never where B is. So ``d_topo`` — and hence the weight vector —
    is identical across folds, and the folds differ purely in training data.

    ``max_folds`` keeps only the last N folds, the ones nearest the current
    frontier. Each fold costs one Laplace fit per objective evaluation, so this
    is the runtime knob.
    """
    rounds = sorted({e.round for e in edges})
    if len(rounds) < min_train_rounds + 1:
        raise ValueError(
            f"forward chaining needs ≥ {min_train_rounds + 1} distinct rounds, "
            f"got {len(rounds)}"
        )

    folds: list[Fold] = []
    for k in range(min_train_rounds, len(rounds)):
        cutoff, target = rounds[k - 1], rounds[k]
        train = tuple(i for i, e in enumerate(edges) if e.round <= cutoff)
        holdout = tuple(i for i, e in enumerate(edges) if e.round == target)
        if train and holdout:
            folds.append(Fold(train, holdout, label=f"rounds<={cutoff}->{target}"))

    if not folds:
        raise ValueError("forward chaining produced no usable folds")
    return folds[-max_folds:] if max_folds else folds


def stratified_folds(
    tree: Tree,
    edges: Sequence[Edge],
    *,
    holdout_frac: float = 0.2,
    seed: int = 0,
    min_per_stratum: int = 1,
) -> list[Fold]:
    """
    ??TBD??
    A single fold holding out ``holdout_frac`` of edges, ≥ ``min_per_stratum``
    from each of the lineage / foreign strata. Deterministic in ``seed``.

    A stratum with no edges is skipped rather than raising — early rounds have no
    foreign edges at all. A stratum small enough that the minimum consumes it
    entirely *is* allowed to empty out of training: with σ_base fixed nothing
    downstream requires a lineage edge to be present.
    """
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError(f"holdout_frac must be in (0,1), got {holdout_frac}")

    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[int]] = {LINEAGE: [], FOREIGN: []}
    for i, e in enumerate(edges):
        by_stratum[edge_stratum(tree, e)].append(i)

    holdout: list[int] = []
    for name in (LINEAGE, FOREIGN):          # fixed order -> seed reproducibility
        idx = by_stratum[name]
        if not idx:
            continue
        k = min(max(min_per_stratum, int(round(holdout_frac * len(idx)))), len(idx))
        holdout.extend(int(p) for p in rng.choice(np.asarray(idx), size=k, replace=False))

    holdout_set = set(holdout)
    train = tuple(i for i in range(len(edges)) if i not in holdout_set)
    return [Fold(train, tuple(sorted(holdout_set)), label="stratified")]


def stratum_counts(tree: Tree, edges: Sequence[Edge], folds: Sequence[Fold]) -> dict:
    """Per-stratum totals, plus how many of each stratum land in any holdout."""
    held = {i for f in folds for i in f.holdout}
    out: dict[str, dict[str, int]] = {
        LINEAGE: {"total": 0, "holdout": 0}, FOREIGN: {"total": 0, "holdout": 0}
    }
    for i, e in enumerate(edges):
        s = edge_stratum(tree, e)
        out[s]["total"] += 1
        if i in held:
            out[s]["holdout"] += 1
    return out


# --------------------------------------------------------------------------- #
# Objective
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class HoldoutScore:
    mean_log_likelihood: float
    accuracy: float
    n_holdout: int
    per_fold: tuple[float, ...] = ()

    def as_dict(self) -> dict:
        return asdict(self)


class _FoldData:
    """Everything about one fold that does not depend on the weight parameters."""

    def __init__(self, tree: Tree, edges: Sequence[Edge], fold: Fold, datapoints, seed: int):
        self.fold = fold
        self.train_edges = [edges[i] for i in fold.train]
        self.holdout_edges = [edges[i] for i in fold.holdout]
        self.train_comparisons = torch.tensor(
            [[e.winner, e.loser] for e in self.train_edges], dtype=torch.long
        )
        self.holdout_pairs = torch.tensor(
            [[e.winner, e.loser] for e in self.holdout_edges], dtype=torch.long
        )
        # Fitted at w = 1 on this fold's training edges, then frozen. Refitting
        # the kernel inside the objective would let a long lengthscale smooth
        # away a contradictory edge exactly as a small weight does, and the two
        # would be unidentifiable.
        self.hypers = fit_kernel_hyperparameters(datapoints, self.train_comparisons, seed=seed)


class HoldoutEvaluator:
    """Callable ``weight_fn -> HoldoutScore``, averaged over folds.

    Log-likelihoods are pooled across every (fold, held-out edge) pair rather
    than averaged fold-by-fold, so a fold with more comparisons carries
    proportionally more weight.
    """

    def __init__(
        self,
        tree: Tree,
        edges: Sequence[Edge],
        folds: Sequence[Fold],
        *,
        seed: int = 0,
        sigma_base: float = SIGMA_BASE,
        holdout_sigma: str = "edge",
        lam: float = 1.0,
    ) -> None:
        if holdout_sigma not in ("edge", "base"):
            raise ValueError(f"holdout_sigma must be 'edge' or 'base', got {holdout_sigma!r}")
        self.tree = tree
        self.edges = list(edges)
        self.folds = list(folds)
        self.sigma_base = sigma_base
        self.holdout_sigma = holdout_sigma
        # Precision correction for ranking-derived edges. Default 1.0 leaves
        # every existing evaluation byte-identical; the loop's shipped value is
        # weighted_gp.LAMBDA_RANK3. Held here rather than baked into the weight
        # function because lambda is a property of *how the log was elicited*,
        # not of how far an edge sits from x_B, and only sigma_for should know
        # about it.
        self.lam = lam
        self.x_B = tree.node(tree.active).x
        self.datapoints, _ = _tree_to_model_inputs(tree)
        self._folds = [
            _FoldData(tree, self.edges, f, self.datapoints, seed) for f in self.folds
        ]

    @property
    def hypers(self) -> dict:
        """Hyperparameters of the last fold — the one trained on the most data."""
        return self._folds[-1].hypers

    def sigma_for(
        self, weight_fn: WeightFunction, edges: Sequence[Edge], model
    ) -> torch.Tensor:
        """``σ_e`` for ``edges`` under ``weight_fn``.

        ``model`` is the fold's frozen kernel, which ``ExpProductWeight`` needs
        for ρ̂ under ``spatial_mode="kernel"``. Required, with no default, for
        every weight — including the default ``"l1"`` arm and the ablation
        baselines, none of which reads it. Making it optional for *some* weight
        classes would mean the argument could be dropped without error, and a
        dropped kernel is how a run silently became the topology-only arm; see
        ``weights.rho_hat``. Cheaper to hand every caller the same obligation
        than to make correctness depend on which weight is being scored.

        Note the fold's frozen hypers matter *less* than they did: under the L1
        spatial term the weights do not read the fit at all, so the "weighting
        with a kernel the weights produced is circular" hazard the freezing
        guards against is confined to the kernel ablation.
        """
        w = weight_fn(edges, self.x_B, self.tree, model)
        return torch.as_tensor(
            sigma_from_weights(w, sigma_base=self.sigma_base, lam=self.lam),
            dtype=torch.float64,
        )

    def __call__(self, weight_fn: WeightFunction) -> HoldoutScore:
        log_probs: list[np.ndarray] = []
        correct: list[np.ndarray] = []
        per_fold: list[float] = []

        for fd in self._folds:
            # The fold's *frozen* hypers, i.e. the fit that existed before this
            # weight vector was proposed. Weighting with a kernel that the
            # weights themselves produced would be circular.
            kernel = _frozen_covar_module(fd.hypers, self.datapoints.shape[-1])
            sigma_train = self.sigma_for(weight_fn, fd.train_edges, kernel)
            model = laplace_model(
                self.datapoints, fd.train_comparisons, sigma_train, fd.hypers
            )
            if self.holdout_sigma == "edge":
                sigma_holdout = self.sigma_for(
                    weight_fn, fd.holdout_edges, kernel
                ).numpy()
            else:
                # lambda applies here as well: "base" means "ignore the weights",
                # not "ignore the elicitation correction".
                sigma_holdout = self.lam * self.sigma_base
            pred = predict_pair_probabilities(
                model, self.datapoints, fd.holdout_pairs, sigma=sigma_holdout
            )
            log_probs.append(pred.log_prob)
            correct.append(pred.mu_d > 0.0)
            per_fold.append(float(np.mean(pred.log_prob)))

        # Every held-out label is 1: edges are stored winner-first.
        all_lp = np.concatenate(log_probs)
        all_ok = np.concatenate(correct)
        return HoldoutScore(
            mean_log_likelihood=float(np.mean(all_lp)),
            accuracy=float(np.mean(all_ok)),
            n_holdout=int(all_lp.size),
            per_fold=tuple(per_fold),
        )


# --------------------------------------------------------------------------- #
# lambda — fitted, so the theoretical value is checked rather than asserted
# --------------------------------------------------------------------------- #

#: Grid the lambda profile is evaluated on. Spans "no correction" (1.0) through
#: well past sqrt(3/2), so a fitted optimum at the low end is a visible result
#: rather than a boundary artefact.
LAMBDA_GRID: tuple[float, ...] = (
    1.0, 1.05, 1.1, 1.15, LAMBDA_RANK3, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5, 3.0,
)


@dataclass(frozen=True)
class LambdaFit:
    """Held-out profile of lambda at a fixed weight function.

    ``lam_hat`` maximises held-out mean log-likelihood. ``lam_theory`` is the
    Plackett-Luce value the loop actually ships; the two are reported side by
    side deliberately. lambda_hat is a *diagnostic* — a check that the correction
    points the right way and is roughly the right size — not a tuned parameter to
    substitute back into the loop. Fitting it per run and using it would make the
    precision correction depend on the data it corrects.
    """

    lam_hat: float
    lam_theory: float
    lam_grid: tuple[float, ...]
    mean_log_likelihood: tuple[float, ...]
    accuracy: tuple[float, ...]

    @property
    def theory_is_within_grid_resolution(self) -> bool:
        """True when lambda_hat and the theoretical value are adjacent on the grid."""
        i = int(np.argmin(np.abs(np.asarray(self.lam_grid) - self.lam_hat)))
        j = int(np.argmin(np.abs(np.asarray(self.lam_grid) - self.lam_theory)))
        return abs(i - j) <= 1

    def as_dict(self) -> dict:
        return {
            "lam_hat": self.lam_hat,
            "lam_theory": self.lam_theory,
            "lam_grid": list(self.lam_grid),
            "mean_log_likelihood": list(self.mean_log_likelihood),
            "accuracy": list(self.accuracy),
        }


def profile_lambda(
    evaluator: HoldoutEvaluator,
    weight_fn: WeightFunction,
    *,
    lam_grid: Sequence[float] = LAMBDA_GRID,
    lam_theory: float = LAMBDA_RANK3,
) -> LambdaFit:
    """Score ``weight_fn`` across ``lam_grid`` on one evaluator.

    Reuses a single ``HoldoutEvaluator`` and swaps ``lam`` between calls rather
    than constructing one per lambda. That is not only cheaper: each evaluator
    fits its own per-fold kernel hyperparameters at construction, so rebuilding
    would let the kernel move with lambda and the profile would no longer be a
    comparison at fixed everything-else.

    ``evaluator.lam`` is restored afterwards — the caller's object is borrowed,
    not consumed.
    """
    original = evaluator.lam
    lls: list[float] = []
    accs: list[float] = []
    try:
        for lam in lam_grid:
            evaluator.lam = float(lam)
            score = evaluator(weight_fn)
            lls.append(score.mean_log_likelihood)
            accs.append(score.accuracy)
    finally:
        evaluator.lam = original

    return LambdaFit(
        lam_hat=float(lam_grid[int(np.argmax(lls))]),
        lam_theory=float(lam_theory),
        lam_grid=tuple(float(v) for v in lam_grid),
        mean_log_likelihood=tuple(lls),
        accuracy=tuple(accs),
    )


# --------------------------------------------------------------------------- #
# Parameter spaces
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ParamSpec:
    """How to move between an optimizer vector θ and a concrete WeightFunction.

    ``ExpProductWeight`` needs β ≥ 0 and γ ≥ 0, so both are optimized in log
    space and the box constraint applies to log θ. ``SigmoidWeight``'s three
    parameters are already unconstrained reals — its softplus does the
    constraining internally — so θ is the parameter vector itself.
    """

    name: str
    param_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    x0: np.ndarray
    sigma0: float
    build: Callable[[np.ndarray], WeightFunction]
    describe: Callable[[np.ndarray], dict]

    @property
    def dim(self) -> int:
        return len(self.param_names)


def _exp_product_build(theta: np.ndarray) -> ExpProductWeight:
    # ``spatial_mode`` stated rather than defaulted. It is not a swept
    # parameter — it selects which spatial term is being fitted — and β and γ
    # mean different things under each, so a fitted pair is only interpretable
    # alongside the mode it was fitted under. Any γ persisted from a fit under
    # the kernel-correlation form is *not* a starting point for this one: δ and
    # (1 − ρ̂) are different quantities on different scales. Refit.
    return ExpProductWeight(
        beta=float(np.exp(theta[0])),
        gamma=float(np.exp(theta[1])),
        spatial_mode="l1",
    )


def _exp_product_kernel_build(theta: np.ndarray) -> ExpProductWeight:
    # Same two parameters, the other spatial term: w = exp(−β·d_topo·(1 − ρ̂)^γ)
    # with ρ̂ the frozen kernel's correlation between x_e and x_B. Registered as
    # its own spec rather than a flag on ``exp_product`` for the reason stated
    # there — γ is not transferable between the two — and so the mode is carried
    # by the fit's own name, into ``FitResult.weight`` and the saved filename.
    # An artefact whose mode has to be recovered from a memory of how it was run
    # is an artefact that will eventually be read under the wrong one.
    return ExpProductWeight(
        beta=float(np.exp(theta[0])),
        gamma=float(np.exp(theta[1])),
        spatial_mode="kernel",
    )


def _sigmoid_build(theta: np.ndarray) -> SigmoidWeight:
    return SigmoidWeight(
        eta_topo=float(theta[0]), eta_spatial=float(theta[1]), bias=float(theta[2])
    )


# Both boxes must contain the *uniform* weight function, so that "weighting does
# not help here" is a reachable answer and not an artefact of the bounds:
#   exp_product -> β = e^-7 ≈ 0 ⇒ w ≈ 1
#   sigmoid     -> η = −10 (softplus ≈ 5e-5), bias = 12 ⇒ w ≈ 1
#
# Under exp_product that is now the *only* route to it. Small γ used to reach
# uniform too, because ρ̂^γ → 1 zeroed the exponent; under w = exp(−β·d·δ^γ) the
# same corner gives δ^γ → 1 and lands on the topology-only arm, exp(−β·d),
# instead. The two answers are no longer reachable from the same place, which
# is the separation the γ = 0 limit test pins down.
SPEC_EXP_PRODUCT = ParamSpec(
    name="exp_product",
    param_names=("beta", "gamma"),
    lower=np.array([-7.0, -4.6]),          # β ∈ [1e-3, 20], γ ∈ [0.01, 5]
    upper=np.array([3.0, 1.6]),
    x0=np.array([0.0, 0.0]),               # β = 1, γ = 1: cost linear in δ
    sigma0=1.0,
    build=_exp_product_build,
    describe=lambda t: {"beta": float(np.exp(t[0])), "gamma": float(np.exp(t[1]))},
)

#: The kernel-spatial twin of ``SPEC_EXP_PRODUCT``. Deliberately the *same* box,
#: x0 and sigma0: the two fits are meant to be read side by side, and a γ̂ that
#: differs because the searches were given different room to move is not a
#: finding about the spatial terms. Both terms live in [0, 1] — δ by
#: construction, (1 − ρ̂) because ρ̂ is a correlation — so one box fits both, even
#: though a given γ means different things under each.
SPEC_EXP_PRODUCT_KERNEL = ParamSpec(
    name="exp_product_kernel",
    param_names=("beta", "gamma"),
    lower=SPEC_EXP_PRODUCT.lower,
    upper=SPEC_EXP_PRODUCT.upper,
    x0=SPEC_EXP_PRODUCT.x0,
    sigma0=SPEC_EXP_PRODUCT.sigma0,
    build=_exp_product_kernel_build,
    describe=SPEC_EXP_PRODUCT.describe,
)

SPEC_SIGMOID = ParamSpec(
    name="sigmoid",
    param_names=("eta_topo", "eta_spatial", "bias"),
    # η_spatial multiplies a *squared* distance (typically ≲ 0.25), so its
    # softplus must reach ~1/(2ℓ²) ≈ 12 to match a tight ℓ_trust. bias sets the
    # frontier ceiling σ(bias); ~12 saturates it at 1.
    lower=np.array([-10.0, -10.0, -6.0]),
    upper=np.array([10.0, 20.0, 12.0]),
    x0=np.array([0.0, 1.0, 2.0]),
    sigma0=2.0,
    build=_sigmoid_build,
    describe=lambda t: {
        "eta_topo": float(t[0]), "eta_spatial": float(t[1]), "bias": float(t[2])
    },
)

SPECS: dict[str, ParamSpec] = {
    SPEC_EXP_PRODUCT.name: SPEC_EXP_PRODUCT,
    SPEC_EXP_PRODUCT_KERNEL.name: SPEC_EXP_PRODUCT_KERNEL,
    SPEC_SIGMOID.name: SPEC_SIGMOID,
}


# --------------------------------------------------------------------------- #
# Optimizers
# --------------------------------------------------------------------------- #

class _Traced:
    """Wraps the objective: clips θ to the box, records history, returns −LL."""

    def __init__(self, spec: ParamSpec, evaluator: HoldoutEvaluator) -> None:
        self.spec = spec
        self.evaluator = evaluator
        self.history: list[dict] = []

    def __call__(self, theta) -> float:
        theta = np.clip(np.asarray(theta, dtype=float), self.spec.lower, self.spec.upper)
        entry = {"eval": len(self.history), "params": self.spec.describe(theta)}
        try:
            score = self.evaluator(self.spec.build(theta))
        except Exception:
            # A Laplace fit that fails to converge is a bad parameter setting,
            # not a crash. Report it as one and let the optimizer move on.
            entry.update(mean_log_likelihood=None, accuracy=None, failed=True)
            self.history.append(entry)
            return _PENALTY

        entry.update(
            mean_log_likelihood=score.mean_log_likelihood,
            accuracy=score.accuracy,
            failed=False,
        )
        self.history.append(entry)
        return -score.mean_log_likelihood


def _optimize_cma(traced: _Traced, spec: ParamSpec, *, seed: int, max_evals: int) -> np.ndarray:
    _, es = cma.fmin2(
        traced,
        spec.x0.tolist(),
        spec.sigma0,
        {
            "bounds": [spec.lower.tolist(), spec.upper.tolist()],
            "seed": int(seed) + 1,       # cma treats 0 as "draw a random seed"
            "maxfevals": max_evals,
            "verbose": -9,
            "verb_log": 0,
        },
    )
    return np.asarray(es.result.xbest, dtype=float)


def _optimize_grid_nelder_mead(
    traced: _Traced, spec: ParamSpec, *, max_evals: int, n_grid: int = 5
) -> np.ndarray:
    """Coarse grid to bracket the optimum, then Nelder-Mead to polish it.

    The grid matters: Nelder-Mead is local, and the objective is flat in β once
    every foreign edge has saturated at ``W_MIN``, so a bad start simply stalls.
    """
    axes = [np.linspace(lo, hi, n_grid) for lo, hi in zip(spec.lower, spec.upper)]
    grid = list(itertools.product(*axes))
    values = [traced(np.asarray(pt)) for pt in grid]
    best = np.asarray(grid[int(np.argmin(values))], dtype=float)

    res = minimize(
        traced,
        best,
        method="Nelder-Mead",
        bounds=list(zip(spec.lower, spec.upper)),
        options={
            "maxfev": max(max_evals - len(grid), spec.dim * 10),
            "xatol": 1e-3,
            "fatol": 1e-4,
        },
    )
    return np.asarray(res.x, dtype=float)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def build_folds(
    tree: Tree,
    edges: Sequence[Edge],
    exam: str,
    *,
    holdout_frac: float = 0.2,
    seed: int = 0,
    min_train_rounds: int = 2,
    max_folds: Optional[int] = None,
) -> list[Fold]:
    if exam == FORWARD_CHAINING:
        return forward_chaining_folds(
            tree, edges, min_train_rounds=min_train_rounds, max_folds=max_folds
        )
    if exam == STRATIFIED:
        return stratified_folds(tree, edges, holdout_frac=holdout_frac, seed=seed)
    raise ValueError(f"unknown exam {exam!r}; expected {FORWARD_CHAINING} or {STRATIFIED}")


@dataclass
class FitResult:
    weight: str
    exam: str
    optimizer: str
    seed: int
    sigma_base: float
    holdout_sigma: str
    n_edges: int
    n_folds: int
    folds: list[str]
    strata: dict
    params: dict
    holdout: dict
    baselines: dict
    kernel_hyperparameters: dict
    history: list[dict]
    cross_exam: dict = field(default_factory=dict)
    weight_fn: Optional[WeightFunction] = field(repr=False, default=None)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "weight_fn"}

    def save(self, out_dir: str | Path = "results") -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"weight_fit_{self.weight}_{self.exam}_seed{self.seed}.json"
        path.write_text(json.dumps(self.as_dict(), indent=2))
        return path


def fit_weight_function(
    weight: str,
    tree: Tree,
    *,
    edges: Optional[Sequence[Edge]] = None,
    exam: str = FORWARD_CHAINING,
    holdout_frac: float = 0.2,
    seed: int = 0,
    max_evals: int = 200,
    optimizer: str = "auto",
    sigma_base: float = SIGMA_BASE,
    holdout_sigma: str = "edge",
    min_train_rounds: int = 2,
    max_folds: Optional[int] = None,
    cross_exam: bool = True,
    out_dir: Optional[str | Path] = None,
) -> FitResult:
    """Fit one weight function's hyperparameters on held-out preference accuracy.

    ``weight`` is a key of ``SPECS`` (``"exp_product"`` or ``"sigmoid"``).
    ``exam`` selects the fitting criterion; ``FORWARD_CHAINING`` is primary and
    ``STRATIFIED`` is the secondary diagnostic. ``optimizer`` is ``"auto"``
    (CMA-ES when importable), ``"cma"``, or ``"grid_nelder_mead"``.

    The tree's active pointer supplies ``x_B``, so move it before calling if you
    want weights fitted at a different frontier.

    ``cross_exam`` re-scores the fitted parameters under the *other* exam and
    stores the result. Agreement between the two is the robustness claim;
    disagreement is resolved in favour of forward chaining.

    The returned ``baselines`` score ``UniformWeight`` and ``LineageOnlyWeight``
    on the identical folds — the only way to read the fitted number. Beating
    ``uniform`` is the claim that weighting helps at all; beating
    ``lineage_only`` is the claim that *graded* decay beats a hard cut.
    """
    if weight not in SPECS:
        raise KeyError(f"unknown weight {weight!r}; expected one of {sorted(SPECS)}")
    spec = SPECS[weight]
    edges = list(tree.edges if edges is None else edges)

    folds = build_folds(
        tree, edges, exam, holdout_frac=holdout_frac, seed=seed,
        min_train_rounds=min_train_rounds, max_folds=max_folds,
    )
    evaluator = HoldoutEvaluator(
        tree, edges, folds, seed=seed, sigma_base=sigma_base, holdout_sigma=holdout_sigma
    )
    traced = _Traced(spec, evaluator)

    if optimizer == "auto":
        optimizer = "cma" if HAS_CMA else "grid_nelder_mead"
    if optimizer == "cma":
        if not HAS_CMA:
            raise RuntimeError("optimizer='cma' requested but cma is not installed")
        theta = _optimize_cma(traced, spec, seed=seed, max_evals=max_evals)
    elif optimizer == "grid_nelder_mead":
        theta = _optimize_grid_nelder_mead(traced, spec, max_evals=max_evals)
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}")

    # CMA's xbest and Nelder-Mead's res.x are both *reported* optima; re-score so
    # the recorded numbers come from the parameters we actually return.
    theta = np.clip(theta, spec.lower, spec.upper)
    best_fn = spec.build(theta)

    result = FitResult(
        weight=weight,
        exam=exam,
        optimizer=optimizer,
        seed=seed,
        sigma_base=sigma_base,
        holdout_sigma=holdout_sigma,
        n_edges=len(edges),
        n_folds=len(folds),
        folds=[f.label for f in folds],
        strata=stratum_counts(tree, edges, folds),
        params=spec.describe(theta),
        holdout=evaluator(best_fn).as_dict(),
        baselines={
            "uniform": evaluator(UniformWeight()).as_dict(),
            "lineage_only": evaluator(LineageOnlyWeight()).as_dict(),
        },
        kernel_hyperparameters=evaluator.hypers,
        history=traced.history,
        weight_fn=best_fn,
    )

    if cross_exam:
        other = STRATIFIED if exam == FORWARD_CHAINING else FORWARD_CHAINING
        try:
            other_folds = build_folds(
                tree, edges, other, holdout_frac=holdout_frac, seed=seed,
                min_train_rounds=min_train_rounds, max_folds=max_folds,
            )
            other_eval = HoldoutEvaluator(
                tree, edges, other_folds, seed=seed,
                sigma_base=sigma_base, holdout_sigma=holdout_sigma,
            )
            result.cross_exam = {
                "exam": other,
                "fitted": other_eval(best_fn).as_dict(),
                "uniform": other_eval(UniformWeight()).as_dict(),
            }
        except ValueError as exc:
            # e.g. too few rounds for forward chaining. Not fatal to the fit.
            result.cross_exam = {"exam": other, "error": str(exc)}

    if out_dir is not None:
        result.save(out_dir)
    return result
