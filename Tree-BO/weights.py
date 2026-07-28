"""Phase 3 — per-edge weights w(e) ∈ (0,1] for the comparison log.

Each comparison edge in the log is a permanent fact (invariant I2 in
``branch_tree``), but not every fact is equally relevant to where we are
*now*. A weight ``w(e) ∈ (0,1]`` expresses that relevance: edges anchored far
from the active branch frontier B — topologically, spatially, or both — are
downweighted. Downstream the weight inflates the comparison's probit noise,

    σ_e = σ_base / w(e),

so ``w → 1`` keeps an edge fully informative and ``w → 0`` washes it out. This
module never applies that formula; it only produces ``w``. It does clamp ``w``
to ``[W_MIN, W_MAX]`` so the division above can never blow up or divide by zero.

Two distances feed every weight:

  ``d_topo(e)``   integer tree distance from the active node's branch point to
                  the edge's branch point. Computed by ``Tree.d_topo``, which
                  reads ``tree.active``. Zero on the active lineage.
  ``‖x_e − x_B‖²`` squared spatial distance from the edge's design location to
                  the frontier. We take ``x_e = x`` of the edge's **winner** —
                  the design the comparison endorsed, and hence where the
                  edge's information is localized.

Both are non-negative and both mean "further away", so every weight here is
non-increasing in each.

The lineage exemption
--------------------
The spatial term answers "how far does utility information propagate", which
is a question the GP kernel already answers with its Matérn lengthscale
(fitted ~0.33 in the SFR runs, the same order as the default
``ell_trust = 0.25``). Applying it to *active-lineage* edges therefore
double-discounts: the run's own history gets muted purely for being far from
wherever the active pointer has since wandered, and with two basins 0.55 apart
that is ``exp(−0.55²/(2·0.25²)) = 0.089``, i.e. ``σ_e = 11`` on edges the run
itself produced. Observed in a warmup round with *no* foreign edges at all:
median lineage weight 0.019, and the near-flat likelihood pinned the GP's
outputscale to its bound.

So the graded weights answer only the question they are for — *trust*: is this
comparison about the problem I am on now — and leave *smoothness* to the
kernel. Every edge with ``d_topo == 0`` gets ``w = 1`` regardless of spatial
distance; ``f_topo · g_spatial`` shapes foreign edges only. The pre-exemption
behaviour stays reachable per-instance via ``lineage_exempt=False``, which is
what an ablation arm constructs.

Active pointer vs. x_B
---------------------
``__call__(edges, x_B, tree)`` takes ``x_B`` as an explicit *location* while
``d_topo`` is read off ``tree.active``. Callers are expected to pass
``x_B = tree.node(tree.active).x``; the split exists so a caller can also score
a hypothetical frontier location against the current topology without mutating
the tree. Backtracking (``tree.set_active``) changes both, and the weights
recompute from scratch on the next call — nothing is cached.

Parameters are fixed at construction. The classes are frozen dataclasses, so
sweep them with ``dataclasses.replace(w, beta=0.5)`` rather than by assignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from branch_tree import Edge, Tree

# Clamp bounds for w. W_MIN is what keeps σ_base / w finite; W_MAX = 1 is the
# "fully informative" ceiling that σ_e = σ_base corresponds to.
W_MIN = 1e-6
W_MAX = 1.0


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #

@runtime_checkable
class WeightFunction(Protocol):
    """Maps a comparison log to one weight in (0,1] per edge.

    ``params`` exposes the named hyperparameters, for logging and for sweeps.
    """

    params: dict

    def __call__(
        self, edges: Sequence[Edge], x_B: Sequence[float], tree: Tree
    ) -> np.ndarray:
        ...


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #

def edge_features(
    edges: Sequence[Edge], x_B: Sequence[float], tree: Tree
) -> tuple[np.ndarray, np.ndarray]:
    """Per-edge ``(d_topo, squared spatial distance to x_B)``, both shape (n,).

    ``d_topo`` is measured against ``tree.active``. The spatial anchor of an
    edge is its winner's design location. Returns two empty arrays for an empty
    log rather than raising, so a weight function is safe to call on round 0.
    """
    x_B_arr = np.asarray(x_B, dtype=float).reshape(-1)
    if len(edges) == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    d_topo = np.fromiter(
        (tree.d_topo(e) for e in edges), dtype=float, count=len(edges)
    )
    x_e = np.array([tree.node(e.winner).x for e in edges], dtype=float)
    if x_e.shape[-1] != x_B_arr.shape[-1]:
        raise ValueError(
            f"x_B has dimension {x_B_arr.shape[-1]}, tree designs have {x_e.shape[-1]}"
        )
    sq_dist = np.sum((x_e - x_B_arr) ** 2, axis=-1)
    return d_topo, sq_dist


def _softplus(z: float) -> float:
    """``log(1 + e^z)``, computed without overflowing for large z."""
    return float(np.logaddexp(0.0, z))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic sigmoid, evaluated on whichever branch cannot overflow."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


class _FeatureWeight:
    """Shared plumbing: walk the tree once, then defer to the math.

    Subclasses implement ``_graded_weight``, a pure vectorized function of the
    two distance arrays. Keeping it separate from the tree traversal is what
    lets the monotonicity tests sweep a distance grid directly.

    ``weight_from_features`` is the template method around it and is the entry
    point every caller uses — the loops via ``__call__``, the tests directly
    with synthetic grids. It applies the lineage exemption and the ``[W_MIN,
    W_MAX]`` clamp in one place, so ``ExpProductWeight`` and ``SigmoidWeight``
    cannot drift apart on either: the cross-weight agreement tests compare them
    point-for-point on a shared grid, and that comparison is only meaningful if
    both are exempted by the same code.
    """

    #: Give every active-lineage edge (``d_topo == 0``) ``w = 1`` regardless of
    #: spatial distance — see "The lineage exemption" in the module docstring.
    #: A plain class attribute, so it survives on subclasses that are not
    #: dataclasses; the graded subclasses redeclare it as a trailing field to
    #: make it settable per-instance. Deliberately *not* in ``params``: it
    #: selects a mode, it is not a continuous hyperparameter, and ``params``
    #: feeds the CMA-ES/L-BFGS parameter vectors in ``fit_weights``.
    lineage_exempt: bool = True

    def _graded_weight(
        self, d_topo: np.ndarray, sq_dist: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError

    def weight_from_features(
        self, d_topo: np.ndarray, sq_dist: np.ndarray
    ) -> np.ndarray:
        w = self._graded_weight(d_topo, sq_dist)
        if self.lineage_exempt:
            w = np.where(d_topo == 0, W_MAX, w)
        return np.clip(w, W_MIN, W_MAX)

    def __call__(
        self, edges: Sequence[Edge], x_B: Sequence[float], tree: Tree
    ) -> np.ndarray:
        return self.weight_from_features(*edge_features(edges, x_B, tree))


# --------------------------------------------------------------------------- #
# Implementations
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ExpProductWeight(_FeatureWeight):
    """Option A: a product of two exponential decays, one per distance.

        w = exp(−β · d_topo) · exp(−‖x_e − x_B‖² / (2 · ℓ_trust²))

    applied to foreign edges only: under the default ``lineage_exempt=True``
    every ``d_topo == 0`` edge is 1 outright, so ``ell_trust`` sets the spatial
    trust radius *across* forks and never discounts the active lineage.
    ``beta`` controls how fast relevance falls off across forks.
    """

    beta: float = 1.0
    ell_trust: float = 0.25
    lineage_exempt: bool = True

    def __post_init__(self) -> None:
        if self.beta < 0:
            raise ValueError(f"beta must be >= 0, got {self.beta}")
        if self.ell_trust <= 0:
            raise ValueError(f"ell_trust must be > 0, got {self.ell_trust}")

    @property
    def params(self) -> dict:
        return {"beta": self.beta, "ell_trust": self.ell_trust}

    def _graded_weight(
        self, d_topo: np.ndarray, sq_dist: np.ndarray
    ) -> np.ndarray:
        return np.exp(-self.beta * d_topo) * np.exp(
            -sq_dist / (2.0 * self.ell_trust ** 2)
        )


@dataclass(frozen=True)
class SigmoidWeight(_FeatureWeight):
    """Option E: a logistic function of a linear score in the two distances.

        w = σ( softplus(η_topo)·(−d_topo) + softplus(η_spatial)·(−‖x_e−x_B‖²) + bias )

    The softplus is a *sign constraint*, not an optimizer trick: it makes both
    effective coefficients strictly positive for any real η, so w is monotone
    non-increasing in each distance no matter what the parameters are. That
    property is what the ablation is testing, so it must not be assumable-away
    by an unlucky parameter draw.

    Three free parameters — ``eta_topo``, ``eta_spatial``, ``bias`` — all
    unconstrained reals. ``bias`` sets the ceiling on *foreign* edges: one at
    ``d_topo = 1, sq_dist = 0`` gets ``σ(bias − softplus(eta_topo))``, which
    approaches but never reaches 1. Lineage edges are exactly 1 under the
    default ``lineage_exempt=True`` rather than ``σ(bias)`` — the same
    exemption ``ExpProductWeight`` gets, applied by the shared base so the two
    stay comparable.
    """

    eta_topo: float = 0.0
    eta_spatial: float = 0.0
    bias: float = 0.0
    lineage_exempt: bool = True

    @property
    def params(self) -> dict:
        return {
            "eta_topo": self.eta_topo,
            "eta_spatial": self.eta_spatial,
            "bias": self.bias,
        }

    def _graded_weight(
        self, d_topo: np.ndarray, sq_dist: np.ndarray
    ) -> np.ndarray:
        z = (
            _softplus(self.eta_topo) * (-d_topo)
            + _softplus(self.eta_spatial) * (-sq_dist)
            + self.bias
        )
        return _sigmoid(z)


@dataclass(frozen=True)
class UniformWeight(_FeatureWeight):
    """Ablation baseline: every edge fully informative, σ_e = σ_base.

    This is the no-weighting control — the model the tree reduces to when the
    topological prior is switched off entirely.
    """

    @property
    def params(self) -> dict:
        return {}

    def _graded_weight(
        self, d_topo: np.ndarray, sq_dist: np.ndarray
    ) -> np.ndarray:
        return np.ones_like(d_topo)


@dataclass(frozen=True)
class LineageOnlyWeight(_FeatureWeight):
    """Ablation baseline: a hard cut at the active branch point.

    Edges on the active lineage (``d_topo == 0``) keep full weight; every
    foreign edge collapses to ``eps``. Spatial distance is ignored. This is the
    limiting case of ``ExpProductWeight`` as β → ∞ with ℓ_trust → ∞, and it
    isolates how much of the method's benefit comes from the *graded* decay
    rather than from merely knowing which edges are local.
    """

    eps: float = 1e-6

    def __post_init__(self) -> None:
        if not (0 < self.eps <= 1):
            raise ValueError(f"eps must be in (0, 1], got {self.eps}")

    @property
    def params(self) -> dict:
        return {"eps": self.eps}

    def _graded_weight(
        self, d_topo: np.ndarray, sq_dist: np.ndarray
    ) -> np.ndarray:
        return np.where(d_topo == 0, 1.0, self.eps)
