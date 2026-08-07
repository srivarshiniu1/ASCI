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

Two features feed every weight:

  ``d_topo(e)``   number of forks separating the edge from the active path
                  root->B. Computed by ``Tree.d_topo``, which reads
                  ``tree.active``. Zero exactly on the active lineage, one or
                  more everywhere else.
  spatial         how far the edge sits from the frontier in design space. We
                  take ``x_e = x`` of the edge's **winner** — the design the
                  comparison endorsed, and hence where the edge's information is
                  localized — and measure it against ``x_B``: as the normalized
                  L1 distance ``δ(e)`` for ``ExpProductWeight``, or as a squared
                  distance ``‖x_e − x_B‖²`` for ``SigmoidWeight``.

Both mean "further away" as they grow, so every weight here is non-increasing in
topological and spatial remoteness.

How the two compose
-------------------
``ExpProductWeight`` couples them rather than multiplying them:

    δ(e) = (1/d) · Σ_i |x_e,i − x_B,i|          ∈ [0, 1]
    w    = exp( −β · d_topo · δ(e)^γ )

The spatial term no longer discounts on its own account; it *modulates how much
the topological distance costs*. An edge sitting where the frontier sits
(δ → 0) pays nothing for being far across the tree; an edge at the opposite
corner of the box (δ = 1) pays the full ``exp(−β·d_topo)``. The product form
charged both tolls independently, so a co-located edge one fork away was still
discounted by its topology, and a spatially distant lineage edge was discounted
for a distance the kernel had already accounted for.

The immediate consequence is that ``d_topo = 0`` pins ``w = 1`` for any δ. That
is not a special case to be patched in this module — it is the lineage
exemption, arrived at through the metric rather than bolted on, and it is sound
only because ``d_topo == 0`` now means exactly "lineage" (see below).

The spatial term is exogenous, and that is the whole point
---------------------------------------------------------
δ is a fixed function of two things the GP has no say in: the tree's recorded
designs and the declared parameter box. It does not read a lengthscale, an
outputscale, or any other fitted quantity.

That matters because the weights feed the fit. Under the previous form the
spatial term was the fitted kernel's own correlation ρ̂, which closed a loop —
weights → σ_e → fit → lengthscales → ρ̂ → weights. Every round's weights were
then a function of a posterior those weights had helped produce, and no
observed change in regret could be attributed to the weighting rather than to
the feedback. Lagging the model by one round (see ``rho_hat``) narrows the loop
but does not open it. δ opens it: the weight vector for a given tree, frontier
and (β, γ) is the same whatever the GP believes, so "the weighting caused this"
is a claim about one direction of influence only.

Boundedness comes free with exogeneity. ``x_e`` and ``x_B`` are min-max
normalized to [0, 1] per dimension against the declared range endpoints, so
each ``|x_e,i − x_B,i| ≤ 1`` and the mean over ``d`` dimensions keeps δ in
[0, 1] — with no scale parameter to choose. There is deliberately no
``ell_trust``, no radius and no bandwidth: on a bounded δ, ``γ`` alone does the
shaping, because ``δ^γ`` is monotone in γ across the whole range and pins both
endpoints (``0^γ = 0``, ``1^γ = 1``). ``γ < 1`` spreads the discount so even
nearby edges pay a share of the fork; ``γ > 1`` concentrates it so only edges
out near the far wall pay in full; ``γ = 0`` removes the spatial term entirely.

Weighting the per-dimension terms by inverse lengthscales would undo both
properties at once — it is the circularity back again, and it makes δ unbounded,
so ``δ^γ`` amplifies the penalty past ``exp(−β·d_topo)`` instead of discounting
it. ``weight_from_features`` therefore *raises* on ``δ > 1`` rather than
clamping; see the guard there.

The kernel correlation survives as ``spatial_mode="kernel"``, unchanged, so the
alternative is on the record as evaluated rather than unconsidered. Only that
mode requires a ``model``; ``rho_hat`` is not even called in the others.

Callers pass the model they have *before* the round's refit, i.e. the previous
round's posterior. Under ``spatial_mode="kernel"`` that lag is load-bearing —
weighting with a fit the weights themselves produced is circular. Under ``"l1"``
and ``"off"`` the argument is unused and the question does not arise.

The lineage exemption
--------------------
The spatial term answers "how far does utility information propagate", which
is a question the GP kernel already answers with its Matérn lengthscale.
Charging *active-lineage* edges for it double-discounts: the run's own history
gets muted purely for being far from wherever the active pointer has since
wandered. Observed in a warmup round with *no* foreign edges at all: median
lineage weight 0.019, and the near-flat likelihood pinned the GP's outputscale
to its bound.

So the graded weight answers only the question it is for — *trust*: is this
comparison about the problem I am on now — and leaves *smoothness* to the
kernel. Every lineage edge gets ``w = 1`` regardless of spatial distance.
Under the coupled form that falls out of the algebra (``d_topo = 0`` ⇒
``w = 1``) rather than being applied as a separate ``np.where``; the explicit
exemption survives only to give the ablation arm something to switch off via
``lineage_exempt=False``, and to hold ``SigmoidWeight`` and the ablation
baselines to the same rule. ``ExpProductWeight`` short-circuits ``d_topo == 0``
before evaluating ``δ^γ`` rather than letting the algebra reach it, because the
co-located-lineage corner (δ = 0, γ = 0) would otherwise rest on numpy's
``0.0 ** 0.0 == 1``. The value is the same either way; the reason it is 1 should
not be a convention.

What counts as lineage
----------------------
``Tree.is_lineage_edge``: **either endpoint** of the comparison lies on the
path root->``tree.active``. Not the edge's anchor, and not the winner alone.

  * Not the anchor, because two siblings compared off the path (``S ≻ T`` with
    the pointer on their sibling ``R``) diverge at a node that *is* on the
    path, while neither design ever was. That comparison is news from a branch
    the run did not take.
  * Not the winner alone, because after backtracking to a rejected node ``R``
    the edge ``S ≻ R`` has only its loser on the path. It is the run's own
    record of why it left, and the "climb out of a known-deficient point"
    prior needs it at full strength.

``d_topo == 0`` is now *equivalent* to this predicate rather than an
independent approximation of it — ``Tree.d_topo`` short-circuits on it, so the
two cannot drift apart, and ``weight_from_features`` re-checks the equivalence
on every call (see there for why a metric this load-bearing gets a runtime
guard rather than only a test). The previous branch-point-to-branch-point
metric read 0 for a whole abandoned subtree in the round after a backtrack,
which is what made a separate predicate necessary in the first place.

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

# Float slack on the δ ∈ [0, 1] guard. Sized for accumulated rounding in the
# per-dimension mean, not for absorbing a design that genuinely sits outside the
# declared box — a node one part in 10⁻³ past the wall is a bug, and 1e-9 lets
# it be reported as one.
DELTA_TOL = 1e-9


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
        self,
        edges: Sequence[Edge],
        x_B: Sequence[float],
        tree: Tree,
        model,
    ) -> np.ndarray:
        ...


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #

#: Legal values for ``edge_features(anchor=...)``. See that function.
ANCHOR_WINNER = "winner"
ANCHOR_MIDPOINT = "midpoint"
ANCHORS = (ANCHOR_WINNER, ANCHOR_MIDPOINT)


def _anchor_points(edges: Sequence[Edge], tree: Tree, anchor: str) -> np.ndarray:
    """``(n, d)`` spatial anchor per edge, under ``anchor``.

    One helper for all three spatial readers — ``edge_features``, ``delta_l1``
    and ``rho_hat``. They must agree: ``ExpProductWeight`` takes ``sq_dist``
    from the first and ``delta`` from the second in the same call, so an anchor
    threaded into one and not the others would silently mix two conventions
    inside a single weight, and under the default ``spatial_mode="l1"`` the flag
    would not reach the live arm at all.

    Validated here rather than only at the callers: this is the single point
    every anchor-aware path funnels through, so an unrecognised value cannot
    reach a distance computation and be silently treated as "midpoint".
    """
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {ANCHORS}, got {anchor!r}")

    x_w = np.array([tree.node(e.winner).x for e in edges], dtype=float)
    if anchor == ANCHOR_WINNER:
        return x_w
    x_l = np.array([tree.node(e.loser).x for e in edges], dtype=float)
    return 0.5 * (x_w + x_l)


def edge_features(
    edges: Sequence[Edge], x_B: Sequence[float], tree: Tree,
    *, anchor: str = ANCHOR_WINNER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-edge ``(d_topo, squared spatial distance to x_B, lineage)``, shape (n,).

    ``d_topo`` and ``lineage`` are both measured against ``tree.active``. Returns
    three empty arrays for an empty log rather than raising, so a weight function
    is safe to call on round 0.

    ``lineage`` is a boolean mask from ``Tree.is_lineage_edge`` and is *not*
    ``d_topo == 0`` — see that method for why the two differ, and for the
    backtrack state where the difference has teeth.

    The spatial anchor
    ------------------
    ``anchor`` selects the point an edge is measured from:

    ``"winner"`` (default)
        ``x_e = x_winner``. What every result under ``results/`` was generated
        with, so the default keeps this function byte-identical.
    ``"midpoint"``
        ``x_e = (x_winner + x_loser) / 2``. Motivated by rank-three elicitation:
        a loser-vs-loser edge's winner is a *rejected* sibling, so under
        ``"winner"`` the edge anchors away from ``x_B`` and the spatial term
        discounts it — new information suppressed by the mechanism meant to
        protect locality. The midpoint reading is also the more consistent one
        in general: utility rises from loser to winner, so the gradient the
        comparison reports lives between them, not at one end.

    Neither is presumed correct. For a loser-vs-loser edge whose endpoints
    straddle the winner, the midpoint can land the round's *least* reliable
    comparison nearest ``x_B``, which is a real cost. The choice is an
    experimental arm, not a default to be argued about — see stage 6.
    """
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {ANCHORS}, got {anchor!r}")
    x_B_arr = np.asarray(x_B, dtype=float).reshape(-1)
    if len(edges) == 0:
        return (np.zeros(0, dtype=float), np.zeros(0, dtype=float),
                np.zeros(0, dtype=bool))

    d_topo = np.fromiter(
        (tree.d_topo(e) for e in edges), dtype=float, count=len(edges)
    )
    lineage = np.fromiter(
        (tree.is_lineage_edge(e) for e in edges), dtype=bool, count=len(edges)
    )
    x_e = _anchor_points(edges, tree, anchor)
    if x_e.shape[-1] != x_B_arr.shape[-1]:
        raise ValueError(
            f"x_B has dimension {x_B_arr.shape[-1]}, tree designs have {x_e.shape[-1]}"
        )
    sq_dist = np.sum((x_e - x_B_arr) ** 2, axis=-1)
    return d_topo, sq_dist, lineage


def _reject_delta_outside_the_unit_interval(delta: np.ndarray, where: str) -> None:
    """Raise unless every ``delta`` lies in ``[0, 1]`` (up to ``DELTA_TOL``).

    δ ∈ [0, 1] is *guaranteed* only if every design lies in the declared box.
    Nothing in this module enforces that: ``x`` comes off the tree as recorded,
    and an encoding bug or an extrapolated proposal puts a node outside it. The
    consequence is silent and backwards — with δ > 1, ``δ^γ > 1``, so
    ``exp(−β·d_topo·δ^γ) < exp(−β·d_topo)`` and the edge is penalized *harder*
    than the full topological cost that is supposed to be the floor. Every limit
    in the docstring above stops holding, and nothing in the weight vector looks
    obviously wrong.

    Raise rather than clamp. Clamping to 1 would silently relabel an
    out-of-box design as a corner-of-the-box one and let the run continue on a
    design the search was never asked to consider; the caller needs to hear
    about it while the offending node is still identifiable.

    Negative δ cannot arise from an L1 distance, but ``weight_from_features``
    accepts δ from callers other than ``delta_l1``, and a negative one raised to
    a fractional γ is a NaN that propagates into σ_e. Checked in the same pass.
    """
    delta = np.asarray(delta, dtype=float)
    bad = np.flatnonzero((delta > 1.0 + DELTA_TOL) | (delta < 0.0))
    if bad.size == 0:
        return
    i = int(bad[0])
    raise ValueError(
        f"delta must lie in [0, 1]; {where} gives delta={delta[i]!r} at index "
        f"{i} ({bad.size} of {delta.size} out of range). delta is normalized "
        "L1 against the declared parameter range, so this means a design sits "
        "outside the declared box — check the encoding, or the proposal that "
        "extrapolated past it. Not clamped: delta > 1 makes delta**gamma "
        "amplify the topological penalty past exp(-beta*d_topo) instead of "
        "discounting it."
    )


def delta_l1(
    edges: Sequence[Edge], x_B: Sequence[float], tree: Tree,
    *, anchor: str = ANCHOR_WINNER,
) -> np.ndarray:
    """Normalized L1 distance from each edge's winner to ``x_B``, in [0, 1].

        δ(e) = (1/d) · Σ_i |x_e,i − x_B,i|

    The spatial term ``ExpProductWeight`` uses under its default
    ``spatial_mode="l1"``. Exogenous by construction: tree geometry and the
    declared box, no model, no fitted hyperparameter, no free scale — see "The
    spatial term is exogenous" in the module docstring for why that is the
    property the whole form exists to have.

    The mean rather than the sum is what makes the range ``[0, 1]`` independent
    of dimension, so a γ tuned in 2-D means the same thing in 6-D. It also makes
    the far corner reachable: ``δ = 1`` exactly when every coordinate is at the
    opposite end of its range.

    Raises if any δ exceeds 1, which happens only if a design lies outside the
    declared box. Takes no ``model`` argument, and there is nothing to lag.
    """
    if len(edges) == 0:
        return np.zeros(0, dtype=float)

    x_B_arr = np.asarray(x_B, dtype=float).reshape(-1)
    x_e = _anchor_points(edges, tree, anchor)
    if x_e.shape[-1] != x_B_arr.shape[-1]:
        raise ValueError(
            f"x_B has dimension {x_B_arr.shape[-1]}, tree designs have {x_e.shape[-1]}"
        )
    delta = np.mean(np.abs(x_e - x_B_arr), axis=-1)
    _reject_delta_outside_the_unit_interval(
        delta, where=f"the log against x_B={list(x_B_arr)}"
    )
    return delta


def _covar_module(model):
    """Pull a kernel out of ``model``, which may already be one.

    Accepts a fitted GP (anything carrying ``.covar_module``) or a bare kernel,
    so callers can hand over the model they have without unwrapping it.
    """
    return getattr(model, "covar_module", model)


def _kernel_dtype(kernel):
    """The dtype ``kernel`` computes in, read off its parameters.

    Falls back to an explicit ``.dtype`` attribute for parameterless stand-ins
    (the test stubs that pin ρ̂ to a fixed value), and refuses to guess for
    anything that offers neither — a wrong guess here is a silent precision
    change, which is the class of bug this function exists to close.
    """
    params = getattr(kernel, "parameters", None)
    if callable(params):
        for p in params():
            return p.dtype
    explicit = getattr(kernel, "dtype", None)
    if explicit is not None:
        return explicit
    raise ValueError(
        f"cannot determine the dtype of {type(kernel).__name__}: it exposes "
        "neither parameters nor a .dtype attribute"
    )


def rho_hat(
    edges: Sequence[Edge], x_B: Sequence[float], tree: Tree, model,
    *, anchor: str = ANCHOR_WINNER,
) -> np.ndarray:
    """Kernel correlation between each edge's winner and ``x_B``, in (0, 1].

        ρ̂(x_e, x_B) = k(x_e, x_B) / sqrt( k(x_e, x_e) · k(x_B, x_B) )

    The normalisation divides the outputscale out, which matters here because
    that parameter rails to its bound in exactly the near-flat-likelihood rounds
    where the weights matter most. Being ARD-aware, ρ̂ discounts along a ridge
    differently from across it, which no isotropic radius can.

    Reached only from ``spatial_mode="kernel"``, the retained ablation. The
    default ``"l1"`` arm never calls this — that is the coupling it removes.

    ``model`` is required and ``None`` raises. There used to be a fallback that
    returned zeros, and zeros is exactly what a γ = 0 spatial ablation produces
    — so a caller that forgot the argument got the topology-only arm,
    byte-for-byte, with no way for any downstream record to tell that run apart
    from a deliberately ablated one. A configuration that can be entered by
    omission is not a configuration. At cold start, where no fit exists to lag,
    pass ``weighted_gp.prior_bootstrap_kernel(dim)``: the model's prior belief
    is a real answer to the question ρ̂ asks, and ``None`` is not.

    **Pure.** Nothing reachable from ``model``, ``tree`` or ``edges`` is written
    to. This used to call ``kernel.to(dtype=torch.float64)``, and
    ``nn.Module.to`` is *in-place*: it re-typed the caller's kernel behind its
    back, which on the cold-start round silently converted the bootstrap module
    from float32 to float64 and nudged its lengthscale. Worse in principle than
    in practice — the loops hold that kernel across rounds, and a fitted
    ``covar_module`` is the live acquisition model's own — so the conversion now
    runs on the *inputs*, which are ours, and the kernel's dtype is asserted
    rather than imposed.
    """
    if model is None:
        raise ValueError(
            "pass the lagged model (use prior hyperparameters at cold start); "
            "spatial_mode='off' is the topology-only arm, and spatial_mode="
            "'l1' needs no model at all"
        )
    if len(edges) == 0:
        return np.zeros(0, dtype=float)

    import torch

    kernel = _covar_module(model)
    dtype = _kernel_dtype(kernel)
    if dtype is not torch.float64:
        raise ValueError(
            f"kernel must be float64, got {dtype}. rho_hat will not convert it: "
            "nn.Module.to is in-place and this kernel belongs to the caller. "
            "Build it with baseline._make_covar_module, which returns float64."
        )
    x_e = _anchor_points(edges, tree, anchor)
    x_B_arr = np.asarray(x_B, dtype=float).reshape(1, -1)
    with torch.no_grad():
        # The inputs are converted to the kernel's dtype, never the reverse.
        xe_t = torch.as_tensor(x_e, dtype=dtype)
        xb_t = torch.as_tensor(x_B_arr, dtype=dtype)
        k_eB = kernel(xe_t, xb_t).to_dense().reshape(-1)
        k_ee = kernel(xe_t, xe_t).to_dense().diagonal()
        k_BB = kernel(xb_t, xb_t).to_dense().reshape(())
        rho = k_eB / torch.sqrt(k_ee * k_BB)
        out = rho.cpu().numpy().astype(float)
    # A correlation cannot leave [0, 1] for a stationary positive kernel, but
    # float error at ρ̂ ≈ 1 can, and ``rho ** gamma`` of a hair-negative value is
    # a NaN. Clip rather than trust the arithmetic.
    return np.clip(out, 0.0, 1.0)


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

    #: Give every active-lineage edge ``w = 1`` regardless of spatial distance
    #: — see "The lineage exemption" in the module docstring. A plain class
    #: attribute, so it survives on subclasses that are not dataclasses; the
    #: graded subclasses redeclare it as a trailing field to make it settable
    #: per-instance. Deliberately *not* in ``params``: it selects a mode, it is
    #: not a continuous hyperparameter, and ``params`` feeds the CMA-ES/L-BFGS
    #: parameter vectors in ``fit_weights``.
    lineage_exempt: bool = True

    #: Which point an edge is measured from — ``"winner"`` (today's behaviour,
    #: and what every result under ``results/`` used) or ``"midpoint"``. Like
    #: ``lineage_exempt`` this selects a mode rather than being a continuous
    #: hyperparameter, so it is *not* in the optimizer's theta vector; unlike it,
    #: it does appear in ``params``, because a fitted (beta, gamma) is only
    #: interpretable alongside the anchor it was fitted under.
    anchor: str = ANCHOR_WINNER

    def _consults_kernel(self) -> bool:
        """Whether ``__call__`` has to compute ρ̂, and hence needs a ``model``.

        False for everything except ``ExpProductWeight`` in
        ``spatial_mode="kernel"``. The requirement is stated by the class (and
        by the mode), not by the caller's diligence, which is what the blanket
        "every weight must be handed a model" rule was buying — at the price of
        making the default arm, which never reads a kernel, look like it
        depends on one.

        The trap that rule guarded still cannot fire: it existed because an
        omitted ρ̂ defaulted to zeros and ρ̂ = 0 *is* the topology-only ablation,
        so a dropped argument silently changed arms. A mode that never reads ρ̂
        cannot be reconfigured by what ρ̂ is.
        """
        return False

    def _graded_weight(
        self,
        d_topo: np.ndarray,
        sq_dist: np.ndarray,
        rho: np.ndarray,
        delta: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError

    def weight_from_features(
        self,
        d_topo: np.ndarray,
        sq_dist: np.ndarray,
        lineage: np.ndarray,
        rho: np.ndarray,
        delta: np.ndarray,
    ) -> np.ndarray:
        """Check the metric/predicate invariant, then grade, exempt, and clamp.

        ``lineage`` is required rather than derived from ``d_topo == 0``. The
        two are equivalent by construction in ``Tree.d_topo``, and the check
        below is what keeps that true: passing both and verifying they agree
        turns any future divergence into an immediate error at the one place
        every weight flows through, instead of a silent reweighting that only
        shows up as a worse regret curve. It is a runtime check and not only a
        test because the tree shape that breaks it is a *state* — one specific
        round after one specific backtrack — that a test suite reaches only if
        someone thought to build it.

        ``rho`` and ``delta`` are both required, and for the same reason: each
        one, omitted, would default to zeros, and zeros is a *different arm* in
        both cases rather than a neutral value. ρ̂ = 0 is the topology-only
        ablation; δ = 0 hands every edge ``w = 1``, which is the uniform arm.
        Weights that read neither (the sigmoid, the two ablation baselines)
        still have to be handed both, so that "this weight does not consult the
        kernel" and "this weight does not consult geometry" are properties of
        the class rather than of how carefully the caller was reading.

        The δ ∈ [0, 1] guard runs here rather than only in ``delta_l1``,
        because this is the funnel every weight passes through and the tests
        and the fitting code reach it with synthetic δ that never went through
        ``delta_l1``.
        """
        d_topo = np.asarray(d_topo, dtype=float)
        lineage = np.asarray(lineage, dtype=bool)
        bad = (d_topo == 0) != lineage
        if np.any(bad):
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(
                "d_topo == 0 must be equivalent to is_lineage_edge; edge "
                f"{i} has d_topo={d_topo[i]} with lineage={bool(lineage[i])}. "
                "A foreign edge scores >= 1 and a lineage edge scores 0 — see "
                "Tree.d_topo."
            )
        delta = np.broadcast_to(
            np.asarray(delta, dtype=float), d_topo.shape
        )
        _reject_delta_outside_the_unit_interval(delta, where="weight_from_features")
        w = self._graded_weight(
            d_topo, np.asarray(sq_dist, dtype=float), rho, delta
        )
        if self.lineage_exempt:
            w = np.where(lineage, W_MAX, w)
        return np.clip(w, W_MIN, W_MAX)

    def __call__(
        self,
        edges: Sequence[Edge],
        x_B: Sequence[float],
        tree: Tree,
        model,
    ) -> np.ndarray:
        d_topo, sq_dist, lineage = edge_features(
            edges, x_B, tree, anchor=self.anchor
        )
        # ρ̂ is computed only where it is read. Calling it unconditionally would
        # make every arm — including the two that are defined by not consulting
        # the GP — require a fitted model, which is the coupling the L1 form
        # exists to remove.
        rho = (
            rho_hat(edges, x_B, tree, model, anchor=self.anchor)
            if self._consults_kernel()
            else np.zeros(len(edges), dtype=float)
        )
        return self.weight_from_features(
            d_topo, sq_dist, lineage, rho,
            delta_l1(edges, x_B, tree, anchor=self.anchor)
        )


# --------------------------------------------------------------------------- #
# Implementations
# --------------------------------------------------------------------------- #

#: The three spatial terms ``ExpProductWeight`` can use. See the class docstring.
SPATIAL_MODES = ("l1", "off", "kernel")


@dataclass(frozen=True)
class ExpProductWeight(_FeatureWeight):
    """Option A: topological decay, attenuated by an exogenous spatial term.

        δ(e) = (1/d) · Σ_i |x_e,i − x_B,i|          ∈ [0, 1]
        w    = exp( −β · d_topo · δ(e)^γ )

    ``β`` sets how fast relevance falls off across forks. ``γ`` shapes how the
    fork's cost varies with distance, and because δ is bounded in [0, 1] it is
    the *only* shaping knob — there is no ``ell_trust``, no radius and no
    bandwidth, and none is needed: ``δ^γ`` pins both endpoints (``0^γ = 0``,
    ``1^γ = 1``) and only bends the interior.

      ``γ = 0``   ``δ^0 = 1`` — the spatial term is ignored and every foreign
                  edge pays the full ``exp(−β·d_topo)``. The *topology-only* arm.
      ``0<γ<1``   the discount is spread: even a nearby edge pays a substantial
                  share of the fork.
      ``γ = 1``   the fork's cost is linear in the normalized distance.
      ``γ > 1``   the discount concentrates out near the far wall, so only edges
                  most of a box away still pay in full and the weighting is
                  softened toward ``w = 1`` everywhere else.

    Why δ and not the kernel correlation
    ------------------------------------
    δ reads the tree's recorded designs and the declared parameter box, and
    nothing else. The previous form used the fitted GP's own correlation ρ̂,
    which closed a loop — weights → σ_e → fit → lengthscales → ρ̂ → weights — so
    that no change in outcome could be attributed to the weighting rather than
    to the feedback. δ is exogenous, which makes the causal direction
    arguable; see the module docstring for the full argument.

    Do not weight the per-dimension terms by inverse lengthscales. It
    reintroduces exactly that coupling, and it unbounds δ, at which point
    ``δ^γ`` amplifies the penalty past ``exp(−β·d_topo)`` rather than
    discounting it. ``weight_from_features`` raises on ``δ > 1`` for that reason.

    ``d_topo == 0`` gives ``w = 1`` for any δ, which is the lineage exemption
    falling out of the algebra — sound because ``d_topo == 0`` means exactly
    "lineage" (``weight_from_features`` enforces it). There is no longer a
    foreign edge at ``d_topo == 0`` for the spatial term to have to discount on
    its own; the metric hands the abandoned-subtree case a 1 instead.

    Spatial modes
    -------------
    ``"l1"``      (default) the form above.
    ``"off"``     forces ``γ = 0``, leaving ``w = exp(−β·d_topo)``: pure
                  topology, the arm that asks what the spatial term is worth.
    ``"kernel"``  the previous form, ``w = exp(−β·d_topo·(1 − ρ̂)^γ)``, with ρ̂
                  the fitted kernel's correlation. Kept unchanged as the
                  ablation that shows the coupled alternative was evaluated
                  rather than passed over. The only mode that needs a ``model``.

    ``"off"`` and ``gamma=0.0`` land on the same numbers under ``"l1"``, and
    ``test_weight_limits`` asserts they are bit-identical. Prefer ``"off"``
    anyway: it states the intent — ablate the spatial term — where ``gamma=0``
    states a parameter value that happens to imply it, and the run records carry
    ``spatial_mode`` explicitly, so an ablated run stays identifiable after the
    fact instead of having to be inferred from a swept hyperparameter.

    There is no ``"on"``. It used to be the default and it meant the kernel
    form; leaving it as an alias would let an old config or a resumed sweep
    select whichever mode happened to inherit the name. ``__post_init__``
    rejects it and names both replacements.

    A ``γ`` fitted under any earlier form does not carry over. ``δ`` and
    ``(1 − ρ̂)`` are different quantities on different scales, so a persisted γ
    is not a starting point — it needs a refit.
    """

    beta: float = 1.0
    gamma: float = 1.0
    spatial_mode: str = "l1"
    lineage_exempt: bool = True
    anchor: str = ANCHOR_WINNER

    def __post_init__(self) -> None:
        if self.beta < 0:
            raise ValueError(f"beta must be >= 0, got {self.beta}")
        if self.gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {self.gamma}")
        if self.spatial_mode == "on":
            raise ValueError(
                "spatial_mode='on' no longer exists; it named the kernel-"
                "correlation form, which is now spatial_mode='kernel'. The "
                "default is 'l1' (normalized L1 distance). Say which one you "
                "mean — they are different arms, and any gamma fitted under "
                "'on' needs a refit before it means anything under 'l1'."
            )
        if self.spatial_mode not in SPATIAL_MODES:
            raise ValueError(
                f"spatial_mode must be one of {SPATIAL_MODES}, got "
                f"{self.spatial_mode!r}"
            )
        if self.anchor not in ANCHORS:
            raise ValueError(f"anchor must be one of {ANCHORS}, got {self.anchor!r}")

    @property
    def params(self) -> dict:
        return {"beta": self.beta, "gamma": self.gamma, "anchor": self.anchor}

    def _consults_kernel(self) -> bool:
        return self.spatial_mode == "kernel"

    def _graded_weight(
        self,
        d_topo: np.ndarray,
        sq_dist: np.ndarray,
        rho: np.ndarray,
        delta: np.ndarray,
    ) -> np.ndarray:
        if self.spatial_mode == "kernel":
            # The retained ablation, byte-for-byte as it was. gamma sits on the
            # dissimilarity (1 - rho), not on rho.
            return np.exp(-self.beta * d_topo * (1.0 - rho) ** self.gamma)

        # "off" is gamma = 0 by construction rather than by coincidence: one
        # expression, one exponent, so the two cannot drift apart numerically
        # while the tests claim they are identical.
        gamma = 0.0 if self.spatial_mode == "off" else self.gamma

        # d_topo == 0 returns 1 by short-circuit, not by algebra. The exponent
        # is a product with zero in it either way, but the co-located-lineage
        # corner (delta = 0, gamma = 0) would reach ``0.0 ** 0.0`` first, and
        # the lineage exemption should not rest on numpy's reading of that.
        w = np.ones_like(d_topo)
        foreign = d_topo != 0.0
        if np.any(foreign):
            # ``0.0 ** 0.0 == 1`` still does the right thing here, and is meant:
            # at gamma = 0 the spatial term is switched off, so a foreign edge
            # sitting exactly on the frontier pays the full topological cost
            # like any other. That is the gamma = 0 row of the limits table
            # winning over the delta = 0 row, which is what makes "off" a pure
            # topological arm rather than a uniform one.
            w[foreign] = np.exp(
                -self.beta * d_topo[foreign] * delta[foreign] ** gamma
            )
        return w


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
    anchor: str = ANCHOR_WINNER

    @property
    def params(self) -> dict:
        return {
            "eta_topo": self.eta_topo,
            "eta_spatial": self.eta_spatial,
            "bias": self.bias,
            "anchor": self.anchor,
        }

    def _graded_weight(
        self,
        d_topo: np.ndarray,
        sq_dist: np.ndarray,
        rho: np.ndarray,
        delta: np.ndarray,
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
        self,
        d_topo: np.ndarray,
        sq_dist: np.ndarray,
        rho: np.ndarray,
        delta: np.ndarray,
    ) -> np.ndarray:
        return np.ones_like(d_topo)


@dataclass(frozen=True)
class LineageOnlyWeight(_FeatureWeight):
    """Ablation baseline: a hard cut at the active branch point.

    Edges on the active lineage keep full weight; every foreign edge collapses
    to ``eps``. Spatial distance is ignored. This is the limiting case of
    ``ExpProductWeight`` as β → ∞ at fixed ρ̂ < 1, and it isolates how much of
    the method's benefit comes from the *graded* decay rather than from merely
    knowing which edges are local.
    """

    eps: float = 1e-6
    anchor: str = ANCHOR_WINNER

    def __post_init__(self) -> None:
        if not (0 < self.eps <= 1):
            raise ValueError(f"eps must be in (0, 1], got {self.eps}")

    @property
    def params(self) -> dict:
        return {"eps": self.eps, "anchor": self.anchor}

    def _graded_weight(
        self,
        d_topo: np.ndarray,
        sq_dist: np.ndarray,
        rho: np.ndarray,
        delta: np.ndarray,
    ) -> np.ndarray:
        # ``eps`` everywhere, and the base's exemption lifts the lineage back to
        # 1.0. The cut deliberately lives in the exemption rather than here:
        # ``_graded_weight`` sees only the two distances, and this class's cut
        # is a lineage-membership question that ``d_topo == 0`` answers wrongly
        # one round after a backtrack. Routing it through the shared predicate
        # keeps this ablation cutting the same set the graded weights exempt.
        return np.full_like(d_topo, self.eps, dtype=float)
