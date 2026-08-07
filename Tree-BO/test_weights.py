"""Phase 3 tests — edge weights.

The load-bearing properties, in order of importance:

  1. ``SigmoidWeight`` is monotone non-increasing in *both* distances for
     *any* real parameters. The softplus is the only thing enforcing this, so
     the tests draw negative etas on purpose.
  2. The edge at the active frontier (d_topo = 0, x_e = x_B) is the most
     heavily weighted edge in the log.
  3. ``ExpProductWeight`` and ``SigmoidWeight`` decay in agreement.
  4. Moving the active pointer recomputes every weight, without touching the
     tree (Phase 1 invariants I1/I2 still hold).
"""

import dataclasses

import numpy as np
import pytest


from branch_tree import Tree
from kernel_stubs import ConstantRhoKernel
import torch

from weights import (
    W_MAX,
    W_MIN,
    ExpProductWeight,
    LineageOnlyWeight,
    SigmoidWeight,
    UniformWeight,
    WeightFunction,
    delta_l1,
    edge_features,
    rho_hat,
)
from weighted_gp import sigma_from_weights


# --------------------------------------------------------------------------- #
# Fixture: a tree with a genuine second fork, so foreign edges exist.
#
#   r(0.5) ── a(0.5) ┬─ b(0.4) ┬─ b2(0.35)
#                    │         └─ b3(0.45)
#                    └─ c(0.6) ─── c2(0.65)
#
# From active=b2 the path root->b2 is (r, a, b, b2). e_fork's winner b and e_b's
# winner b2 are both on it, so both are lineage -> d_topo 0. e_c has neither
# endpoint on it, so it is foreign: it leaves the path at the junction a and
# crosses no further fork on the way down to its anchor c -> d_topo 1.
# d_topo = [e_fork=0, e_b=0, e_c=1].
# --------------------------------------------------------------------------- #

def build_weight_tree():
    t = Tree()
    r = t.add_node((0.5,), None)
    a = t.add_node((0.5,), r)
    b = t.add_node((0.4,), a)
    b2 = t.add_node((0.35,), b)
    b3 = t.add_node((0.45,), b)
    c = t.add_node((0.6,), a)
    c2 = t.add_node((0.65,), c)

    e_fork = t.add_edge(b, c, round=1)    # anchored at a
    e_b = t.add_edge(b2, b3, round=2)     # anchored at b
    e_c = t.add_edge(c2, c, round=2)      # anchored at c -> branch point a
    edges = [e_fork, e_b, e_c]

    ids = dict(r=r, a=a, b=b, b2=b2, b3=b3, c=c, c2=c2)
    return t, ids, edges


def x_of(tree, node_id):
    return tree.node(node_id).x


ALL_WEIGHTS = [
    ExpProductWeight(beta=0.7, gamma=1.0),
    SigmoidWeight(eta_topo=0.5, eta_spatial=1.0, bias=2.0),
    UniformWeight(),
    LineageOnlyWeight(),
]

GRADED_WEIGHTS = [ALL_WEIGHTS[0], ALL_WEIGHTS[1]]  # the two that decay smoothly


#: ρ̂ = 0 for every edge. The explicit stand-in for what used to be an omitted
#: ``model`` argument: these tests are about the topological factor, and saying
#: "no correlation" out loud is what stops them from silently becoming tests of
#: whatever the fallback happened to be.
RHO_ZERO = ConstantRhoKernel(0.0)


def _inv_softplus(y: float) -> float:
    """η such that softplus(η) = y. Used to put the two weights on equal footing."""
    return float(np.log(np.expm1(y)))


def _foreign_mask(d) -> np.ndarray:
    """All-foreign lineage mask, shaped like ``d``.

    ``weight_from_features`` takes the mask explicitly rather than deriving it,
    so the grid tests — which have no tree behind them — have to state which
    question they are asking. These sweep the *graded* terms, which only shape
    foreign edges, so an exempt row would be pinned to 1.0 and the assertion
    would pass vacuously.

    Every ``d`` paired with this mask must be >= 1: ``weight_from_features``
    now rejects a foreign edge at ``d_topo == 0`` as an impossible feature row,
    which is the invariant the metric guarantees. A grid that starts at 0 is
    asking about a tree state that cannot exist.
    """
    return np.zeros(np.shape(d), dtype=bool)


def _rho_from_sq(sq, ell: float = 0.25) -> np.ndarray:
    """A stand-in ρ̂ for the grid tests: a Gaussian correlation of ``sq``.

    The grids have no GP behind them, but ρ̂ is not a free coordinate — it is a
    correlation, so it has to *fall* as the squared distance grows or the sweep
    would be testing an incoherent pair of features. This is the shape a real
    RBF kernel would produce; ``test_rho_hat_matches_the_kernel_correlation``
    is what checks the real thing.
    """
    return np.exp(-np.asarray(sq, dtype=float) / (2.0 * ell ** 2))


def _lineage_mask(d) -> np.ndarray:
    """All-lineage mask, shaped like ``d`` — for tests asserting the exemption."""
    return np.ones(np.shape(d), dtype=bool)


def _delta_unused(d) -> np.ndarray:
    """δ = 0, for grids where the weight under test never reads δ.

    ``weight_from_features`` requires δ from every caller for the same reason it
    requires ρ̂: omitted, it would default to zeros, and zeros is not a neutral
    value — δ = 0 hands every edge w = 1, which is the uniform arm. So the grid
    tests have to say which question they are asking. These ask about
    ``SigmoidWeight`` (which scores ``sq_dist``), an ablation baseline, or
    ``ExpProductWeight`` in ``spatial_mode="kernel"`` (which scores ρ̂) — none of
    which consults δ, so the value here is genuinely inert.
    """
    return np.zeros(np.shape(d), dtype=float)


def _delta_far(d) -> np.ndarray:
    """δ = 1 — the far corner of the box, the maximum the guard allows.

    For tests that need the L1 spatial term at full strength: at δ = 1 the
    weight is exactly ``exp(−β·d_topo)`` for every γ, which is the only δ at
    which an assertion about β alone is not also an assertion about γ.
    """
    return np.ones(np.shape(d), dtype=float)


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("w", ALL_WEIGHTS, ids=lambda w: type(w).__name__)
def test_satisfies_weight_function_protocol(w):
    assert isinstance(w, WeightFunction)


@pytest.mark.parametrize("w", ALL_WEIGHTS, ids=lambda w: type(w).__name__)
def test_returns_one_weight_per_edge_in_unit_interval(w):
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    out = w(edges, x_of(t, ids["b2"]), t, RHO_ZERO)
    assert isinstance(out, np.ndarray)
    assert out.shape == (len(edges),)
    assert np.all(out >= W_MIN) and np.all(out <= W_MAX)


def test_params_expose_named_hyperparameters():
    assert ExpProductWeight(beta=0.7, gamma=1.0).params == {
        "beta": 0.7, "gamma": 1.0, "anchor": "winner",
    }
    assert SigmoidWeight(eta_topo=1.0, eta_spatial=2.0, bias=3.0).params == {
        "eta_topo": 1.0, "eta_spatial": 2.0, "bias": 3.0, "anchor": "winner",
    }
    # Uniform ignores the spatial term entirely, so the anchor is not a fact
    # about it — reporting one would imply a choice that has no effect.
    assert UniformWeight().params == {}
    assert LineageOnlyWeight(eps=1e-4).params == {"eps": 1e-4, "anchor": "winner"}


@pytest.mark.parametrize("w", ALL_WEIGHTS, ids=lambda w: type(w).__name__)
def test_empty_log_returns_empty_array(w):
    """Round 0 has no comparisons yet; a weight function must not raise."""
    t, ids, _ = build_weight_tree()
    assert w([], x_of(t, ids["b2"]), t, RHO_ZERO).shape == (0,)


def test_rejects_bad_hyperparameters():
    with pytest.raises(ValueError):
        ExpProductWeight(beta=-1.0)
    with pytest.raises(ValueError):
        ExpProductWeight(gamma=-1.0)
    with pytest.raises(ValueError):
        LineageOnlyWeight(eps=0.0)
    with pytest.raises(ValueError):
        LineageOnlyWeight(eps=1.5)


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #

def test_edge_features_anchor_spatially_on_the_winner():
    """x_e is the winner's x — not the loser's, not the midpoint."""
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    _, sq, _ = edge_features(edges, x_of(t, ids["b2"]), t)

    e_fork = edges[0]  # winner b (0.4) beat loser c (0.6); x_B = 0.35
    assert sq[0] == pytest.approx((0.4 - 0.35) ** 2)
    assert sq[0] != pytest.approx((0.6 - 0.35) ** 2)   # not the loser
    assert sq[0] != pytest.approx((0.5 - 0.35) ** 2)   # not the midpoint
    assert t.node(e_fork.winner).x == (0.4,)


def test_edge_features_match_phase1_d_topo():
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    d, _, _ = edge_features(edges, x_of(t, ids["b2"]), t)
    # From active=b2: e_fork's winner b and e_b's winner b2 are both on the path
    # root->b2, so both are lineage -> 0. e_c has neither endpoint on it and sits
    # one fork away, across a -> 1.
    assert list(d) == [0.0, 0.0, 1.0]
    assert [t.d_topo(e) for e in edges] == [0, 0, 1]


def test_edge_features_multidimensional():
    t = Tree()
    r = t.add_node((0.5, 0.5), None)
    a = t.add_node((0.1, 0.2), r)
    b = t.add_node((0.4, 0.6), r)
    e = t.add_edge(a, b, round=1)
    _, sq, _ = edge_features([e], (0.0, 0.0), t)
    assert sq[0] == pytest.approx(0.1 ** 2 + 0.2 ** 2)


def _kernel(dim: int, lengthscale, outputscale: float = 3.7):
    """A ScaleKernel(Matern) with the hyperparameters pinned, like a frozen fit."""
    from baseline import _make_covar_module

    k = _make_covar_module(dim)
    k.base_kernel.lengthscale = torch.as_tensor(lengthscale, dtype=torch.float64)
    k.outputscale = torch.as_tensor(outputscale, dtype=torch.float64)
    return k


def test_rho_hat_matches_the_kernel_correlation():
    """ρ̂ is k(x_e, x_B) normalised by the two self-covariances, nothing else."""
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    x_B = x_of(t, ids["b2"])
    k = _kernel(1, [0.3])

    out = rho_hat(edges, x_B, t, k)
    xb = torch.tensor([list(x_B)], dtype=torch.float64)
    for i, e in enumerate(edges):
        xe = torch.tensor([list(t.node(e.winner).x)], dtype=torch.float64)
        with torch.no_grad():
            num = float(k(xe, xb).to_dense())
            den = float(torch.sqrt(k(xe, xe).to_dense() * k(xb, xb).to_dense()))
        assert out[i] == pytest.approx(num / den)


def test_rho_hat_is_invariant_to_the_outputscale():
    """The normalisation divides it out — which is the point.

    The outputscale rails to its bound in exactly the near-flat-likelihood
    rounds where the weights matter most, so a spatial term that moved with it
    would be least trustworthy precisely when it was most load-bearing.
    """
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    x_B = x_of(t, ids["b2"])
    small = rho_hat(edges, x_B, t, _kernel(1, [0.3], outputscale=0.2))
    large = rho_hat(edges, x_B, t, _kernel(1, [0.3], outputscale=9.0))
    np.testing.assert_allclose(small, large, rtol=1e-12, atol=0)


def test_rho_hat_is_ard_aware():
    """A short lengthscale on one axis discounts across it, not along it.

    The property no isotropic radius has, and the reason the spatial term is
    the kernel's rather than a parameter of ours.
    """
    t = Tree()
    r = t.add_node((0.5, 0.5), None)
    along = t.add_node((0.5, 0.9), r)      # far on the *long* axis
    across = t.add_node((0.9, 0.5), r)     # equally far on the *short* axis
    e_along = t.add_edge(along, r, round=0)
    e_across = t.add_edge(across, r, round=0)

    k = _kernel(2, [0.1, 2.0])             # tight in x0, loose in x1
    out = rho_hat([e_along, e_across], (0.5, 0.5), t, k)
    assert out[0] > out[1]


def test_rho_hat_falls_back_to_zero_without_a_model():
    """No kernel means no spatial evidence, so the full topological cost stands.

    Zero, not one: under the coupled form ρ̂ = 1 would zero the exponent and
    hand every edge w = 1, turning the weighting off instead of falling back to
    topology-only.
    """
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    x_B = x_of(t, ids["b2"])
    with pytest.raises(ValueError, match="lagged model"):
        rho_hat(edges, x_B, t, None)
    with pytest.raises(ValueError, match="spatial_mode='off'"):
        ExpProductWeight(beta=0.7, gamma=1.0, spatial_mode="kernel")(
            edges, x_B, t, None
        )

    # And the reason it raises: a zero correlation is a real configuration, and
    # it is byte-for-byte the topology-only arm. If omitting the model produced
    # it, the two runs would be indistinguishable in every downstream record.
    d, _, lin = edge_features(edges, x_B, t)
    zeroed = ExpProductWeight(beta=0.7, gamma=1.0, spatial_mode="kernel")(
        edges, x_B, t, RHO_ZERO
    )
    ablated = ExpProductWeight(beta=0.7, gamma=1.0, spatial_mode="off")(
        edges, x_B, t, _kernel(1, [0.3])
    )
    np.testing.assert_allclose(zeroed, np.where(lin, 1.0, np.exp(-0.7 * d)))
    np.testing.assert_array_equal(zeroed, ablated)


def test_rho_hat_on_an_empty_log_returns_an_empty_array():
    t, ids, _ = build_weight_tree()
    assert rho_hat([], x_of(t, ids["b2"]), t, _kernel(1, [0.3])).shape == (0,)


def test_a_correlated_foreign_edge_keeps_more_weight_than_an_uncorrelated_one():
    """End-to-end through __call__ with a real kernel: the composition's claim.

    Both edges are one fork away. The one the kernel says is close to the
    frontier pays almost nothing for that fork; the far one pays nearly the
    full exp(-beta). Under the product form both paid the fork in full and only
    then differed spatially.
    """
    t = Tree()
    r = t.add_node((0.5,), None)
    b = t.add_node((0.5,), r)
    b2 = t.add_node((0.5,), b)             # frontier
    near_w = t.add_node((0.52,), r)
    near_l = t.add_node((0.54,), r)
    far_w = t.add_node((0.05,), r)
    far_l = t.add_node((0.02,), r)
    e_near = t.add_edge(near_w, near_l, round=0)
    e_far = t.add_edge(far_w, far_l, round=0)
    t.set_active(b2)

    assert [t.d_topo(e) for e in (e_near, e_far)] == [1, 1], "same fork distance"
    out = ExpProductWeight(beta=2.0, gamma=1.0, spatial_mode="kernel")(
        [e_near, e_far], x_of(t, b2), t, _kernel(1, [0.3])
    )
    assert out[0] > 0.9
    assert out[1] < 0.5


def test_edge_features_dimension_mismatch_raises():
    t, ids, edges = build_weight_tree()
    with pytest.raises(ValueError, match="dimension"):
        edge_features(edges, (0.3, 0.3), t)   # 2-D x_B against a 1-D tree


# --------------------------------------------------------------------------- #
# 1. Monotonicity of SigmoidWeight, for arbitrary parameters
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("seed", range(25))
def test_sigmoid_non_increasing_in_d_topo(seed):
    """Fixed spatial distance, sweep d_topo. Holds for negative etas too — the
    softplus is what guarantees it, so the draw covers both signs."""
    rng = np.random.default_rng(seed)
    w = SigmoidWeight(
        eta_topo=rng.uniform(-5, 5),
        eta_spatial=rng.uniform(-5, 5),
        bias=rng.uniform(-5, 5),
    )
    d = np.arange(1.0, 13.0)          # foreign edges only: d_topo >= 1
    sq = np.full_like(d, rng.uniform(0.0, 1.0))
    out = w.weight_from_features(d, sq, _foreign_mask(d), np.zeros_like(d),
                                 _delta_unused(d))
    assert np.all(np.diff(out) <= 0.0)


@pytest.mark.parametrize("seed", range(25))
def test_sigmoid_non_increasing_in_spatial_distance(seed):
    """Fixed d_topo, sweep ‖x_e − x_B‖²."""
    rng = np.random.default_rng(seed)
    w = SigmoidWeight(
        eta_topo=rng.uniform(-5, 5),
        eta_spatial=rng.uniform(-5, 5),
        bias=rng.uniform(-5, 5),
    )
    sq = np.linspace(0.0, 2.0, 25)
    d = np.full_like(sq, float(rng.integers(1, 6)))
    out = w.weight_from_features(d, sq, _foreign_mask(d), np.zeros_like(d),
                                 _delta_unused(d))
    assert np.all(np.diff(out) <= 0.0)


def test_sigmoid_negative_etas_still_decay():
    """The sign constraint is doing real work: with raw (unconstrained) coefficients
    a negative eta would make w *increase* with distance."""
    w = SigmoidWeight(eta_topo=-4.0, eta_spatial=-4.0, bias=0.0)
    near = w.weight_from_features(np.array([1.0]), np.array([0.0]), np.array([False]),
                                  np.zeros(1), np.zeros(1))
    far = w.weight_from_features(np.array([8.0]), np.array([2.0]), np.array([False]),
                                 np.zeros(1), np.zeros(1))
    assert far[0] < near[0]


def test_sigmoid_bias_sets_the_ceiling_on_foreign_edges():
    """``bias`` still sets the ceiling, but the ceiling now applies to foreign
    edges. The lineage frontier is exempt and lands on exactly 1.0, so the
    nearest foreign edge (d_topo = 1, sq = 0) is where σ(·) < 1 is observable."""
    w = SigmoidWeight(eta_topo=1.0, eta_spatial=1.0, bias=2.0)
    nearest_foreign = w.weight_from_features(np.array([1.0]), np.array([0.0]),
                                             np.array([False]), np.zeros(1),
                                             np.zeros(1))
    z = 2.0 - np.logaddexp(0.0, 1.0)      # bias − softplus(eta_topo)
    assert nearest_foreign[0] == pytest.approx(1.0 / (1.0 + np.exp(-z)))
    assert nearest_foreign[0] < W_MAX  # sigmoid never actually reaches 1

    at_frontier = w.weight_from_features(np.array([0.0]), np.array([0.0]),
                                         np.array([True]), np.zeros(1),
                                         np.zeros(1))
    assert at_frontier[0] == W_MAX     # exempt, so exactly 1 rather than σ(bias)


# --------------------------------------------------------------------------- #
# 2. The active-lineage edge at x_B is the maximum-weight edge
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("w", ALL_WEIGHTS, ids=lambda w: type(w).__name__)
def test_frontier_edge_has_maximum_weight(w):
    """Sitting at b2, the edge b2 ≻ b3 has d_topo = 0 and x_e = x_B: it is the
    single most relevant fact in the log, and no edge may outrank it."""
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    out = w(edges, x_of(t, ids["b2"]), t, RHO_ZERO)

    d, sq, lin = edge_features(edges, x_of(t, ids["b2"]), t)
    frontier = 1                       # index of e_b = (b2 ≻ b3)
    assert d[frontier] == 0.0 and sq[frontier] == 0.0
    assert out[frontier] == out.max()


@pytest.mark.parametrize("w", GRADED_WEIGHTS, ids=lambda w: type(w).__name__)
def test_frontier_edge_is_strictly_heaviest_among_foreign_for_graded_weights(w):
    """The graded weights must separate the frontier from every *foreign* edge.

    They no longer break ties *within* the lineage, and that is the point of the
    exemption: lineage edges are all pinned to 1.0 by design, so the old
    "strictly greater than every other edge" claim would now be asserting that
    the run still discounts its own history. Narrowed to the comparison the
    weighting is actually for, plus an explicit check that the lineage ties.

    Split on the lineage mask rather than on ``d_topo > 0``. On this fixture the
    two happen to agree, but they are different questions, and asserting the one
    the exemption actually keys on is what makes this a guard rather than a
    coincidence.
    """
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    out = w(edges, x_of(t, ids["b2"]), t, RHO_ZERO)
    d, _, lin = edge_features(edges, x_of(t, ids["b2"]), t)
    frontier = 1
    assert d[frontier] == 0 and lin[frontier]
    assert out[frontier] == W_MAX
    assert np.all(out[~lin] < out[frontier])
    assert np.all(out[lin] == W_MAX)


# --------------------------------------------------------------------------- #
# 3. ExpProductWeight and SigmoidWeight agree qualitatively
# --------------------------------------------------------------------------- #

def _shared_grid():
    """A foreign feature grid: ``d_topo`` starts at 1, since 0 means lineage."""
    d = np.arange(1.0, 5.0)
    sq = np.linspace(0.0, 0.5, 7)
    dd, ss = np.meshgrid(d, sq, indexing="ij")
    return dd.ravel(), ss.ravel()


@pytest.mark.parametrize("seed", range(10))
def test_both_weights_decay_in_agreement_on_shared_grid(seed):
    """Whenever one grid point is at least as far away as another in *both*
    distances, both weight functions must rank them the same way. Parameters are
    drawn independently, so this is agreement of shape, not of scale."""
    rng = np.random.default_rng(seed)
    exp_w = ExpProductWeight(
        beta=rng.uniform(0.1, 2.0), gamma=rng.uniform(0.5, 2.0),
        spatial_mode="kernel",
    )
    sig_w = SigmoidWeight(
        eta_topo=rng.uniform(-3, 3),
        eta_spatial=rng.uniform(-3, 3),
        bias=rng.uniform(-3, 3),
    )
    d, sq = _shared_grid()
    w_exp = exp_w.weight_from_features(d, sq, _foreign_mask(d), _rho_from_sq(sq),
                                       _delta_unused(d))
    w_sig = sig_w.weight_from_features(d, sq, _foreign_mask(d), np.zeros_like(d),
                                       _delta_unused(d))

    dominates = (d[:, None] >= d[None, :]) & (sq[:, None] >= sq[None, :])
    for w in (w_exp, w_sig):
        # w[i] <= w[j] wherever point i is weakly further out than point j.
        w_i, w_j = np.broadcast_arrays(w[:, None], w[None, :])
        assert np.all(w_i[dominates] <= w_j[dominates] + 1e-12)

    # Both genuinely decay, rather than trivially satisfying the above by being flat.
    assert w_exp[-1] < w_exp[0]
    assert w_sig[-1] < w_sig[0]


def test_the_two_weights_no_longer_share_a_ranking_under_any_matched_params():
    """The coupled form broke an equivalence the product form had, on purpose.

    Under ``w = exp(−β·d)·exp(−sq/2ℓ²)`` the log-weight was *linear* in
    (d_topo, sq_dist), exactly like the sigmoid's pre-activation, so matched
    coefficients made the two order every edge identically. ``exp(−β·d·(1−ρ̂^γ))``
    multiplies the two features together, and no linear score can reproduce an
    interaction term: the topological cost of an edge now depends on its
    correlation and vice versa.

    Asserted rather than deleted because the old test read as a statement about
    "the geometry", and it is the geometry that changed. A reader coming back to
    the removed assertion should find out why it cannot be restored.
    """
    beta, gamma = 0.7, 1.0
    exp_w = ExpProductWeight(beta=beta, gamma=gamma, spatial_mode="kernel")
    d, sq = _shared_grid()
    rho = _rho_from_sq(sq)
    w_exp = exp_w.weight_from_features(d, sq, _foreign_mask(d), rho,
                                       _delta_unused(d))

    # The interaction, stated directly: how much a fork costs depends on rho.
    # For a linear-in-features score this ratio would be constant in sq.
    lo, hi = rho.argmin(), rho.argmax()
    at_d1 = exp_w.weight_from_features(
        np.ones(2), sq[[lo, hi]], _foreign_mask(np.ones(2)), rho[[lo, hi]],
        _delta_unused(np.ones(2))
    )
    at_d2 = exp_w.weight_from_features(
        np.full(2, 2.0), sq[[lo, hi]], _foreign_mask(np.ones(2)), rho[[lo, hi]],
        _delta_unused(np.ones(2))
    )
    ratio_uncorrelated = at_d2[0] / at_d1[0]
    ratio_correlated = at_d2[1] / at_d1[1]
    assert ratio_correlated > ratio_uncorrelated + 1e-6

    # No sigmoid parameterisation can match that ordering everywhere. Sweep a
    # wide net rather than asserting against one unlucky draw.
    rng = np.random.default_rng(0)
    for _ in range(200):
        sig_w = SigmoidWeight(
            eta_topo=rng.uniform(-6, 6),
            eta_spatial=rng.uniform(-6, 6),
            bias=rng.uniform(-6, 6),
        )
        w_sig = sig_w.weight_from_features(d, sq, _foreign_mask(d), np.zeros_like(d),
                                           _delta_unused(d))
        if np.array_equal(np.argsort(w_exp), np.argsort(w_sig)):
            raise AssertionError("a linear score reproduced the coupled ranking")


# --------------------------------------------------------------------------- #
# 4. Weights recompute when the active pointer moves (backtracking)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("w", GRADED_WEIGHTS, ids=lambda w: type(w).__name__)
def test_backtracking_reweights_the_foreign_edge(w):
    """The Phase 1 property, now in weight space. From b2 the c-branch edge is
    foreign (d_topo = 1, far in x). Backtrack onto c2 and that same edge — never
    deleted, never relabelled — becomes the frontier edge and gains weight, while
    the b-branch edge loses it."""
    t, ids, edges = build_weight_tree()
    e_b, e_c = 1, 2

    t.set_active(ids["b2"])
    before = w(edges, x_of(t, ids["b2"]), t, RHO_ZERO)

    t.set_active(ids["c2"])
    after = w(edges, x_of(t, ids["c2"]), t, RHO_ZERO)

    assert after[e_c] > before[e_c]   # foreign edge promoted
    assert after[e_b] < before[e_b]   # previously-local edge demoted
    assert after[e_c] == after.max()


def test_backtracking_mutates_neither_nodes_nor_edges():
    """Reweighting is pointer-only: invariants I1 and I2 survive it."""
    t, ids, edges = build_weight_tree()
    w = ExpProductWeight()

    nodes_before = {k: t.node(k) for k in t.nodes}
    edges_before = t.edges

    t.set_active(ids["b2"])
    w(edges, x_of(t, ids["b2"]), t, RHO_ZERO)
    t.set_active(ids["c2"])
    w(edges, x_of(t, ids["c2"]), t, RHO_ZERO)

    assert {k: t.node(k) for k in t.nodes} == nodes_before
    assert t.edges == edges_before


def test_rejected_node_edge_regains_full_weight_when_activated():
    """c lost to b at fork a. Backtracking onto c does not erase that losing edge;
    it restores the edge to full topological weight (d_topo = 0), which is the
    'climb out of a known-deficient point' prior."""
    t, ids, edges = build_weight_tree()
    losing = edges[0]                    # b ≻ c, anchored at a
    w = ExpProductWeight(beta=0.7, gamma=1.0)

    t.set_active(ids["c"])
    assert t.d_topo(losing) == 0
    out = w([losing], x_of(t, ids["c"]), t, RHO_ZERO)
    # "Full weight" now means full: d_topo == 0 is exempt from the spatial term,
    # so the edge returns to exactly 1.0. It used to come back at
    # exp(−0.2²/(2·0.25²)) ≈ 0.726 — attenuated for the 0.2 between b and c —
    # which contradicted this test's own name and the prior it describes: an
    # edge you have just backtracked onto is maximally relevant, and the
    # kernel, not the weight, is what should account for the distance.
    assert out[0] == W_MAX
    assert losing in t.edges


def test_weights_are_recomputed_not_cached():
    t, ids, edges = build_weight_tree()
    w = SigmoidWeight(eta_topo=0.5, eta_spatial=1.0, bias=2.0)
    t.set_active(ids["b2"])
    first = w(edges, x_of(t, ids["b2"]), t, RHO_ZERO)
    t.set_active(ids["c2"])
    second = w(edges, x_of(t, ids["c2"]), t, RHO_ZERO)
    t.set_active(ids["b2"])
    third = w(edges, x_of(t, ids["b2"]), t, RHO_ZERO)

    assert not np.allclose(first, second)
    assert np.allclose(first, third)   # returning to b2 restores the weights exactly


# --------------------------------------------------------------------------- #
# Ablation baselines
# --------------------------------------------------------------------------- #

def test_uniform_weight_is_all_ones():
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    assert np.array_equal(
        UniformWeight()(edges, x_of(t, ids["b2"]), t, RHO_ZERO), np.ones(len(edges))
    )


def test_lineage_only_collapses_foreign_edges_to_eps():
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])                       # d_topo = [0, 0, 1]
    out = LineageOnlyWeight(eps=1e-4)(edges, x_of(t, ids["b2"]), t, RHO_ZERO)
    # Only e_c crosses fork a (d_topo>0) and collapses to eps; the fork-anchored
    # and lineage edges stay at 1.
    assert np.array_equal(out, np.array([1.0, 1.0, 1e-4]))


def test_lineage_only_ignores_spatial_distance():
    """Two edges at the same d_topo but very different x get the same weight."""
    w = LineageOnlyWeight()
    out = w.weight_from_features(np.array([0.0, 0.0]), np.array([0.0, 5.0]),
                                 np.array([True, True]), np.zeros(2), np.zeros(2))
    assert out[0] == out[1] == 1.0


def test_lineage_only_default_eps_is_the_clamp_floor():
    out = LineageOnlyWeight().weight_from_features(np.array([1.0]), np.array([0.0]),
                                                   np.array([False]), np.zeros(1),
                                                   np.zeros(1))
    assert out[0] == W_MIN


# --------------------------------------------------------------------------- #
# Clamping — what makes σ_e = σ_base / w safe
# --------------------------------------------------------------------------- #

def test_exp_product_reaches_exactly_one_at_the_frontier():
    """d_topo == 0 gives exactly 1 from the algebra, before the exemption runs.

    Checked with ``lineage_exempt=False`` so the ``np.where`` cannot be what
    produces the 1: under the coupled form the exponent is zero whatever ρ̂ is,
    which is the whole reason the exemption stopped needing to be a special case.
    """
    w = dataclasses.replace(ExpProductWeight(beta=0.7), lineage_exempt=False)
    out = w.weight_from_features(
        np.array([0.0]), np.array([0.0]), np.array([True]), np.array([0.0]),
        _delta_far(np.array([0.0])),
    )
    assert out[0] == 1.0


def test_clamp_floors_underflowing_weights_at_w_min():
    """Without the clamp this underflows to 0.0 and σ_base / w divides by zero."""
    w = ExpProductWeight(beta=500.0, gamma=1.0)
    d = np.array([100.0])
    out = w.weight_from_features(d, np.array([1.0]), np.array([False]),
                                 np.zeros(1), _delta_far(d))
    assert out[0] == W_MIN
    assert np.isfinite(1.0 / out[0])


def test_sigmoid_clamp_floors_saturated_weights():
    w = SigmoidWeight(eta_topo=5.0, eta_spatial=5.0, bias=-50.0)
    out = w.weight_from_features(np.array([100.0]), np.array([10.0]), np.array([False]),
                                 np.zeros(1), np.zeros(1))
    assert out[0] == W_MIN


@pytest.mark.parametrize("w", ALL_WEIGHTS, ids=lambda w: type(w).__name__)
def test_weights_never_vanish_on_extreme_features(w):
    out = w.weight_from_features(
        np.array([1.0, 50.0, 1e3]), np.array([0.0, 10.0, 1e3]),
        np.array([False, False, False]), np.zeros(3), np.ones(3)
    )
    assert np.all(out >= W_MIN)
    assert np.all(np.isfinite(1.0 / out))


# --------------------------------------------------------------------------- #
# Sweeping parameters
# --------------------------------------------------------------------------- #

def test_params_are_swept_with_dataclasses_replace():
    """Weights are frozen, so a sweep replaces rather than assigns."""
    w = ExpProductWeight(beta=0.7, gamma=1.0)
    w2 = dataclasses.replace(w, beta=2.0)
    assert w2.params == {"beta": 2.0, "gamma": 1.0, "anchor": "winner"}
    assert w.params["beta"] == 0.7          # original untouched

    with pytest.raises(dataclasses.FrozenInstanceError):
        w.beta = 2.0


def test_larger_beta_decays_topological_distance_faster():
    d, sq = np.array([2.0]), np.array([0.0])
    # δ = 1 (the far corner): the only δ at which this is a statement about β
    # alone, since ``1 ** γ = 1`` whatever γ is.
    slow = ExpProductWeight(beta=0.5).weight_from_features(
        d, sq, _foreign_mask(d), np.zeros_like(d), _delta_far(d))
    fast = ExpProductWeight(beta=3.0).weight_from_features(
        d, sq, _foreign_mask(d), np.zeros_like(d), _delta_far(d))
    assert fast[0] < slow[0]


def test_larger_gamma_leans_harder_on_the_kernel():
    """γ sits on the dissimilarity, so a *moderately* correlated edge is trusted
    MORE as γ grows: (1 − ρ̂)^γ shrinks, and with it the fork's cost.

    This is the reverse of the earlier ``(1 − ρ̂^γ)`` form, where raising γ
    deepened the penalty. The direction is the whole content of the test — a γ
    tuned under the old form means something different now.

    d_topo = 1, not 0: γ shapes foreign edges only. On a d_topo == 0 row the
    exponent is zero for every γ and the comparison would be vacuous.
    """
    d, sq = np.array([1.0]), np.array([0.09])
    rho = np.array([0.6])
    soft = ExpProductWeight(gamma=0.5, spatial_mode="kernel").weight_from_features(
        d, sq, _foreign_mask(d), rho, _delta_unused(d))
    sharp = ExpProductWeight(gamma=4.0, spatial_mode="kernel").weight_from_features(
        d, sq, _foreign_mask(d), rho, _delta_unused(d))
    assert sharp[0] > soft[0]


def test_gamma_zero_is_the_spatial_ablation():
    """γ = 0 makes (1 − ρ̂)^γ = 1 for every edge, so the kernel drops out and the
    full topological decay stands: w = exp(−β·d_topo).

    Independence from ρ̂ is the point, and it is asserted at both ends — an edge
    the kernel calls identical (ρ̂ = 1, where ``0 ** 0`` must evaluate to 1) and
    one it calls unrelated (ρ̂ = 0) come back with the same weight.

    Under the earlier ``(1 − ρ̂^γ)`` form this corner returned w = 1 (the uniform
    arm) instead. The "weighting does not help here" corner is now reached by
    β = 0, not by γ = 0.
    """
    d, sq = np.array([3.0, 3.0]), np.array([0.0, 9.0])
    rho = np.array([1.0, 0.0])
    out = ExpProductWeight(beta=2.0, gamma=0.0, spatial_mode="kernel").weight_from_features(
        d, sq, _foreign_mask(d), rho, _delta_unused(d)
    )
    assert out == pytest.approx(np.exp(-2.0 * d), abs=1e-12)


def test_rho_zero_charges_the_full_topological_decay():
    """The other end: an uncorrelated edge pays exactly exp(−β·d_topo)."""
    d, sq = np.array([1.0, 2.0, 3.0]), np.zeros(3)
    out = ExpProductWeight(beta=0.7, gamma=1.0, spatial_mode="kernel").weight_from_features(
        d, sq, _foreign_mask(d), np.zeros(3), _delta_unused(d)
    )
    np.testing.assert_allclose(out, np.exp(-0.7 * d), rtol=0, atol=1e-15)


# --------------------------------------------------------------------------- #
# The lineage exemption
#
# Regression guard for a bug that ran unnoticed through a full sweep: the
# spatial term was applied to active-lineage edges, so a run silenced its own
# history whenever the active pointer moved away from where earlier rounds had
# been. It was invisible because every diagnostic column summarised the foreign
# subset only.
# --------------------------------------------------------------------------- #

def build_chain_tree(xs):
    """A pure chain — no genuine forks, so every edge has ``d_topo == 0``.

    One round per entry in ``xs``: three candidates under the current active
    node, the one at ``xs[i]`` wins, the two losers stay leaves. Losers being
    leaves is what keeps the parent from becoming a branch point, which is
    exactly the warmup regime the sweep log showed (``n_foreign == 0`` for
    every round) — and where the bug did its damage.
    """
    t = Tree()
    root = t.add_node((xs[0],), None)
    t.set_active(root)
    for r, x in enumerate(xs[1:]):
        parent = t.active
        win = t.add_node((x,), parent)
        lose_a = t.add_node((x + 0.01,), parent)
        lose_b = t.add_node((x - 0.01,), parent)
        t.record_selection(win, [lose_a, lose_b], round=r)
        t.set_active(win)
    return t


# A chain that marches clear across the domain, so the final active node is far
# from most of the winners behind it — the geometry that triggered the bug.
_CHAIN_XS = [0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90]


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 3.0])
@pytest.mark.parametrize("gamma", [0.01, 0.5, 1.0, 5.0])
def test_pure_chain_keeps_every_edge_fully_weighted(beta, gamma):
    """No branching means no foreign edges means nothing to discount.

    Sweeps γ up to 5 — hard enough that ρ̂^γ collapses to ~0 across the 0.85 the
    chain spans — because a spatial term that strong is precisely what the old
    behaviour turned into ``w ≈ 0`` on the run's own comparisons.
    """
    t = build_chain_tree(_CHAIN_XS)
    edges = t.edges
    assert all(t.d_topo(e) == 0 for e in edges), "fixture must be fork-free"

    w = ExpProductWeight(beta=beta, gamma=gamma)(
        edges, x_of(t, t.active), t, RHO_ZERO
    )
    assert np.all(w == 1.0)
    assert float(np.median(sigma_from_weights(w))) == 1.0


@pytest.mark.parametrize("w", GRADED_WEIGHTS, ids=lambda w: type(w).__name__)
def test_pure_chain_is_unweighted_for_both_graded_weights(w):
    """Whatever the parameterisation, a fork-free log must be left alone."""
    t = build_chain_tree(_CHAIN_XS)
    out = w(t.edges, x_of(t, t.active), t, RHO_ZERO)
    assert np.all(out == 1.0)
    assert float(np.median(sigma_from_weights(out))) == 1.0


@pytest.mark.parametrize("w", GRADED_WEIGHTS, ids=lambda w: type(w).__name__)
def test_lineage_edge_is_exempt_from_arbitrarily_large_spatial_distance(w):
    """d_topo == 0 pins w to exactly 1 no matter how far the edge sits.

    The kernel's Matérn lengthscale already discounts distant information; the
    weight's job is trust, not smoothness, and applying both double-discounts.
    """
    d = np.zeros(5)
    sq = np.array([0.0, 0.09, 0.3025, 10.0, 1e6])
    # δ at the far corner alongside the unbounded ``sq``: the exemption has to
    # hold at the maximum of *both* spatial terms, since the two graded weights
    # read different ones.
    assert np.all(w.weight_from_features(d, sq, _lineage_mask(d), np.zeros_like(d),
                                         _delta_far(d)) == 1.0)


def test_foreign_edge_weights_match_the_coupled_closed_form():
    """The exemption must not perturb a single d_topo > 0 value.

    Hard-coded against the formula, so this fails if the foreign branch is ever
    accidentally rescaled along with the lineage one.
    """
    beta, gamma = 0.7, 1.0
    d = np.array([1.0, 1.0, 2.0, 3.0])
    sq = np.array([0.0, 0.09, 0.09, 0.5])
    rho = np.array([1.0, 0.6, 0.6, 0.1])
    out = ExpProductWeight(beta=beta, gamma=gamma, spatial_mode="kernel").weight_from_features(
        d, sq, _foreign_mask(d), rho, _delta_unused(d))
    expected = np.exp(-beta * d * (1.0 - rho ** gamma))
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-15)
    # Same numbers, written out, independent of the expression above. The first
    # is exactly 1: a foreign edge the kernel calls perfectly correlated with
    # the frontier pays nothing for its fork, which the product form never
    # allowed.
    np.testing.assert_allclose(
        out,
        [1.0, 0.755783741456, 0.571209063848, 0.151071808836],
        rtol=1e-9,
    )


def test_foreign_edge_weights_unchanged_on_the_fork_fixture():
    """End-to-end through __call__: on the branching tree the one foreign edge
    keeps exactly the weight it had before the exemption existed."""
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    out = ExpProductWeight(beta=0.7, gamma=1.0, spatial_mode="kernel")(
        edges, x_of(t, ids["b2"]), t, RHO_ZERO)
    d, sq, lin = edge_features(edges, x_of(t, ids["b2"]), t)
    foreign = ~lin
    assert foreign.sum() == 1
    # ρ̂ pinned to 0, so the edge pays the full decay.
    expected = np.exp(-0.7 * d[foreign])
    np.testing.assert_allclose(out[foreign], expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(out[lin], 1.0, rtol=0, atol=0)


def test_lineage_exempt_false_still_silences_lineage_for_the_sigmoid():
    """The ablation arm. Old semantics stay reachable per-instance, so the
    exemption's effect on regret can be measured rather than assumed.

    ``SigmoidWeight`` scores the two features additively, so switching the
    exemption off still attenuates a lineage edge purely for being far away —
    that is the silencing the ablation exists to measure.
    """
    kwargs = dict(eta_topo=0.5, eta_spatial=1.0, bias=2.0)
    d = np.array([0.0, 0.0])
    sq = np.array([0.0, 0.3025])          # 0.55² — the SFR basin separation

    assert np.all(
        SigmoidWeight(**kwargs).weight_from_features(
            d, sq, _lineage_mask(d), np.zeros_like(d), _delta_unused(d)) == 1.0
    )
    old = SigmoidWeight(**kwargs, lineage_exempt=False).weight_from_features(
        d, sq, _lineage_mask(d), np.zeros_like(d), _delta_unused(d)
    )
    assert old[1] < old[0]


def test_lineage_exempt_is_a_no_op_for_the_coupled_weight():
    """``lineage_exempt=False`` cannot restore the old silencing for ExpProductWeight.

    Under the product form the flag mattered: a lineage edge far from x_B was
    multiplied by its spatial term and lost most of its weight. Under
    ``exp(−β·d·(1−ρ̂^γ))`` a lineage edge has d_topo = 0, so the exponent is zero
    before the exemption is consulted at all. The ablation arm for *this* weight
    has to be built by ablating the metric, not the flag — recorded here so the
    next person to construct that arm does not get a silently identical run.
    """
    d = np.zeros(2)
    sq = np.array([0.0, 0.3025])
    rho = np.array([1.0, 0.0])            # the far edge is uncorrelated
    exempt = ExpProductWeight(beta=0.7, gamma=1.0)
    ablate = dataclasses.replace(exempt, lineage_exempt=False)

    a = exempt.weight_from_features(d, sq, _lineage_mask(d), rho, _delta_far(d))
    b = ablate.weight_from_features(d, sq, _lineage_mask(d), rho, _delta_far(d))
    np.testing.assert_array_equal(a, b)
    assert np.all(b == 1.0)


# --------------------------------------------------------------------------- #
# The metric and the predicate are one thing
#
# d_topo == 0 iff is_lineage_edge, by construction. The states below are the
# ones where the *old* branch-point-to-branch-point metric disagreed with the
# predicate, and they are now the states that pin them together.
# --------------------------------------------------------------------------- #

def build_resume_tree():
    """A backtrack: the run explores under n, wanders off, then resumes n.

        root ── n ┬─ o_w ┬─ g_w ┬─ far ── f2        <- explored, then abandoned
                  │      │      └─ far_l
                  │      └─ g_l
                  ├─ o_l
                  └─ (c added on resume)

    Returns ``(tree, ids, subtree_edges)`` where ``subtree_edges`` are the two
    edges of n's *prior* exploration: one anchored at n itself, one anchored
    strictly below it at o_w. The distinction matters — see the test.
    """
    t = Tree()
    root = t.add_node((0.10,), None)
    n = t.add_node((0.20,), root)

    o_w = t.add_node((0.22,), n)
    o_l = t.add_node((0.24,), n)
    e_at_n = t.add_edge(o_w, o_l, round=0)      # anchored AT n
    t.set_active(o_w)

    g_w = t.add_node((0.23,), o_w)
    g_l = t.add_node((0.26,), o_w)
    e_below_n = t.add_edge(g_w, g_l, round=1)   # anchored BELOW n, at o_w
    t.set_active(g_w)

    # Wander off to a far branch and keep going, so n's subtree is genuinely
    # abandoned rather than merely stale.
    far = t.add_node((0.80,), g_w)
    far_l = t.add_node((0.84,), g_w)
    t.add_edge(far, far_l, round=2)
    t.set_active(far)
    f2 = t.add_node((0.82,), far)
    f2_l = t.add_node((0.86,), far)
    t.add_edge(f2, f2_l, round=3)
    t.set_active(f2)

    ids = dict(root=root, n=n, o_w=o_w, g_w=g_w, far=far, f2=f2)
    return t, ids, [e_at_n, e_below_n]


def _resume_and_add_child(t, ids, round_num):
    """Resume n, then run one round under it. Returns the new child id."""
    t.set_active(ids["n"])
    c = t.add_node((0.19,), ids["n"])
    c_l1 = t.add_node((0.17,), ids["n"])
    c_l2 = t.add_node((0.21,), ids["n"])
    t.record_selection(c, [c_l1, c_l2], round=round_num)
    t.set_active(c)
    return c


def test_resumed_node_is_not_a_branch_point_until_its_child_is_explored():
    """The fact the whole behaviour hinges on, asserted directly.

    ``is_branch_point`` needs two children that are each *themselves* explored
    (each having at least one child). In the jump round the new child ``c`` is
    still childless, so ``n`` has exactly one explored child and is not a fork.
    The fork materialises one round later, when ``c`` gets children of its own.

    If the tree's bookkeeping ever changes this, the weighting silently changes
    with it — so this fails loudly rather than as a shifted weight somewhere.
    """
    t, ids, _ = build_resume_tree()
    n = ids["n"]

    c = _resume_and_add_child(t, ids, round_num=4)
    assert t.is_branch_point(n) is False, "jump round: c is still childless"

    d1 = t.add_node((0.185,), c)
    d_l = t.add_node((0.195,), c)
    t.record_selection(d1, [d_l], round=5)
    t.set_active(d1)
    assert t.is_branch_point(n) is True, "next round: c is now explored"


def test_abandoned_subtree_is_foreign():
    """The metric defect, closed. The jump round is where it used to open.

    One round after resuming n, n's prior subtree is a branch the run walked
    away from. ``is_branch_point`` does not recognise n as a fork yet — the new
    child c is still childless — and the old metric, which counted branch points
    interior to the path, therefore read 0 for the whole abandoned subtree and
    handed it the weight reserved for the run's own history.

    ``d_topo`` no longer asks whether a fork has *matured*; it asks how many
    times you must choose among siblings to get from the active path down to the
    edge. That is 1 from the moment the pointer moves, so the leak has no round
    in which to happen.
    """
    t, ids, subtree = build_resume_tree()
    _resume_and_add_child(t, ids, round_num=4)

    assert t.is_branch_point(ids["n"]) is False, "the state that used to leak"
    assert [t.d_topo(e) for e in subtree] == [1, 1]
    assert [t.is_lineage_edge(e) for e in subtree] == [False, False]


def test_abandoned_subtree_weight_is_time_invariant():
    """The abandoned subtree's weight must not drift as the new branch grows.

    Under the old metric it did: n became a branch point once c had a child, and
    the subtree's d_topo stepped 0 -> 1 a round after the backtrack, so the same
    permanent fact was worth two different amounts on two consecutive rounds for
    no reason the tree could point at. x_B is pinned across the rounds so that
    the only thing that could move the weight is the topology.
    """
    t, ids, subtree = build_resume_tree()
    w = ExpProductWeight(beta=0.7, gamma=1.0)
    c = _resume_and_add_child(t, ids, round_num=4)
    x_B = x_of(t, c)                      # pinned: the frontier of the jump round

    trace = [w(subtree, x_B, t, RHO_ZERO)]
    parent = c
    for r in range(5, 8):
        win = t.add_node((0.19 - 0.002 * r,), parent)
        lose = t.add_node((0.19 + 0.002 * r,), parent)
        t.record_selection(win, [lose], round=r)
        t.set_active(win)
        parent = win
        trace.append(w(subtree, x_B, t, RHO_ZERO))

    assert t.is_branch_point(ids["n"]) is True, "n has matured into a fork"
    for later in trace[1:]:
        np.testing.assert_array_equal(later, trace[0])
    assert np.all(trace[0] < W_MAX), "still foreign, so still discounted"


def test_promoted_rejected_edge_is_lineage():
    """Backtrack onto a rejected node and the edge that rejected it is own history.

    ``S ≻ R`` has only its *loser* on the path root->R, because R is the
    frontier itself. A winner-only membership test would call it foreign and
    discount the one comparison that says why the run is standing here — the
    "climb out of a known-deficient point" prior.
    """
    t = Tree()
    root = t.add_node((0.5,), None)
    r_node = t.add_node((0.3,), root)
    s_node = t.add_node((0.7,), root)
    e = t.add_edge(s_node, r_node, round=0)      # S beats R
    t.set_active(s_node)
    assert t.is_lineage_edge(e) is True and t.d_topo(e) == 0   # winner side

    t.set_active(r_node)                          # backtrack onto the rejected node
    assert t.is_lineage_edge(e) is True, "loser side must count"
    assert t.d_topo(e) == 0
    out = ExpProductWeight(beta=0.7, gamma=1.0)([e], x_of(t, r_node), t, RHO_ZERO)
    assert out[0] == 1.0


def test_sibling_pair_off_path():
    """A comparison between two siblings the run never stood on is foreign.

    ``S ≻ T`` anchors at their shared parent, which *is* on the path root->R.
    The old anchor-based predicate read that as own history. Neither design was
    ever on the active branch, so it is news from a branch the run did not take,
    and it is one fork away.
    """
    t = Tree()
    root = t.add_node((0.5,), None)
    r_node = t.add_node((0.3,), root)
    s_node = t.add_node((0.7,), root)
    t_node = t.add_node((0.9,), root)
    e = t.add_edge(s_node, t_node, round=0)
    t.set_active(r_node)

    assert t.lca(e.winner, e.loser) in t.ancestors(r_node), "anchor is on the path"
    assert t.is_lineage_edge(e) is False
    assert t.d_topo(e) == 1


@pytest.mark.parametrize("seed", range(50))
def test_metric_predicate_agreement(seed):
    """``d_topo(e) == 0`` iff ``is_lineage_edge(e)``, over random trees.

    The property the whole design rests on, checked against arbitrary shapes and
    arbitrary active pointers rather than the handful of states anyone thought
    to build a fixture for.
    """
    rng = np.random.default_rng(seed)
    t = Tree()
    ids = [t.add_node((float(rng.random()),), None)]
    edges = []
    for _ in range(int(rng.integers(4, 25))):
        parent = int(rng.choice(ids))
        child = t.add_node((float(rng.random()),), parent)
        ids.append(child)
        if len(ids) > 2 and rng.random() < 0.6:
            other = int(rng.choice([i for i in ids if i != child]))
            edges.append(t.add_edge(child, other, round=len(edges)))

    for active in ids:
        t.set_active(active)
        for e in edges:
            assert (t.d_topo(e) == 0) == t.is_lineage_edge(e), (
                f"active={active} edge=({e.winner},{e.loser})"
            )
        # And the guard that stops the two from being computed independently.
        if edges:
            ExpProductWeight()(edges, x_of(t, active), t, RHO_ZERO)


@pytest.mark.parametrize("w", GRADED_WEIGHTS, ids=lambda w: type(w).__name__)
def test_resume_weights_across_the_jump_round_and_the_round_after(w):
    """The two-state trace, on the metric that ships.

    Both of n's prior edges are foreign from the jump round on. The edge
    anchored *at* n is no exception: its two designs are siblings of the resumed
    branch, so neither was ever on root->B. Under the old anchor-based predicate
    it counted as own history and kept full weight, which is the second half of
    the same defect.
    """
    t, ids, subtree = build_resume_tree()
    x = lambda: x_of(t, t.active)

    c = _resume_and_add_child(t, ids, round_num=4)
    jump = w(subtree, x(), t, RHO_ZERO)
    assert t.is_branch_point(ids["n"]) is False
    assert np.all(jump < W_MAX)                # both foreign on the jump round

    d1 = t.add_node((0.185,), c)
    d_l = t.add_node((0.195,), c)
    t.record_selection(d1, [d_l], round=5)
    t.set_active(d1)
    after = w(subtree, x(), t, RHO_ZERO)
    assert t.is_branch_point(ids["n"]) is True
    assert np.all(after < W_MAX)               # and still foreign afterwards


def test_resume_weights_match_the_closed_form_exactly():
    """Same trace, pinned numerically for ExpProductWeight.

    Both rounds charge exactly one fork, and with no model behind the call ρ̂ is
    0, so both land on exp(-beta). The old formula gave two different numbers
    here — spatial-only on the jump round, exp(-beta) on top afterwards — and
    that difference was the drift, not a signal.
    """
    beta = 0.7
    w = ExpProductWeight(beta=beta, gamma=1.0, spatial_mode="kernel")
    t, ids, subtree = build_resume_tree()

    c = _resume_and_add_child(t, ids, round_num=4)
    jump = w(subtree, x_of(t, t.active), t, RHO_ZERO)
    np.testing.assert_allclose(jump, np.exp(-beta), rtol=0, atol=1e-15)

    d1 = t.add_node((0.185,), c)
    d_l = t.add_node((0.195,), c)
    t.record_selection(d1, [d_l], round=5)
    t.set_active(d1)
    after = w(subtree, x_of(t, t.active), t, RHO_ZERO)
    np.testing.assert_allclose(after, np.exp(-beta), rtol=0, atol=1e-15)


def test_pure_chain_is_unaffected_by_the_direction_predicate():
    """The predicate must be a no-op where there is no branching to reason about.

    On a chain every winner is on the root->active path, so every edge is
    lineage, ``d_topo == 0`` everywhere, and the chain arm's weights are
    bit-for-bit what they were.
    """
    t = build_chain_tree(_CHAIN_XS)
    edges = t.edges
    _, _, lin = edge_features(edges, x_of(t, t.active), t)
    assert np.all(lin), "chain: every winner is on the active path"
    assert all(t.d_topo(e) == 0 for e in edges)
    assert np.all(ExpProductWeight()(edges, x_of(t, t.active), t, RHO_ZERO) == 1.0)


def test_lineage_exempt_defaults_to_on_and_is_not_a_swept_hyperparameter():
    """It selects a mode; ``params`` feeds optimizer vectors in fit_weights and
    must stay purely continuous."""
    assert ExpProductWeight().lineage_exempt is True
    assert SigmoidWeight().lineage_exempt is True
    assert "lineage_exempt" not in ExpProductWeight().params
    assert "lineage_exempt" not in SigmoidWeight().params
    ablated = dataclasses.replace(ExpProductWeight(), lineage_exempt=False)
    assert ablated.lineage_exempt is False
    # ``anchor`` *is* in params, unlike ``lineage_exempt``, and the asymmetry is
    # deliberate: lineage_exempt switches a rule on or off without changing what
    # beta and gamma mean, whereas the anchor changes what delta measures — a
    # (beta, gamma) fitted under "midpoint" is not comparable to one fitted under
    # "winner". Recording it beside the values is what makes a logged fit
    # interpretable; params is a logging surface, not an optimizer vector.
    assert ablated.params == {"beta": 1.0, "gamma": 1.0, "anchor": "winner"}


# --------------------------------------------------------------------------- #
# Spatial anchor: winner vs midpoint (RANKING_MIGRATION stage 3)
# --------------------------------------------------------------------------- #

def _round_at(tree, parent, xs):
    """Append one round's three candidates under ``parent``."""
    return [tree.add_node((x,), parent) for x in xs]


def test_anchor_defaults_to_winner_everywhere():
    """The default must reproduce today's behaviour exactly, in all three readers."""
    from weights import ANCHOR_WINNER, _anchor_points

    t = Tree()
    r = t.add_node((0.5,), None)
    a, b, c = _round_at(t, r, [0.55, 0.20, 0.80])
    edges = t.record_ranking([a, b, c], round=0)
    t.set_active(a)

    assert ExpProductWeight().anchor == ANCHOR_WINNER
    winners = np.array([t.node(e.winner).x for e in edges], dtype=float)
    assert np.array_equal(_anchor_points(edges, t, ANCHOR_WINNER), winners)

    x_B = t.node(t.active).x
    assert np.array_equal(edge_features(edges, x_B, t)[1],
                          edge_features(edges, x_B, t, anchor="winner")[1])
    assert np.array_equal(delta_l1(edges, x_B, t),
                          delta_l1(edges, x_B, t, anchor="winner"))


def test_midpoint_lifts_a_straddling_foreign_edge():
    """The anchor's effect, on an edge the exemption does not cover.

    Originally written against the loser-vs-loser edge of a rank round. That
    edge is now *lineage* — exempt, w = 1 under either anchor — so the anchor
    can no longer be observed there at all. It still governs genuinely foreign
    evidence, which is what this now measures: an abandoned branch's decision
    edge whose endpoints straddle x_B.
    """
    t = Tree()
    root = t.add_node((0.50,), None)
    keep = t.add_node((0.50,), root)
    gone = t.add_node((0.51,), root)
    # A decision edge inside the abandoned branch, endpoints straddling x_B.
    hi = t.add_node((0.92,), gone)
    lo = t.add_node((0.10,), gone)
    e = t.add_edge(hi, lo, round=0)
    t.set_active(keep)

    assert not t.is_lineage_edge(e), "abandoned decision edge stays foreign"
    x_B = t.node(keep).x
    w_win = ExpProductWeight(beta=4.0, gamma=1.0, anchor="winner")([e], x_B, t, None)
    w_mid = ExpProductWeight(beta=4.0, gamma=1.0, anchor="midpoint")([e], x_B, t, None)
    assert w_mid[0] > w_win[0], (w_win[0], w_mid[0])
    assert w_mid[0] - w_win[0] > 0.1, "expected a material, not marginal, lift"


def test_informational_edge_is_exempt_under_either_anchor():
    """The exemption reaches it first, so the anchor is not consulted."""
    t = Tree()
    p = t.add_node((0.50,), None)
    a = t.add_node((0.50,), p)
    b = t.add_node((0.10,), p)
    c = t.add_node((0.92,), p)
    t.record_ranking([a, b, c], round=0)
    t.set_active(a)
    x_B = t.node(a).x
    for anchor in ("winner", "midpoint"):
        w = ExpProductWeight(beta=4.0, gamma=1.0, anchor=anchor)(t.edges, x_B, t, None)
        assert list(w) == [1.0, 1.0, 1.0], (anchor, w)


def test_anchors_agree_on_a_chain_with_no_branching():
    """No foreign edges, so the spatial term is never consulted for a discount.

    On a pure chain every edge has an endpoint on the active path, the lineage
    exemption pins w = 1, and the two anchors must be indistinguishable.
    """
    t = Tree()
    parent = t.add_node((0.5,), None)
    for k, base in enumerate([0.50, 0.55, 0.60, 0.65]):
        a, b, c = _round_at(t, parent, [base, base - 0.3, base + 0.3])
        t.record_selection(a, [b, c], round=k)
        t.set_active(a)
        parent = a

    x_B = t.node(t.active).x
    w_win = ExpProductWeight(beta=4.0, gamma=1.0, anchor="winner")(t.edges, x_B, t, None)
    w_mid = ExpProductWeight(beta=4.0, gamma=1.0, anchor="midpoint")(t.edges, x_B, t, None)
    assert np.allclose(w_win, w_mid)


def test_midpoint_is_the_average_of_the_two_endpoints():
    from weights import _anchor_points

    t = Tree()
    r = t.add_node((0.2, 0.4), None)
    a = t.add_node((0.6, 0.8), r)
    e = t.add_edge(a, r, round=0)
    got = _anchor_points([e], t, "midpoint")
    assert np.allclose(got, [[0.4, 0.6]])


def test_anchor_is_validated_in_every_reader():
    t = Tree()
    r = t.add_node((0.5,), None)
    a = t.add_node((0.6,), r)
    e = t.add_edge(a, r, round=0)
    for fn in (edge_features, delta_l1):
        with pytest.raises(ValueError, match="anchor"):
            fn([e], (0.5,), t, anchor="bogus")
