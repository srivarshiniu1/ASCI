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
from weights import (
    W_MAX,
    W_MIN,
    ExpProductWeight,
    LineageOnlyWeight,
    SigmoidWeight,
    UniformWeight,
    WeightFunction,
    edge_features,
)
from weighted_gp import sigma_from_weights


# --------------------------------------------------------------------------- #
# Fixture: a tree with a genuine second fork, so foreign edges exist.
#
#   r(0.5) ── a(0.5) ┬─ b(0.4) ┬─ b2(0.35)
#                    │         └─ b3(0.45)
#                    └─ c(0.6) ─── c2(0.65)
#
# Genuine forks (is_branch_point): r (root) and a — a's children b and c are
# both explored (each grows a subtree). b is NOT a fork: its children b2, b3 are
# leaves, so only b's own single lineage continues. d_topo counts the forks
# strictly interior to the path from the active node to an edge's anchor, so
# from active=b2 only the c-branch edge (crossing fork a) is topologically
# distant: d_topo = [e_fork=0, e_b=0, e_c=1].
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
    ExpProductWeight(beta=0.7, ell_trust=0.25),
    SigmoidWeight(eta_topo=0.5, eta_spatial=1.0, bias=2.0),
    UniformWeight(),
    LineageOnlyWeight(),
]

GRADED_WEIGHTS = [ALL_WEIGHTS[0], ALL_WEIGHTS[1]]  # the two that decay smoothly


def _inv_softplus(y: float) -> float:
    """η such that softplus(η) = y. Used to put the two weights on equal footing."""
    return float(np.log(np.expm1(y)))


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
    out = w(edges, x_of(t, ids["b2"]), t)
    assert isinstance(out, np.ndarray)
    assert out.shape == (len(edges),)
    assert np.all(out >= W_MIN) and np.all(out <= W_MAX)


def test_params_expose_named_hyperparameters():
    assert ExpProductWeight(beta=0.7, ell_trust=0.25).params == {
        "beta": 0.7, "ell_trust": 0.25,
    }
    assert SigmoidWeight(eta_topo=1.0, eta_spatial=2.0, bias=3.0).params == {
        "eta_topo": 1.0, "eta_spatial": 2.0, "bias": 3.0,
    }
    assert UniformWeight().params == {}
    assert LineageOnlyWeight(eps=1e-4).params == {"eps": 1e-4}


@pytest.mark.parametrize("w", ALL_WEIGHTS, ids=lambda w: type(w).__name__)
def test_empty_log_returns_empty_array(w):
    """Round 0 has no comparisons yet; a weight function must not raise."""
    t, ids, _ = build_weight_tree()
    assert w([], x_of(t, ids["b2"]), t).shape == (0,)


def test_rejects_bad_hyperparameters():
    with pytest.raises(ValueError):
        ExpProductWeight(beta=-1.0)
    with pytest.raises(ValueError):
        ExpProductWeight(ell_trust=0.0)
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
    _, sq = edge_features(edges, x_of(t, ids["b2"]), t)

    e_fork = edges[0]  # winner b (0.4) beat loser c (0.6); x_B = 0.35
    assert sq[0] == pytest.approx((0.4 - 0.35) ** 2)
    assert sq[0] != pytest.approx((0.6 - 0.35) ** 2)   # not the loser
    assert sq[0] != pytest.approx((0.5 - 0.35) ** 2)   # not the midpoint
    assert t.node(e_fork.winner).x == (0.4,)


def test_edge_features_match_phase1_d_topo():
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    d, _ = edge_features(edges, x_of(t, ids["b2"]), t)
    # From active=b2: e_fork is anchored at fork a (an endpoint of the path, not
    # crossed) -> 0; e_b is on the active lineage -> 0; only e_c, on the far side
    # of fork a, crosses it -> 1.
    assert list(d) == [0.0, 0.0, 1.0]
    assert [t.d_topo(e) for e in edges] == [0, 0, 1]


def test_edge_features_multidimensional():
    t = Tree()
    r = t.add_node((0.5, 0.5), None)
    a = t.add_node((0.1, 0.2), r)
    b = t.add_node((0.4, 0.6), r)
    e = t.add_edge(a, b, round=1)
    _, sq = edge_features([e], (0.0, 0.0), t)
    assert sq[0] == pytest.approx(0.1 ** 2 + 0.2 ** 2)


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
    d = np.arange(0.0, 12.0)
    sq = np.full_like(d, rng.uniform(0.0, 1.0))
    out = w.weight_from_features(d, sq)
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
    d = np.full_like(sq, float(rng.integers(0, 6)))
    out = w.weight_from_features(d, sq)
    assert np.all(np.diff(out) <= 0.0)


def test_sigmoid_negative_etas_still_decay():
    """The sign constraint is doing real work: with raw (unconstrained) coefficients
    a negative eta would make w *increase* with distance."""
    w = SigmoidWeight(eta_topo=-4.0, eta_spatial=-4.0, bias=0.0)
    near = w.weight_from_features(np.array([0.0]), np.array([0.0]))
    far = w.weight_from_features(np.array([8.0]), np.array([2.0]))
    assert far[0] < near[0]


def test_sigmoid_bias_sets_the_ceiling_on_foreign_edges():
    """``bias`` still sets the ceiling, but the ceiling now applies to foreign
    edges. The lineage frontier is exempt and lands on exactly 1.0, so the
    nearest foreign edge (d_topo = 1, sq = 0) is where σ(·) < 1 is observable."""
    w = SigmoidWeight(eta_topo=1.0, eta_spatial=1.0, bias=2.0)
    nearest_foreign = w.weight_from_features(np.array([1.0]), np.array([0.0]))
    z = 2.0 - np.logaddexp(0.0, 1.0)      # bias − softplus(eta_topo)
    assert nearest_foreign[0] == pytest.approx(1.0 / (1.0 + np.exp(-z)))
    assert nearest_foreign[0] < W_MAX  # sigmoid never actually reaches 1

    at_frontier = w.weight_from_features(np.array([0.0]), np.array([0.0]))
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
    out = w(edges, x_of(t, ids["b2"]), t)

    d, sq = edge_features(edges, x_of(t, ids["b2"]), t)
    frontier = 1                       # index of e_b = (b2 ≻ b3)
    assert d[frontier] == 0.0 and sq[frontier] == 0.0
    assert out[frontier] == out.max()


@pytest.mark.parametrize("w", GRADED_WEIGHTS, ids=lambda w: type(w).__name__)
def test_frontier_edge_is_strictly_heaviest_among_foreign_for_graded_weights(w):
    """The graded weights must separate the frontier from every *foreign* edge.

    They no longer break ties *within* the lineage, and that is the point of the
    exemption: d_topo == 0 edges are all pinned to 1.0 by design, so the old
    "strictly greater than every other edge" claim would now be asserting that
    the run still discounts its own history. Narrowed to the comparison the
    weighting is actually for, plus an explicit check that the lineage ties.
    """
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    out = w(edges, x_of(t, ids["b2"]), t)
    d, _ = edge_features(edges, x_of(t, ids["b2"]), t)
    frontier = 1
    assert d[frontier] == 0
    assert out[frontier] == W_MAX
    assert np.all(out[d > 0] < out[frontier])
    assert np.all(out[d == 0] == W_MAX)


# --------------------------------------------------------------------------- #
# 3. ExpProductWeight and SigmoidWeight agree qualitatively
# --------------------------------------------------------------------------- #

def _shared_grid():
    d = np.arange(0.0, 4.0)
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
        beta=rng.uniform(0.1, 2.0), ell_trust=rng.uniform(0.1, 1.0)
    )
    sig_w = SigmoidWeight(
        eta_topo=rng.uniform(-3, 3),
        eta_spatial=rng.uniform(-3, 3),
        bias=rng.uniform(-3, 3),
    )
    d, sq = _shared_grid()
    w_exp = exp_w.weight_from_features(d, sq)
    w_sig = sig_w.weight_from_features(d, sq)

    dominates = (d[:, None] >= d[None, :]) & (sq[:, None] >= sq[None, :])
    for w in (w_exp, w_sig):
        # w[i] <= w[j] wherever point i is weakly further out than point j.
        w_i, w_j = np.broadcast_arrays(w[:, None], w[None, :])
        assert np.all(w_i[dominates] <= w_j[dominates] + 1e-12)

    # Both genuinely decay, rather than trivially satisfying the above by being flat.
    assert w_exp[-1] < w_exp[0]
    assert w_sig[-1] < w_sig[0]


def test_both_weights_induce_identical_ranking_under_matched_params():
    """Sharper version of the same claim. log(w_exp) and the sigmoid's pre-activation
    are both *linear* in (d_topo, sq_dist). Match the coefficients and the two
    weights become strictly monotone functions of one shared score, so they must
    order every edge identically — the parameterisations differ, the geometry does not."""
    beta, ell_trust = 0.7, 0.25
    exp_w = ExpProductWeight(beta=beta, ell_trust=ell_trust)
    sig_w = SigmoidWeight(
        eta_topo=_inv_softplus(beta),
        eta_spatial=_inv_softplus(1.0 / (2.0 * ell_trust ** 2)),
        bias=0.0,
    )
    d, sq = _shared_grid()
    w_exp = exp_w.weight_from_features(d, sq)
    w_sig = sig_w.weight_from_features(d, sq)

    assert np.all(w_exp > W_MIN) and np.all(w_sig > W_MIN)  # no clamp-induced ties
    assert np.array_equal(np.argsort(w_exp), np.argsort(w_sig))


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
    before = w(edges, x_of(t, ids["b2"]), t)

    t.set_active(ids["c2"])
    after = w(edges, x_of(t, ids["c2"]), t)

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
    w(edges, x_of(t, ids["b2"]), t)
    t.set_active(ids["c2"])
    w(edges, x_of(t, ids["c2"]), t)

    assert {k: t.node(k) for k in t.nodes} == nodes_before
    assert t.edges == edges_before


def test_rejected_node_edge_regains_full_weight_when_activated():
    """c lost to b at fork a. Backtracking onto c does not erase that losing edge;
    it restores the edge to full topological weight (d_topo = 0), which is the
    'climb out of a known-deficient point' prior."""
    t, ids, edges = build_weight_tree()
    losing = edges[0]                    # b ≻ c, anchored at a
    w = ExpProductWeight(beta=0.7, ell_trust=0.25)

    t.set_active(ids["c"])
    assert t.d_topo(losing) == 0
    out = w([losing], x_of(t, ids["c"]), t)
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
    first = w(edges, x_of(t, ids["b2"]), t)
    t.set_active(ids["c2"])
    second = w(edges, x_of(t, ids["c2"]), t)
    t.set_active(ids["b2"])
    third = w(edges, x_of(t, ids["b2"]), t)

    assert not np.allclose(first, second)
    assert np.allclose(first, third)   # returning to b2 restores the weights exactly


# --------------------------------------------------------------------------- #
# Ablation baselines
# --------------------------------------------------------------------------- #

def test_uniform_weight_is_all_ones():
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    assert np.array_equal(
        UniformWeight()(edges, x_of(t, ids["b2"]), t), np.ones(len(edges))
    )


def test_lineage_only_collapses_foreign_edges_to_eps():
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])                       # d_topo = [0, 0, 1]
    out = LineageOnlyWeight(eps=1e-4)(edges, x_of(t, ids["b2"]), t)
    # Only e_c crosses fork a (d_topo>0) and collapses to eps; the fork-anchored
    # and lineage edges stay at 1.
    assert np.array_equal(out, np.array([1.0, 1.0, 1e-4]))


def test_lineage_only_ignores_spatial_distance():
    """Two edges at the same d_topo but very different x get the same weight."""
    w = LineageOnlyWeight()
    out = w.weight_from_features(np.array([0.0, 0.0]), np.array([0.0, 5.0]))
    assert out[0] == out[1] == 1.0


def test_lineage_only_default_eps_is_the_clamp_floor():
    out = LineageOnlyWeight().weight_from_features(np.array([1.0]), np.array([0.0]))
    assert out[0] == W_MIN


# --------------------------------------------------------------------------- #
# Clamping — what makes σ_e = σ_base / w safe
# --------------------------------------------------------------------------- #

def test_exp_product_reaches_exactly_one_at_the_frontier():
    out = ExpProductWeight(beta=0.7).weight_from_features(
        np.array([0.0]), np.array([0.0])
    )
    assert out[0] == 1.0


def test_clamp_floors_underflowing_weights_at_w_min():
    """Without the clamp this underflows to 0.0 and σ_base / w divides by zero."""
    w = ExpProductWeight(beta=500.0, ell_trust=0.01)
    out = w.weight_from_features(np.array([100.0]), np.array([1.0]))
    assert out[0] == W_MIN
    assert np.isfinite(1.0 / out[0])


def test_sigmoid_clamp_floors_saturated_weights():
    w = SigmoidWeight(eta_topo=5.0, eta_spatial=5.0, bias=-50.0)
    out = w.weight_from_features(np.array([100.0]), np.array([10.0]))
    assert out[0] == W_MIN


@pytest.mark.parametrize("w", ALL_WEIGHTS, ids=lambda w: type(w).__name__)
def test_weights_never_vanish_on_extreme_features(w):
    out = w.weight_from_features(
        np.array([0.0, 50.0, 1e3]), np.array([0.0, 10.0, 1e3])
    )
    assert np.all(out >= W_MIN)
    assert np.all(np.isfinite(1.0 / out))


# --------------------------------------------------------------------------- #
# Sweeping parameters
# --------------------------------------------------------------------------- #

def test_params_are_swept_with_dataclasses_replace():
    """Weights are frozen, so a sweep replaces rather than assigns."""
    w = ExpProductWeight(beta=0.7, ell_trust=0.25)
    w2 = dataclasses.replace(w, beta=2.0)
    assert w2.params == {"beta": 2.0, "ell_trust": 0.25}
    assert w.params["beta"] == 0.7          # original untouched

    with pytest.raises(dataclasses.FrozenInstanceError):
        w.beta = 2.0


def test_larger_beta_decays_topological_distance_faster():
    d, sq = np.array([2.0]), np.array([0.0])
    slow = ExpProductWeight(beta=0.5).weight_from_features(d, sq)
    fast = ExpProductWeight(beta=3.0).weight_from_features(d, sq)
    assert fast[0] < slow[0]


def test_larger_ell_trust_widens_the_spatial_trust_region():
    # d_topo = 1, not 0: ell_trust shapes *foreign* edges now, because lineage
    # edges are exempt from the spatial term entirely. On a d_topo == 0 row both
    # weights would be 1.0 and the comparison would be vacuous.
    d, sq = np.array([1.0]), np.array([0.09])
    narrow = ExpProductWeight(ell_trust=0.1).weight_from_features(d, sq)
    wide = ExpProductWeight(ell_trust=1.0).weight_from_features(d, sq)
    assert wide[0] > narrow[0]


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
@pytest.mark.parametrize("ell_trust", [0.01, 0.05, 0.25, 1.0])
def test_pure_chain_keeps_every_edge_fully_weighted(beta, ell_trust):
    """No branching means no foreign edges means nothing to discount.

    Sweeps ``ell_trust`` down to 0.01 — far narrower than the 0.85 the chain
    spans — because that is precisely the setting the old behaviour turned into
    ``w ≈ 0`` on the run's own comparisons.
    """
    t = build_chain_tree(_CHAIN_XS)
    edges = t.edges
    assert all(t.d_topo(e) == 0 for e in edges), "fixture must be fork-free"

    w = ExpProductWeight(beta=beta, ell_trust=ell_trust)(
        edges, x_of(t, t.active), t
    )
    assert np.all(w == 1.0)
    assert float(np.median(sigma_from_weights(w))) == 1.0


@pytest.mark.parametrize("w", GRADED_WEIGHTS, ids=lambda w: type(w).__name__)
def test_pure_chain_is_unweighted_for_both_graded_weights(w):
    """Whatever the parameterisation, a fork-free log must be left alone."""
    t = build_chain_tree(_CHAIN_XS)
    out = w(t.edges, x_of(t, t.active), t)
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
    assert np.all(w.weight_from_features(d, sq) == 1.0)


def test_foreign_edge_weights_are_unchanged_by_the_exemption():
    """The exemption must not perturb a single d_topo > 0 value.

    Hard-coded against the pre-change formula, so this fails if the foreign
    branch is ever accidentally rescaled along with the lineage one.
    """
    beta, ell_trust = 0.7, 0.25
    d = np.array([1.0, 1.0, 2.0, 3.0])
    sq = np.array([0.0, 0.09, 0.09, 0.5])
    out = ExpProductWeight(beta=beta, ell_trust=ell_trust).weight_from_features(d, sq)
    expected = np.exp(-beta * d) * np.exp(-sq / (2.0 * ell_trust ** 2))
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-15)
    # Same numbers, written out, independent of the expression above.
    np.testing.assert_allclose(
        out,
        [0.496585303791, 0.241714016897, 0.120031628511, 0.002242867719],
        rtol=1e-9,
    )


def test_foreign_edge_weights_unchanged_on_the_fork_fixture():
    """End-to-end through __call__: on the branching tree the one foreign edge
    keeps exactly the weight it had before the exemption existed."""
    t, ids, edges = build_weight_tree()
    t.set_active(ids["b2"])
    out = ExpProductWeight(beta=0.7, ell_trust=0.25)(edges, x_of(t, ids["b2"]), t)
    d, sq = edge_features(edges, x_of(t, ids["b2"]), t)
    foreign = d > 0
    assert foreign.sum() == 1
    expected = np.exp(-0.7 * d[foreign]) * np.exp(-sq[foreign] / (2.0 * 0.25 ** 2))
    np.testing.assert_allclose(out[foreign], expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(out[~foreign], 1.0, rtol=0, atol=0)


@pytest.mark.parametrize("cls,kwargs", [
    (ExpProductWeight, dict(beta=0.7, ell_trust=0.25)),
    (SigmoidWeight, dict(eta_topo=0.5, eta_spatial=1.0, bias=2.0)),
])
def test_lineage_exempt_false_restores_the_old_behaviour(cls, kwargs):
    """The ablation arm. Old semantics stay reachable per-instance, so the
    exemption's effect on regret can be measured rather than assumed."""
    d = np.array([0.0, 0.0])
    sq = np.array([0.0, 0.3025])          # 0.55² — the SFR basin separation

    exempt = cls(**kwargs)
    ablate = cls(**kwargs, lineage_exempt=False)

    assert np.all(exempt.weight_from_features(d, sq) == 1.0)
    old = ablate.weight_from_features(d, sq)
    # Absolute level differs by parameterisation (the sigmoid's bias sets its
    # own ceiling), so assert the *shape*: without the exemption a lineage edge
    # is still attenuated purely for being far away. That is the silencing.
    assert old[1] < old[0]
    np.testing.assert_allclose(old, ablate._graded_weight(d, sq), rtol=0, atol=1e-15)


def test_lineage_exempt_defaults_to_on_and_is_not_a_swept_hyperparameter():
    """It selects a mode; ``params`` feeds optimizer vectors in fit_weights and
    must stay purely continuous."""
    assert ExpProductWeight().lineage_exempt is True
    assert SigmoidWeight().lineage_exempt is True
    assert "lineage_exempt" not in ExpProductWeight().params
    assert "lineage_exempt" not in SigmoidWeight().params
    ablated = dataclasses.replace(ExpProductWeight(), lineage_exempt=False)
    assert ablated.lineage_exempt is False
    assert ablated.params == {"beta": 1.0, "ell_trust": 0.25}
