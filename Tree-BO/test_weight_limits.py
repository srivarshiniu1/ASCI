"""Limits of ``w = exp(−β · d_topo · δ^γ)``, driven through the real path.

``δ(e) = (1/d)·Σ|x_e,i − x_B,i|`` is the normalized L1 distance from the edge's
winner to the frontier. It replaced the fitted kernel's correlation ρ̂ because ρ̂
closed a loop — weights → σ_e → fit → lengthscales → ρ̂ → weights — that made
"the weighting caused this" unarguable. δ reads tree geometry and the declared
box and nothing else, so the arrow points one way. ``spatial_mode="kernel"``
keeps the ρ̂ form as the ablation; it is exercised here only where the
difference between the two is the thing being asserted.

Every test here goes through ``ExpProductWeight.__call__`` against a constructed
tree, never through ``_graded_weight`` or a hand-written scalar formula. The
algebra is not what needs guarding — the *code path* is: the lineage
short-circuit in ``Tree.d_topo``, the metric/predicate check and the δ ∈ [0, 1]
guard in ``weight_from_features``, the ``d_topo == 0`` short-circuit in
``_graded_weight``, and the ``[W_MIN, W_MAX]`` floor. A test that evaluates the
formula directly agrees with itself no matter which of those breaks.

The limits, and why each is a corner:

  γ = 0        w = exp(−β·d_topo). The spatial ablation, reachable two ways —
               as a parameter value and as ``spatial_mode="off"`` — which must
               agree bit-for-bit.
  δ = 0        w = 1. A foreign edge sitting exactly where the frontier sits
               costs nothing for its forks: geometry overrides topology.
               Holds for γ > 0; at γ = 0 there is no spatial term left to
               override with, and the γ = 0 row wins. See
               ``test_the_two_zero_rows_collide_at_gamma_zero``.
  δ = 1        w = exp(−β·d_topo). The full topological penalty, and the
               *upper* bound on the penalty — the boundedness the form depends
               on and the reason δ > 1 has to raise rather than clamp.
  d_topo = 0   w = 1 for every δ and γ: the lineage exemption, an algebraic
               identity rather than a ``np.where``.
  β = 0        w = 1 everywhere: the uniform arm.
"""

import dataclasses

import numpy as np
import pytest
import torch

from branch_tree import Tree
from kernel_stubs import ConstantRhoKernel
from weights import (
    W_MAX,
    W_MIN,
    ExpProductWeight,
    UniformWeight,
    delta_l1,
)

BETAS = [0.5, 1.0, 2.0]
GAMMAS = [0.5, 1.0, 2.0]
D_TOPOS = [0, 1, 2, 5]
DELTAS = [0.0, 0.01, 0.5, 0.99, 1.0]
RHOS = [0.0, 0.01, 0.5, 0.99, 1.0]


# --------------------------------------------------------------------------- #
# Trees with a known d_topo and a known delta
# --------------------------------------------------------------------------- #

def tree_with(k: int, delta: float = 0.0, dim: int = 1):
    """``(tree, [edge], x_B)`` — one edge, exactly ``k`` forks off the path,
    whose winner sits at normalized L1 distance ``delta`` from ``x_B``.

    ``x_B`` is pinned at the centre of the box so both signs of the offset stay
    inside [0, 1]^dim for δ up to 0.5; larger δ walks the winner to a wall.
    Every coordinate carries the same offset, so ``δ`` is that offset exactly
    and the fixture's claim can be checked rather than assumed —
    ``test_the_fixture_really_has_the_features_it_claims`` does check it.

    ``k = 0`` is a lineage edge, and it is built as ``sib ≻ B``: the *loser* is
    the active node, so the edge is own history by the predicate while its
    winner — the spatial anchor — is free to sit anywhere. That is the
    backtracked-onto-a-rejected-node shape, and it is the only one in which
    "d_topo = 0 pins w = 1 for every δ" is observable at all. An edge whose
    winner is B has δ = 0 by construction and would assert nothing.

    For ``k >= 1`` the tree is

        root ─┬─ B                                   <- the active path
              └─ s1 ─ s2 ─ … ─ s_{k-1} ─ a ─┬─ win
                 │    │        │            └─ lose
                 └d   └d       └d

    Leaving the path at root is the first fork; each ``s_i`` carries a dummy
    child ``d`` so it is a genuine structural fork, and there are ``k − 1`` of
    them strictly between the junction and the anchor ``a = lca(win, lose)``.
    """
    at = lambda v: (float(v),) * dim
    x_B = at(0.5)
    x_win = at(0.5 + delta)          # every coordinate offset by delta

    t = Tree()
    root = t.add_node(at(0.30), None)
    b = t.add_node(x_B, root)

    if k == 0:
        sib = t.add_node(x_win, root)
        edge = t.add_edge(sib, b, round=0)   # B is the *loser*: still lineage
        t.set_active(b)
        return t, [edge], t.node(b).x

    cur = root
    for i in range(k - 1):                   # the k-1 interior forks
        cur = t.add_node(at(0.10 + 0.01 * i), cur)
        t.add_node(at(0.90 - 0.01 * i), cur)  # dummy: makes cur a fork
    anchor = t.add_node(at(0.20), cur)
    win = t.add_node(x_win, anchor)
    lose = t.add_node(at(0.22), anchor)
    edge = t.add_edge(win, lose, round=0)
    t.set_active(b)
    return t, [edge], t.node(b).x


@pytest.mark.parametrize("k", D_TOPOS)
@pytest.mark.parametrize("delta", [0.0, 0.25, 0.5])
@pytest.mark.parametrize("dim", [1, 3])
def test_the_fixture_really_has_the_features_it_claims(k, delta, dim):
    """Guards every test below. A fixture that silently drifted on either
    coordinate would make the limits pass while asserting nothing."""
    t, edges, x_B = tree_with(k, delta, dim)
    assert t.d_topo(edges[0]) == k
    assert t.is_lineage_edge(edges[0]) is (k == 0)
    assert delta_l1(edges, x_B, t)[0] == pytest.approx(delta, abs=1e-12)


def weight_of(beta, gamma, k, delta=0.0, dim=1, model=None, **kwargs) -> float:
    t, edges, x_B = tree_with(k, delta, dim)
    out = ExpProductWeight(beta=beta, gamma=gamma, **kwargs)(edges, x_B, t, model)
    assert out.shape == (1,)
    return float(out[0])


# --------------------------------------------------------------------------- #
# The limits table, one test per row
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("k", D_TOPOS)
@pytest.mark.parametrize("delta", DELTAS)
def test_limit_gamma_zero_is_the_pure_topological_penalty(beta, k, delta):
    """γ = 0 ⇒ w = exp(−β·d_topo), for every δ.

    ``δ^0 = 1`` switches the spatial term off, so the full topological cost
    stands. Independence from δ is the content: γ scales how hard to lean on
    geometry, and at zero there is nothing left to lean on. Swept across δ = 0
    too, where the expression reaches ``0.0 ** 0.0`` — numpy's 1 is the reading
    this row needs, and the next test is where the two zero rows are reconciled.
    """
    assert weight_of(beta, 0.0, k, delta) == pytest.approx(
        float(np.exp(-beta * k)), abs=1e-12
    )


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("gamma", GAMMAS)
@pytest.mark.parametrize("k", D_TOPOS)
def test_limit_delta_zero_overrides_topology(beta, gamma, k):
    """δ = 0 ⇒ w = 1 however many forks away the edge is.

    A foreign edge whose winner sits exactly on the frontier pays nothing for
    its position in the tree. This is the claim the coupled form exists to
    make — the product form charged the fork regardless — and it is swept over
    large ``k`` on purpose, because a version that only held for near
    neighbours would be the product form wearing the new formula's clothes.
    """
    assert weight_of(beta, gamma, k, 0.0) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("gamma", GAMMAS)
@pytest.mark.parametrize("k", D_TOPOS)
@pytest.mark.parametrize("dim", [1, 2, 5])
def test_limit_delta_one_at_opposite_corners(beta, gamma, k, dim):
    """δ = 1 ⇒ w = exp(−β·d_topo), the full topological penalty.

    The new boundary. Reached only at opposite corners of [0, 1]^d — every
    coordinate at the far end of its range — which is why the fixture places
    the winner at 0 and the frontier at 1 rather than offsetting from the
    centre like the rest of this file.

    Two things are being asserted at once. That δ = 1 is *attained*, so the
    normalisation is the mean over dimensions and not the sum (a sum would put
    the corner at d, and γ would then mean something different in every
    dimensionality). And that it is the *maximum* penalty: ``1^γ = 1`` for
    every γ, so no setting of γ can push a weight below ``exp(−β·d_topo)``.
    That is the bound the guard in ``weight_from_features`` protects, and the
    reason δ > 1 raises instead of clamping.
    """
    t = Tree()
    root = t.add_node((0.5,) * dim, None)
    b = t.add_node((1.0,) * dim, root)                  # frontier at one corner
    x_B = t.node(b).x

    if k == 0:
        win = t.add_node((0.0,) * dim, root)            # the opposite corner
        edge = t.add_edge(win, b, round=0)
    else:
        cur = root
        for i in range(k - 1):
            cur = t.add_node((0.10 + 0.01 * i,) * dim, cur)
            t.add_node((0.90 - 0.01 * i,) * dim, cur)
        anchor = t.add_node((0.20,) * dim, cur)
        win = t.add_node((0.0,) * dim, anchor)          # the opposite corner
        lose = t.add_node((0.22,) * dim, anchor)
        edge = t.add_edge(win, lose, round=0)
    t.set_active(b)

    assert t.d_topo(edge) == k
    assert delta_l1([edge], x_B, t)[0] == pytest.approx(1.0, abs=1e-12)

    out = ExpProductWeight(beta=beta, gamma=gamma)([edge], x_B, t, None)
    expected = 1.0 if k == 0 else float(np.exp(-beta * k))
    assert float(out[0]) == pytest.approx(expected, abs=1e-12)
    assert float(out[0]) >= float(np.exp(-beta * k)) - 1e-12, "delta=1 is the floor"


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("gamma", GAMMAS + [0.0])
@pytest.mark.parametrize("delta", DELTAS)
def test_limit_dtopo_zero_is_the_lineage_exemption(beta, gamma, delta):
    """d_topo == 0 pins w to exactly 1.0 — not approximately, for any δ or γ.

    Exact equality on purpose. ``σ_e = σ_base / w`` means a lineage edge at
    0.9999 is a fact the run trusts fractionally less than the comparison it
    just observed, and the coupled form has no reason to produce that: the
    exponent is a product with zero in it, and ``_graded_weight`` does not even
    evaluate ``δ^γ`` on this branch.

    Swept over δ up to 1 because that is the whole point of the exemption: the
    run's own history is not discounted for having wandered. Under the
    ``lineage_exempt=False`` ablation the answer must be the same, since the
    algebra — not the ``np.where`` — is what produces it.
    """
    assert weight_of(beta, gamma, 0, delta) == 1.0
    ablated = dataclasses.replace(
        ExpProductWeight(beta=beta, gamma=gamma), lineage_exempt=False
    )
    t, edges, x_B = tree_with(0, delta)
    assert float(ablated(edges, x_B, t, None)[0]) == 1.0


@pytest.mark.parametrize("gamma", GAMMAS + [0.0])
@pytest.mark.parametrize("k", D_TOPOS)
@pytest.mark.parametrize("delta", DELTAS)
def test_limit_beta_zero_is_the_uniform_arm(gamma, k, delta):
    """β = 0 ⇒ w = 1 everywhere: the "weighting does not help here" corner.

    It has to be reachable by exactly one route, and this is it. Under the
    earlier ``(1 − ρ̂^γ)`` form γ = 0 also landed here, which made the uniform
    arm and the spatial ablation the same run; the γ = 0 test above is what
    pins them apart now.
    """
    assert weight_of(0.0, gamma, k, delta) == 1.0


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("gamma", GAMMAS)
@pytest.mark.parametrize("k", D_TOPOS)
@pytest.mark.parametrize("delta", DELTAS)
def test_bracket(beta, gamma, k, delta):
    """exp(−β·d_topo) ≤ w ≤ 1 for every δ ∈ [0, 1].

    The rows above are the endpoints of this bracket; this says the interior
    never leaves them. No δ makes a foreign edge count for *more* than a
    lineage edge, and none makes it count for less than the pure topological
    decay. Both would be sign errors the individual limits cannot see.
    """
    w = weight_of(beta, gamma, k, delta)
    assert float(np.exp(-beta * k)) - 1e-12 <= w <= W_MAX
    assert w >= W_MIN


@pytest.mark.parametrize("k", [1, 2, 5])
@pytest.mark.parametrize("delta", [0.01, 0.25, 0.5, 0.99])
def test_larger_gamma_softens_the_discount(k, delta):
    """For δ < 1, raising γ shrinks ``δ^γ`` and the fork costs *less*.

    The direction of γ, stated as a monotonicity rather than as two points, and
    swept across the interior of the box so it is a property of the form and
    not of one lucky δ. It is also the direction the ``(1 − ρ̂)^γ`` form had, so
    a γ tuned there at least points the same way — but only the direction
    carries over, never the value: the two exponents sit on different
    quantities, so the magnitude of a persisted γ means nothing here.

    δ = 1 is excluded because ``1^γ = 1`` pins it flat, which is the δ = 1 limit
    and a different claim.
    """
    ws = [weight_of(1.0, gamma, k, delta) for gamma in (0.25, 0.5, 1.0, 2.0, 4.0)]
    assert np.all(np.diff(ws) > 0.0), f"gamma must soften, got {ws}"
    assert ws[-1] < 1.0, "and never all the way to the uniform arm"


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("gamma", GAMMAS)
@pytest.mark.parametrize("k", [1, 2, 5])
def test_weight_is_non_increasing_in_delta(beta, gamma, k):
    """Further away is never worth more. Monotone across the whole of [0, 1]."""
    ws = [weight_of(beta, gamma, k, d) for d in (0.0, 0.1, 0.3, 0.6, 0.9, 1.0)]
    assert np.all(np.diff(ws) <= 1e-15), f"not non-increasing: {ws}"
    assert ws[0] == pytest.approx(1.0) and ws[-1] < ws[0]


def test_the_two_zero_rows_collide_at_gamma_zero():
    """γ = 0 and δ = 0 disagree where they meet, and γ = 0 wins.

    Read as a table the limits are inconsistent at the corner: the γ = 0 row
    says ``exp(−β·d_topo)`` and the δ = 0 row says 1. They meet at ``0.0 ** 0.0``
    and numpy resolves it to 1, which puts the γ = 0 row in charge.

    That is the resolution the design needs, not an accident to be tolerated.
    ``spatial_mode="off"`` forces γ = 0, and the ablation it names is *pure
    topology*. If δ = 0 won instead, the ablation arm would hand w = 1 to every
    co-located edge and would be a partly-uniform arm — the exact confusion the
    earlier ``(1 − ρ̂^γ)`` form created, where γ = 0 returned the uniform arm.

    Pinned as a test because the resolution lives in a language convention.
    """
    beta, k = 1.0, 3.0
    at_corner = weight_of(beta, 0.0, int(k), 0.0)
    assert at_corner == pytest.approx(float(np.exp(-beta * k)), abs=1e-12)
    assert at_corner != pytest.approx(1.0)
    # And it is the same number "off" gives, which is the property that makes
    # the ablation arm a topological one.
    assert at_corner == weight_of(beta, 1.0, int(k), 0.0, spatial_mode="off")


# --------------------------------------------------------------------------- #
# A fixed edge log, for the arm-comparison tests
# --------------------------------------------------------------------------- #

def fixed_edge_log():
    """``(tree, edges, x_B)`` — a log with lineage and foreign edges at a
    spread of ``d_topo`` and ``δ``, held fixed across the arm comparisons.

    Two arms comparing equal on one contrived edge would say nothing; the
    degeneracy tests below need a log where the arms have room to differ, and
    the same log for every arm so the comparison is of the weight functions and
    not of the fixtures.

        root ─┬─ p1 ── B                             <- the active path
              │   └── q  ── q2
              └─ s ─┬─ u ── u2
                    └─ v

    Lineage: the edge anchored on the path. Foreign: the q-branch (one fork off
    p1), and the s-subtree's two edges (one and two forks off root).
    """
    t = Tree()
    root = t.add_node((0.50,), None)
    p1 = t.add_node((0.45,), root)
    b = t.add_node((0.40,), p1)                    # frontier

    q = t.add_node((0.70,), p1)
    q2 = t.add_node((0.75,), q)

    s = t.add_node((0.20,), root)
    u = t.add_node((0.15,), s)
    u2 = t.add_node((0.02,), u)
    v = t.add_node((0.90,), s)

    edges = [
        t.add_edge(b, q, round=0),        # lineage: winner B is on the path
        t.add_edge(q2, q, round=1),       # foreign, near-ish
        t.add_edge(u, v, round=2),        # foreign, far
        t.add_edge(u2, u, round=3),       # foreign, further out and deeper
    ]
    t.set_active(b)
    return t, edges, t.node(b).x


def test_the_fixed_log_spans_the_features_the_arm_tests_need():
    """The log must contain both lineage and foreign edges, at more than one
    d_topo and more than one δ, or the degeneracy tests below pass vacuously."""
    t, edges, x_B = fixed_edge_log()
    d = [t.d_topo(e) for e in edges]
    delta = delta_l1(edges, x_B, t)

    assert d[0] == 0 and all(x >= 1 for x in d[1:]), "lineage and foreign both"
    assert len(set(d[1:])) > 1, "foreign edges must span more than one d_topo"
    assert len(set(np.round(delta[1:], 9))) == len(d) - 1, "distinct deltas"
    assert np.all(delta <= 1.0)


def test_spatial_mode_off_is_bit_identical_to_gamma_zero():
    """The two routes to "ablate the spatial term" must not merely agree to
    tolerance — they must be the same number.

    ``spatial_mode="off"`` is the one to *ask* with, since it is recorded per
    run and cannot be confused with a swept hyperparameter that happens to sit
    at zero. But it is only an honest label if it names the same computation,
    and "approximately the same weights" would leave the sweep comparing an arm
    against a slightly different version of itself. ``"off"`` is implemented by
    forcing γ = 0 into the same expression for exactly this reason.

    Swept over γ as well: ``"off"`` must ignore whatever γ it was constructed
    with, or a sweep over γ would quietly move the ablation arm too.
    """
    t, edges, x_B = fixed_edge_log()
    for beta in BETAS:
        ablation = ExpProductWeight(beta=beta, gamma=0.0)(edges, x_B, t, None)
        for gamma in GAMMAS + [0.0, 7.0]:
            off = ExpProductWeight(beta=beta, gamma=gamma, spatial_mode="off")(
                edges, x_B, t, None
            )
            np.testing.assert_array_equal(off, ablation)


def test_the_three_arms_are_pairwise_distinct_on_the_fixed_log():
    """weighted / weighted-nospatial / uniform must produce three *different*
    weight vectors whenever β > 0 and γ > 0.

    This is the degeneracy the coupled form hid. Under ρ̂ the arms could
    collapse onto each other without anything in the run record saying so — a
    kernel whose lengthscale had grown enough drove ρ̂ → 1 and the weighted arm
    became uniform, and one whose lengthscale had collapsed drove ρ̂ → 0 and it
    became the nospatial arm. Either way the sweep was reporting a comparison
    between two arms it believed were three, and the collapse was a function of
    a fitted hyperparameter nobody was watching.

    δ cannot do that: it is fixed by the tree and the box, so the separation
    holds for every (β > 0, γ > 0) rather than for whatever the GP happened to
    believe that round.
    """
    t, edges, x_B = fixed_edge_log()
    uniform = UniformWeight()(edges, x_B, t, None)

    for beta in BETAS:
        for gamma in GAMMAS:
            weighted = ExpProductWeight(beta=beta, gamma=gamma)(edges, x_B, t, None)
            nospatial = ExpProductWeight(
                beta=beta, gamma=gamma, spatial_mode="off"
            )(edges, x_B, t, None)
            label = f"beta={beta} gamma={gamma}"
            assert not np.array_equal(weighted, nospatial), f"weighted==nospatial at {label}"
            assert not np.array_equal(weighted, uniform), f"weighted==uniform at {label}"
            assert not np.array_equal(nospatial, uniform), f"nospatial==uniform at {label}"


# --------------------------------------------------------------------------- #
# The property the whole change is for
# --------------------------------------------------------------------------- #

def _kernel(dim: int, lengthscale, outputscale: float):
    """A ScaleKernel(Matern) with the hyperparameters pinned, like a frozen fit."""
    from baseline import _make_covar_module

    k = _make_covar_module(dim)
    k.base_kernel.lengthscale = torch.as_tensor(
        [float(lengthscale)] * dim, dtype=torch.float64
    )
    k.outputscale = torch.as_tensor(float(outputscale), dtype=torch.float64)
    return k


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("gamma", GAMMAS)
def test_weights_are_invariant_to_the_gp_hyperparameters(beta, gamma):
    """Perturb the lengthscale and the outputscale; the weights must not move.

    This is the property the change exists for, so it is asserted directly
    rather than inferred from the formula not mentioning a kernel. The
    circularity being removed is weights → σ_e → fit → lengthscales → weights;
    breaking it means the *first* arrow's input cannot depend on the last
    arrow's output, and that is exactly "recompute under a different fit and
    get the same vector".

    The perturbations walk both hyperparameters to the ends of the boxes
    ``baseline._make_covar_module`` declares — lengthscale in [0.05, 2.0],
    outputscale in [0.1, 10.0] — which is the full range a fit can reach,
    including the bound the outputscale rails to when the likelihood goes flat.
    Under ρ̂ these give different weight vectors;
    ``test_the_kernel_ablation_is_not_invariant`` measures that they do, so
    this test is not passing because the kernels are indistinguishable.
    """
    t, edges, x_B = fixed_edge_log()
    w = ExpProductWeight(beta=beta, gamma=gamma)
    baseline_w = w(edges, x_B, t, _kernel(1, 0.3, 1.0))

    for ell in (0.05, 0.1, 1.0, 2.0):
        for outputscale in (0.1, 1.0, 10.0):
            got = w(edges, x_B, t, _kernel(1, ell, outputscale))
            np.testing.assert_array_equal(
                got, baseline_w,
                err_msg=f"weights moved under ell={ell}, outputscale={outputscale}",
            )

    # And the strongest form: no model at all is the same answer, because the
    # model is never read. A weight function that quietly consulted a kernel
    # would have to raise here.
    np.testing.assert_array_equal(w(edges, x_B, t, None), baseline_w)
    np.testing.assert_array_equal(
        w(edges, x_B, t, ConstantRhoKernel(0.0)), baseline_w
    )
    np.testing.assert_array_equal(
        w(edges, x_B, t, ConstantRhoKernel(1.0)), baseline_w
    )


def test_the_kernel_ablation_is_not_invariant():
    """The counterpart, so the invariance test above is not vacuous.

    If ``spatial_mode="kernel"`` also came back unchanged under a perturbed
    fit, the invariance test would be passing because the fixture's kernels are
    indistinguishable rather than because δ ignores them. It does move, and by
    a lot — which is the coupling stated as a measurement rather than as an
    argument.
    """
    t, edges, x_B = fixed_edge_log()
    w = ExpProductWeight(beta=1.0, gamma=1.0, spatial_mode="kernel")
    tight = w(edges, x_B, t, _kernel(1, 0.05, 1.0))
    loose = w(edges, x_B, t, _kernel(1, 2.0, 1.0))
    assert not np.allclose(tight, loose)
    # Foreign edges only: the lineage edge is exempt in both, so including it
    # would only assert that the exemption fires, which is not what this is for.
    foreign = np.array([not t.is_lineage_edge(e) for e in edges])
    assert np.all(loose[foreign] > tight[foreign]), (
        "a longer lengthscale trusts foreign edges more"
    )


# --------------------------------------------------------------------------- #
# The delta guard
# --------------------------------------------------------------------------- #

def test_a_design_outside_the_declared_box_raises():
    """δ > 1 means a node left the box, and it must stop the run.

    Silent otherwise, and backwards: ``δ^γ > 1`` makes the edge pay *more* than
    ``exp(−β·d_topo)``, which every limit above treats as the floor. Nothing in
    the resulting weight vector looks wrong. The message has to name the cause
    — an encoding bug or an extrapolated proposal — because the symptom points
    nowhere.
    """
    t = Tree()
    root = t.add_node((0.5,), None)
    b = t.add_node((0.9,), root)
    win = t.add_node((-0.7,), root)      # outside [0, 1]: |−0.7 − 0.9| = 1.6
    edge = t.add_edge(win, b, round=0)
    t.set_active(root)                   # so the edge is foreign, not exempt

    with pytest.raises(ValueError, match="delta must lie in"):
        delta_l1([edge], t.node(b).x, t)
    with pytest.raises(ValueError, match="outside the declared box"):
        ExpProductWeight()([edge], t.node(b).x, t, None)


def test_the_guard_is_not_clamping():
    """Raise, don't clamp. A clamp would relabel an out-of-box design as a
    corner-of-the-box one and let the run continue on a design the search was
    never asked to consider — and the weight it produced would be a perfectly
    ordinary-looking ``exp(−β·d_topo)``."""
    d = np.array([1.0])
    w = ExpProductWeight(beta=1.0, gamma=1.0)
    at_the_wall = w.weight_from_features(
        d, np.zeros(1), np.array([False]), np.zeros(1), np.array([1.0])
    )
    with pytest.raises(ValueError, match="delta must lie in"):
        w.weight_from_features(
            d, np.zeros(1), np.array([False]), np.zeros(1), np.array([1.0 + 1e-3])
        )
    assert at_the_wall[0] == pytest.approx(np.exp(-1.0))


def test_float_slack_at_exactly_one_is_tolerated():
    """δ = 1 is attained exactly at the corners, and the per-dimension mean
    that computes it rounds. The tolerance absorbs that and nothing wider."""
    w = ExpProductWeight(beta=1.0, gamma=1.0)
    args = (np.array([1.0]), np.zeros(1), np.array([False]), np.zeros(1))
    w.weight_from_features(*args, np.array([1.0 + 1e-12]))     # fine
    with pytest.raises(ValueError):
        w.weight_from_features(*args, np.array([1.0 + 1e-6]))


def test_negative_delta_raises_rather_than_producing_nan():
    """δ < 0 cannot come out of an L1 distance, but ``weight_from_features``
    takes δ from callers other than ``delta_l1``. A negative base under a
    fractional γ is a NaN, and a NaN σ_e propagates into the likelihood."""
    w = ExpProductWeight(beta=1.0, gamma=0.5)
    with pytest.raises(ValueError, match="delta must lie in"):
        w.weight_from_features(
            np.array([1.0]), np.zeros(1), np.array([False]),
            np.zeros(1), np.array([-0.1]),
        )


# --------------------------------------------------------------------------- #
# Mode selection
# --------------------------------------------------------------------------- #

def test_l1_is_the_default():
    assert ExpProductWeight().spatial_mode == "l1"


def test_spatial_mode_rejects_anything_else():
    with pytest.raises(ValueError, match="spatial_mode"):
        ExpProductWeight(spatial_mode="none")


def test_the_old_on_mode_is_rejected_by_name():
    """``"on"`` named the ρ̂ form and was the default. Keeping it as an alias
    for either mode would let an old config or a resumed sweep silently select
    the one that inherited the name — and the two are different arms whose γ
    are not on the same scale. It raises, and the message says which is which.
    """
    with pytest.raises(ValueError, match="no longer exists"):
        ExpProductWeight(spatial_mode="on")
    with pytest.raises(ValueError, match="refit"):
        ExpProductWeight(spatial_mode="on")


# --------------------------------------------------------------------------- #
# The retained kernel ablation — unchanged behaviour
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("gamma", GAMMAS)
@pytest.mark.parametrize("k", D_TOPOS)
def test_kernel_mode_limit_rho_to_one(beta, gamma, k):
    """ρ̂ = 1 waives the topological cost. The ablation still behaves as it did.

    ``delta`` is held off zero throughout this section so the winner does not
    land exactly on ``x_B``: ``ConstantRhoKernel`` returns the identity for
    equal inputs, which would pin ρ̂ to 1 whatever the stub was constructed
    with. δ is inert in kernel mode, so moving it changes nothing else.
    """
    assert weight_of(
        beta, gamma, k, delta=0.3, model=ConstantRhoKernel(1.0),
        spatial_mode="kernel",
    ) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("gamma", GAMMAS)
@pytest.mark.parametrize("k", D_TOPOS)
def test_kernel_mode_limit_rho_to_zero(beta, gamma, k):
    """ρ̂ = 0 charges exactly exp(−β·d_topo), for every γ."""
    assert weight_of(
        beta, gamma, k, delta=0.3, model=ConstantRhoKernel(0.0),
        spatial_mode="kernel",
    ) == pytest.approx(float(np.exp(-beta * k)), abs=1e-12)


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("k", D_TOPOS)
@pytest.mark.parametrize("rho", RHOS)
def test_kernel_mode_gamma_zero_still_coincides_with_the_ablation(beta, k, rho):
    """``(1 − ρ̂)^0 = 1``, so γ = 0 is the topology-only weight in kernel mode
    too — which keeps the ablation reachable identically from either mode."""
    assert weight_of(
        beta, 0.0, k, delta=0.3, model=ConstantRhoKernel(rho),
        spatial_mode="kernel",
    ) == pytest.approx(float(np.exp(-beta * k)), abs=1e-12)


# --------------------------------------------------------------------------- #
# The cold start must be a real kernel, not an omission — kernel mode only
# --------------------------------------------------------------------------- #

def test_kernel_mode_requires_a_model_and_none_raises():
    """``None`` is not a configuration. It used to be one, silently.

    The old fallback returned ρ̂ = 0, which is ``exp(−β·d_topo)`` — byte-for-byte
    the topology-only ablation. So a dropped argument moved a run into that arm
    and nothing downstream could tell. The message names the fix rather than
    just the fault, because the caller who hits this is at a cold start and
    needs to know that "there is no model yet" has an answer other than None.

    Scoped to ``spatial_mode="kernel"`` now. The other modes never read ρ̂, so
    there is no arm for an omitted model to silently select, and requiring a
    fitted GP for a weight that ignores it would be the coupling this change
    removed wearing a validation check's clothes.
    """
    t, edges, x_B = tree_with(1, 0.3)
    kernel_arm = ExpProductWeight(spatial_mode="kernel")
    with pytest.raises(ValueError, match="pass the lagged model"):
        kernel_arm(edges, x_B, t, None)

    for mode in ("l1", "off"):
        ExpProductWeight(spatial_mode=mode)(edges, x_B, t, None)  # must not raise


@pytest.mark.parametrize("k", D_TOPOS)
def test_prior_bootstrap_is_a_real_correlation_not_a_zero(k):
    """The cold-start kernel must produce a genuine ρ̂ in (0, 1), not the
    ablation's 0 — otherwise bootstrapping would have changed nothing.

    Checked on a foreign edge, where ρ̂ is observable at all: at d_topo = 0 the
    exponent is zero for any correlation and the weight tells you nothing.
    """
    from weighted_gp import prior_bootstrap_kernel
    from weights import rho_hat

    t, edges, x_B = tree_with(k, 0.3)
    rho = rho_hat(edges, x_B, t, prior_bootstrap_kernel(1))
    assert np.all(rho > 0.0), "a zero here would be the ablation in disguise"
    assert np.all(rho <= 1.0)

    w = ExpProductWeight(beta=1.0, gamma=1.0, spatial_mode="kernel")(
        edges, x_B, t, prior_bootstrap_kernel(1)
    )
    ablated = ExpProductWeight(beta=1.0, gamma=1.0, spatial_mode="off")(
        edges, x_B, t, prior_bootstrap_kernel(1)
    )
    if k > 0:
        assert w[0] != ablated[0], "cold start must not equal the topology-only arm"
    else:
        assert w[0] == ablated[0] == 1.0
