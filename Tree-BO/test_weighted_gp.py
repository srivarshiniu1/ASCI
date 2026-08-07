"""Phase 5 tests — per-edge probit noise and the frozen-hyperparameter Laplace fit.

The load-bearing facts:
  1. σ = 1 reproduces BoTorch's stock probit likelihood exactly (the scaling is a
     strict generalization, not a reimplementation).
  2. Inflating one edge's σ monotonically withdraws belief from that comparison,
     through the *posterior over f* — i.e. the scaled D reaches the Laplace fit,
     not just the reported probability.
  3. Held-out log-probabilities stay finite even when the model is confidently
     wrong (log_ndtr, not log(prob)).
  4. The frozen kernel really is frozen, and survives hyperparameters that sit
     on the constraint boundary.
"""

import math

import numpy as np
import pytest
import torch
from botorch.models import PairwiseGP
from botorch.models.pairwise_gp import PairwiseProbitLikelihood

from weighted_gp import (
    LAMBDA_RANK3,
    ScaledProbitLikelihood,
    SIGMA_BASE,
    SIGMA_MAX,
    sigma_from_weights,
    _clamp_to_constraint,
    _frozen_covar_module,
    fit_kernel_hyperparameters,
    fit_weighted_pairwise_gp,
    laplace_model,
    predict_pair_probabilities,
)


# A monotone-in-x latent: node k at x=0.1*k should have utility increasing in k.
def _toy_problem(n=5):
    X = torch.linspace(0.0, 1.0, n, dtype=torch.float64).reshape(-1, 1)
    comps = torch.tensor([[i + 1, i] for i in range(n - 1)], dtype=torch.long)
    return X, comps


def _hypers(X, comps):
    return fit_kernel_hyperparameters(X, comps, seed=0)


# --------------------------------------------------------------------------- #
# ScaledProbitLikelihood
# --------------------------------------------------------------------------- #

def test_sigma_one_reproduces_stock_likelihood_exactly():
    X, comps = _toy_problem()
    h = _hypers(X, comps)
    scaled = laplace_model(X, comps, torch.ones(comps.shape[0], dtype=torch.float64), h)
    stock = PairwiseGP(X, comps, covar_module=_frozen_covar_module(h, 1))
    stock.eval()
    with torch.no_grad():
        u_scaled = scaled.posterior(X).mean.reshape(-1)
        u_stock = stock.posterior(X).mean.reshape(-1)
    assert torch.allclose(u_scaled, u_stock, atol=1e-9)


def test_scaled_likelihood_is_a_pairwise_probit():
    assert issubclass(ScaledProbitLikelihood, PairwiseProbitLikelihood)


def test_inflating_one_edge_sigma_withdraws_its_influence():
    """A single contradictory edge, downweighted, should stop bending the latent.

    Edges 0..3 say utility increases with x; edge 4 (the liar) says node 0 beats
    node 4. With every edge trusted the liar flattens f; inflating only the
    liar's σ restores the monotone latent.
    """
    X, _ = _toy_problem()
    comps = torch.tensor([[1, 0], [2, 1], [3, 2], [4, 3], [0, 4]], dtype=torch.long)
    h = _hypers(X, comps)

    trusted = laplace_model(X, comps, torch.ones(5, dtype=torch.float64), h)
    liar_down = laplace_model(
        X, comps, torch.tensor([1, 1, 1, 1, 1e3], dtype=torch.float64), h
    )
    with torch.no_grad():
        gap_trusted = float(trusted.posterior(X).mean.reshape(-1)[4]
                            - trusted.posterior(X).mean.reshape(-1)[0])
        gap_down = float(liar_down.posterior(X).mean.reshape(-1)[4]
                         - liar_down.posterior(X).mean.reshape(-1)[0])
    assert gap_down > gap_trusted          # monotone latent recovered


def test_sigma_monotonically_controls_belief():
    """Larger σ on an edge -> its predicted P(winner) moves toward 0.5."""
    X, comps = _toy_problem(n=4)
    h = _hypers(X, comps)
    pair = torch.tensor([[3, 0]])
    probs = []
    for s in (0.5, 1.0, 5.0, 50.0):
        sigma = torch.full((comps.shape[0],), s, dtype=torch.float64)
        m = laplace_model(X, comps, sigma, h)
        # score the trained edge at its own σ
        p = predict_pair_probabilities(m, X, pair, sigma=s).prob[0]
        probs.append(p)
    # all favour the winner, and belief is non-increasing as σ grows
    assert all(p >= 0.5 for p in probs)
    assert probs[0] >= probs[1] >= probs[2] >= probs[3]
    assert probs[-1] == pytest.approx(0.5, abs=0.05)


def test_rejects_nonpositive_or_nonfinite_sigma():
    with pytest.raises(ValueError):
        ScaledProbitLikelihood(torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError):
        ScaledProbitLikelihood(torch.tensor([1.0, -1.0]))
    with pytest.raises(ValueError):
        ScaledProbitLikelihood(torch.tensor([1.0, float("inf")]))


def test_sigma_length_mismatch_raises_on_use():
    X, comps = _toy_problem()                 # 4 comparisons
    like = ScaledProbitLikelihood(torch.ones(3, dtype=torch.float64))
    with pytest.raises(ValueError, match="comparison rows"):
        PairwiseGP(X, comps, likelihood=like)


# --------------------------------------------------------------------------- #
# "Signature B" guards — the weighted fit must actually respond to the weights.
#
# The canonical two-edge probe: "x=0.1 loses to x=0.5". At full trust (w=1) the
# posterior mean at 0.1 must sit clearly below the mean at 0.5; when that edge is
# down-weighted (w=0.01, sigma_e=100) the gap must shrink toward zero. A failure
# of the w=1 case means sigma_e is entering the probit on the wrong side or the
# weights are misaligned to the comparisons; a failure of the w=0.01 case means
# the weights are being ignored. These run against fit_weighted_pairwise_gp —
# the exact function the tree-building loop calls — not a bespoke fit.
# --------------------------------------------------------------------------- #

def _weighted_gap(X, comps, sigma, query):
    """mean(query[1]) - mean(query[0]) after a weighted joint fit."""
    model = fit_weighted_pairwise_gp(
        X, comps, torch.as_tensor(sigma, dtype=torch.float64),
        run_seed=0, round_idx=0,
    )
    assert model is not None, "weighted fit failed (would leave a stale model in the loop)"
    with torch.no_grad():
        m = model.posterior(query).mean.reshape(-1)
    return float(m[1] - m[0])


def test_full_trust_depresses_the_loser_and_downweighting_shrinks_the_gap():
    # Two edges, both "x=0.5 beats x=0.1"  (winner=node1@0.5, loser=node0@0.1).
    X = torch.tensor([[0.1], [0.5]], dtype=torch.float64)
    comps = torch.tensor([[1, 0], [1, 0]], dtype=torch.long)
    query = torch.tensor([[0.1], [0.5]], dtype=torch.float64)

    gap_full = _weighted_gap(X, comps, [1.0, 1.0], query)        # w = 1
    gap_down = _weighted_gap(X, comps, [100.0, 100.0], query)    # w = 0.01

    # w = 1: mean(0.1) is clearly below mean(0.5).
    assert gap_full > 1.0, f"full-trust gap too small ({gap_full:.3f}); sigma_e not entering the fit"
    # Down-weighting withdraws belief: the gap shrinks substantially toward 0.
    assert 0.0 <= gap_down < 0.25 * gap_full


def test_weights_are_indexed_by_edge_not_node():
    """Two contradictory edges on the same pair. Down-weighting one must let the
    *other* win — and flipping which edge we trust must flip the posterior. A
    node-indexed (misaligned) sigma would not produce this clean sign flip."""
    X = torch.tensor([[0.3], [0.7]], dtype=torch.float64)
    comps = torch.tensor([[1, 0],    # edge 0: 0.7 ≻ 0.3
                          [0, 1]],    # edge 1: 0.3 ≻ 0.7
                         dtype=torch.long)
    query = torch.tensor([[0.3], [0.7]], dtype=torch.float64)

    trust_edge0 = _weighted_gap(X, comps, [1.0, 100.0], query)   # believe 0.7 ≻ 0.3
    trust_edge1 = _weighted_gap(X, comps, [100.0, 1.0], query)   # believe 0.3 ≻ 0.7

    assert trust_edge0 > 0.0        # 0.7 ends up higher
    assert trust_edge1 < 0.0        # 0.3 ends up higher
    assert trust_edge0 == pytest.approx(-trust_edge1, rel=0.2)   # symmetric flip


def test_downweighting_a_grown_log_isolates_the_target_edge():
    """After the log grows, sigma must still align edge-for-edge. Edge 0 and
    edge 3 make opposite claims about the same pair (0.05 vs 0.95); whichever we
    trust must set the posterior's sign on that pair. The magnitude is modest
    (a single trusted comparison), so the robust guarantee is the *sign flip*,
    not a fixed gap — a node-indexed sigma would break it."""
    X = torch.tensor([[0.05], [0.4], [0.6], [0.95]], dtype=torch.float64)
    comps = torch.tensor(
        [[3, 0],          # edge 0: 0.95 ≻ 0.05
         [1, 2], [2, 1],  # contradictory noise on the middle pair (0.4 vs 0.6)
         [0, 3]],         # edge 3: 0.05 ≻ 0.95  (opposite of edge 0)
        dtype=torch.long,
    )
    query = torch.tensor([[0.05], [0.95]], dtype=torch.float64)

    trust_edge0 = _weighted_gap(X, comps, [1.0, 1e3, 1e3, 1e3], query)
    trust_edge3 = _weighted_gap(X, comps, [1e3, 1e3, 1e3, 1.0], query)

    assert trust_edge0 > 0.0, "trusting edge 0 (0.95 ≻ 0.05) did not raise 0.95"
    assert trust_edge3 < 0.0, "trusting edge 3 (0.05 ≻ 0.95) did not raise 0.05"


# --------------------------------------------------------------------------- #
# predict_pair_probabilities
# --------------------------------------------------------------------------- #

def test_prediction_shapes_and_probability_range():
    X, comps = _toy_problem()
    h = _hypers(X, comps)
    m = laplace_model(X, comps, torch.ones(comps.shape[0], dtype=torch.float64), h)
    pairs = torch.tensor([[4, 0], [3, 1], [2, 2]])
    pred = predict_pair_probabilities(m, X, pairs, sigma=SIGMA_BASE)
    for arr in (pred.prob, pred.log_prob, pred.mu_d, pred.var_d):
        assert arr.shape == (3,)
    assert np.all((pred.prob >= 0) & (pred.prob <= 1))
    assert np.all(pred.var_d >= 0)


def test_log_prob_finite_when_confidently_wrong():
    """A confidently-wrong held-out edge must give a finite log-prob, not -inf,
    or the mean held-out log-likelihood objective would collapse."""
    X, comps = _toy_problem()
    h = _hypers(X, comps)
    m = laplace_model(X, comps, torch.ones(comps.shape[0], dtype=torch.float64), h)
    # Ask about the *reversed*, wrong direction with a tiny σ -> P ≈ 0.
    wrong = torch.tensor([[0, 4]])
    pred = predict_pair_probabilities(m, X, wrong, sigma=1e-3)
    assert np.isfinite(pred.log_prob).all()
    assert pred.prob[0] < 0.5


def test_scalar_and_vector_sigma_agree():
    X, comps = _toy_problem()
    h = _hypers(X, comps)
    m = laplace_model(X, comps, torch.ones(comps.shape[0], dtype=torch.float64), h)
    pairs = torch.tensor([[4, 0], [3, 1]])
    a = predict_pair_probabilities(m, X, pairs, sigma=2.0).prob
    b = predict_pair_probabilities(m, X, pairs, sigma=np.array([2.0, 2.0])).prob
    assert np.allclose(a, b)


def test_larger_sigma_flattens_held_out_probability():
    X, comps = _toy_problem()
    h = _hypers(X, comps)
    m = laplace_model(X, comps, torch.ones(comps.shape[0], dtype=torch.float64), h)
    pair = torch.tensor([[4, 0]])
    p_small = predict_pair_probabilities(m, X, pair, sigma=0.5).prob[0]
    p_large = predict_pair_probabilities(m, X, pair, sigma=20.0).prob[0]
    assert 0.5 <= p_large < p_small


def test_empty_pairs_returns_empty():
    X, comps = _toy_problem()
    h = _hypers(X, comps)
    m = laplace_model(X, comps, torch.ones(comps.shape[0], dtype=torch.float64), h)
    pred = predict_pair_probabilities(m, X, torch.zeros((0, 2), dtype=torch.long), sigma=1.0)
    assert pred.prob.shape == (0,)


def test_variance_uses_joint_not_independent_posterior():
    """var_d must be v_w + v_l − 2·cov, which for correlated points is strictly
    smaller than the independent sum v_w + v_l."""
    X, comps = _toy_problem()
    h = _hypers(X, comps)
    m = laplace_model(X, comps, torch.ones(comps.shape[0], dtype=torch.float64), h)
    pair = torch.tensor([[4, 0]])
    pred = predict_pair_probabilities(m, X, pair, sigma=1.0)
    with torch.no_grad():
        flat = X[pair.reshape(-1)]
        cov = m.posterior(flat).distribution.covariance_matrix
    independent = float(cov[0, 0] + cov[1, 1])
    assert pred.var_d[0] < independent      # joint cov subtracts 2*cov(w,l) > 0


# --------------------------------------------------------------------------- #
# Frozen kernel
# --------------------------------------------------------------------------- #

def test_frozen_covar_module_pins_and_freezes():
    h = {"lengthscale": [0.37], "outputscale": 1.2}
    covar = _frozen_covar_module(h, 1)
    assert float(covar.base_kernel.lengthscale.reshape(-1)[0]) == pytest.approx(0.37, abs=1e-6)
    assert float(covar.outputscale) == pytest.approx(1.2, abs=1e-6)
    assert all(not p.requires_grad for p in covar.parameters())


@pytest.mark.parametrize("outputscale", [10.0, 10.5, 0.1, 0.05, 1e-6])
def test_frozen_covar_module_survives_boundary_hyperparameters(outputscale):
    """A fitted value can land on/just past a constraint bound; assigning it back
    must not raise (regression: the sigmoid transform saturates near the bound)."""
    covar = _frozen_covar_module({"lengthscale": [0.3], "outputscale": outputscale}, 1)
    assert torch.isfinite(covar.outputscale).all()


def test_clamp_to_constraint_leaves_interior_values_untouched():
    covar = _frozen_covar_module({"lengthscale": [0.3], "outputscale": 1.0}, 1)
    c = covar.raw_outputscale_constraint
    assert float(_clamp_to_constraint(1.0, c)) == pytest.approx(1.0, abs=1e-6)


def test_fit_kernel_hyperparameters_returns_constrained_values():
    X, comps = _toy_problem()
    h = fit_kernel_hyperparameters(X, comps, seed=0)
    assert set(h) == {"lengthscale", "outputscale"}
    assert 0.05 <= h["lengthscale"][0] <= 2.0
    assert 0.1 <= h["outputscale"] <= 10.0


def test_laplace_model_is_in_eval_mode():
    X, comps = _toy_problem()
    h = _hypers(X, comps)
    m = laplace_model(X, comps, torch.ones(comps.shape[0], dtype=torch.float64), h)
    assert not m.training


# --------------------------------------------------------------------------- #
# lambda — precision correction for ranking-derived edges (stage 5)
# --------------------------------------------------------------------------- #

def test_lambda_one_is_an_exact_no_op():
    w = np.array([1.0, 0.5, 0.25, 0.1, 1e-6])
    assert np.array_equal(sigma_from_weights(w), sigma_from_weights(w, lam=1.0))


def test_lambda_scales_sigma_uniformly_below_the_ceiling():
    w = np.array([1.0, 0.5, 0.25])
    lam = LAMBDA_RANK3
    assert np.allclose(sigma_from_weights(w, lam=lam),
                       lam * sigma_from_weights(w))


@pytest.mark.parametrize("lam", [1.0, 1.1, LAMBDA_RANK3, 2.0, 10.0])
def test_sigma_is_monotone_increasing_in_lambda(lam):
    w = np.array([1.0, 0.5, 0.25])
    assert np.all(sigma_from_weights(w, lam=lam) >= sigma_from_weights(w))


def test_lambda_rank3_matches_plackett_luce_degrees_of_freedom():
    """3 edges at precision 1/lambda^2 must equal 2 edges' worth of information."""
    assert LAMBDA_RANK3 == pytest.approx(math.sqrt(1.5))
    assert 3 / LAMBDA_RANK3 ** 2 == pytest.approx(2.0)


def test_sigma_max_clamp_still_binds_at_large_lambda():
    w = np.array([1e-6])
    assert sigma_from_weights(w, lam=1e6)[0] == SIGMA_MAX


def test_lambda_rejects_non_positive_and_non_finite():
    w = np.array([1.0])
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sigma_from_weights(w, lam=bad)


def test_lambda_pulls_pair_probabilities_toward_one_half():
    """Larger lambda = less confident model, which is what the correction means."""
    X = torch.tensor([[0.2], [0.8]], dtype=torch.float64)
    comps = torch.tensor([[1, 0]], dtype=torch.long)

    probs = []
    for lam in (1.0, LAMBDA_RANK3, 4.0):
        sigma = torch.as_tensor(sigma_from_weights(np.array([1.0]), lam=lam),
                                dtype=torch.float64)
        model = fit_weighted_pairwise_gp(X, comps, sigma, run_seed=0, round_idx=0)
        pred = predict_pair_probabilities(model, X, comps, sigma=sigma)
        probs.append(float(np.asarray(pred.prob).reshape(-1)[0]))

    assert probs[0] > probs[1] > probs[2] > 0.5, probs
