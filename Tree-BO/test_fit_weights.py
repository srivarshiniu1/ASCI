"""Phase 5 tests — the weight-fitting harness.

Two layers:

  * Fast, deterministic unit tests for the fold machinery, the objective, the
    parameter spaces, tracing, the optimizer fallback, and JSON output.

  * One slow integration test — the Task-2 recovery test — that generates
    synthetic preference data with a *known* weight function and asks whether the
    harness recovers it.

    Recovery is asserted only where the objective actually identifies something.
    Held-out preference log-likelihood does **not** pin the ground-truth weight
    *vector*: its global scale is a free likelihood temperature (rescaling every
    weight is indistinguishable from rescaling σ_base), and the topological and
    spatial channels are confounded because they are correlated in a tree. What
    the objective *does* identify, and what the test asserts:

      (a) in a regime where foreign edges are genuinely noisier, the fitted
          weights beat uniform on held-out log-likelihood, and their shape is
          positively rank-correlated with the ground truth;
      (b) in a regime where every edge is equally informative, weighting buys
          much less — the fit's advantage over uniform shrinks sharply. This is
          the no-collapse check, expressed as a contrast rather than as a bound
          on the weight spread (the spread is uninformative once β → 0 and the
          spatial term carries the decay).

    See the module docstring of ``fit_weights`` for why σ_e — not σ_base — is
    used in the held-out probit; without it, even (a) fails.
"""

import json

import numpy as np
import pytest
import torch
from scipy.special import ndtr

import fit_weights
from branch_tree import Edge, Tree
from weights import ExpProductWeight, LineageOnlyWeight, UniformWeight
from fit_weights import (
    FORWARD_CHAINING,
    STRATIFIED,
    Fold,
    HoldoutEvaluator,
    SPECS,
    _Traced,
    build_folds,
    edge_stratum,
    fit_weight_function,
    forward_chaining_folds,
    stratified_folds,
    stratum_counts,
)


# --------------------------------------------------------------------------- #
# A small chronological tree, built round by round like the real BO loop.
#   round r: the active node spawns 3 children; the round emits the 3 pairwise
#   comparisons among them; the best-latent child becomes active.
# --------------------------------------------------------------------------- #

def _latent(x: float) -> float:
    return 3.0 * (-4.0 * (x - 0.75) ** 2 + 1.0)


def build_chronological(seed=0, n_rounds=8, n_children=3, backtrack_at=5):
    rng = np.random.default_rng(seed)
    t = Tree()
    root = t.add_node((0.5,), None)
    active = root
    rounds = []
    for r in range(1, n_rounds + 1):
        if r == backtrack_at and len(rounds) > 1:
            active = rounds[1][0]                    # jump back onto an old parent
        kids = [t.add_node((float(rng.uniform(0.03, 0.97)),), active) for _ in range(n_children)]
        rounds.append((active, kids, r))
        active = max(kids, key=lambda n: _latent(t.node(n).x[0]))
    t.set_active(active)
    return t, rounds, rng


def emit_edges(t, rounds, rng, weight_of):
    """Realize preference edges; ``weight_of(node_id, d_topo) -> w`` sets the noise."""
    edges = []
    for _parent, kids, r in rounds:
        for a in range(len(kids)):
            for b in range(a + 1, len(kids)):
                i, j = kids[a], kids[b]
                d = t.d_topo(Edge(i, j, r))
                D = _latent(t.node(i).x[0]) - _latent(t.node(j).x[0])
                pa = ndtr(D * weight_of(i, d) / np.sqrt(2))
                pb = ndtr(-D * weight_of(j, d) / np.sqrt(2))
                win, lose = (i, j) if rng.random() < pa / (pa + pb) else (j, i)
                edges.append(t.add_edge(win, lose, r))
    return edges


BETA_TRUE, GAMMA_TRUE = 0.7, 1.0

#: Lengthscale of the reference kernel handed to ``sigma_for``. The generator
#: no longer uses it — δ is exogenous and reads no kernel — but every weight
#: still takes a ``model`` argument, so the folds need one to pass. Not a weight
#: parameter — ``ell_trust`` is gone;
#: this is the *data-generating* GP's belief, which the fit sees through the
#: kernel it is handed rather than estimating.
ELL_REF = 0.30


def _reference_kernel(dim: int):
    """The kernel behind the synthetic ρ̂, pinned so generator and fit agree."""
    from baseline import _make_covar_module

    k = _make_covar_module(dim)
    k.base_kernel.lengthscale = torch.as_tensor([ELL_REF] * dim, dtype=torch.float64)
    return k


def _topological_weight_of(t):
    """Ground-truth ``w`` under the shipped form, for one node at distance ``d``.

    Mirrors ``ExpProductWeight`` in its default ``spatial_mode="l1"`` exactly —
    ``exp(-β·d·δ^γ)`` with δ the normalized L1 distance to ``x_B`` — so the
    recovery test is measuring whether the fit finds the parameters that
    generated the data, not whether two different formulas happen to rank edges
    alike.

    It used to mirror the ρ̂ form, which is now the ``spatial_mode="kernel"``
    ablation. Leaving it there would have meant fitting one model to data drawn
    from another and reporting the rank correlation between them as recovery —
    which the thresholds are loose enough to have accepted, since both forms
    decay with distance. That is the failure mode this docstring's last
    sentence was already warning about.
    """
    x_B = np.array(t.node(t.active).x)

    def w(nid, d):
        x = np.array(t.node(nid).x)
        delta = float(np.mean(np.abs(x - x_B)))
        return max(np.exp(-BETA_TRUE * d * delta ** GAMMA_TRUE), 1e-6)

    return w


# --------------------------------------------------------------------------- #
# Folds
# --------------------------------------------------------------------------- #

def test_edge_stratum_splits_on_lineage_membership():
    t, rounds, rng = build_chronological(seed=1)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    for e in edges:
        expected = (fit_weights.LINEAGE if t.is_lineage_edge(e)
                    else fit_weights.FOREIGN)
        assert edge_stratum(t, e) == expected


def test_edge_stratum_agrees_with_d_topo_because_the_metric_guarantees_it():
    """The stratum split and ``d_topo == 0`` are now the same question.

    They used to be different ones, and this test used to assert they diverged
    on this very fixture: ``d_topo`` counted branch points between the active
    node and the edge's anchor, so a fork the run made after the fact could push
    an ancestor-anchored edge above zero, and a just-abandoned subtree could sit
    at zero. ``Tree.d_topo`` now short-circuits on ``is_lineage_edge``, so the
    strata cannot drift from the weights whichever of the two a future caller
    reaches for.

    Kept as an equality rather than deleted: it is the one place the fit's
    stratification is pinned to the metric, and if someone reintroduces an
    independent d_topo the folds would silently stratify on a different set
    than the weights use.
    """
    t, rounds, rng = build_chronological(seed=1)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    assert edges, "fixture must produce edges"
    for e in edges:
        assert (t.d_topo(e) == 0) == t.is_lineage_edge(e)
        expected = (fit_weights.LINEAGE if t.d_topo(e) == 0
                    else fit_weights.FOREIGN)
        assert edge_stratum(t, e) == expected


def test_forward_chaining_folds_never_leak_the_future():
    t, rounds, rng = build_chronological(seed=2)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    folds = forward_chaining_folds(t, edges, min_train_rounds=2)
    assert folds
    for f in folds:
        train_rounds = {edges[i].round for i in f.train}
        held_rounds = {edges[i].round for i in f.holdout}
        assert len(held_rounds) == 1                       # one target round
        assert max(train_rounds) < min(held_rounds)        # strictly in the past
        assert not (set(f.train) & set(f.holdout))         # disjoint indices


def test_forward_chaining_windows_expand():
    t, rounds, rng = build_chronological(seed=2)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    folds = forward_chaining_folds(t, edges, min_train_rounds=2)
    sizes = [len(f.train) for f in folds]
    assert sizes == sorted(sizes)
    assert len(set(sizes)) == len(sizes)                   # strictly growing


def test_forward_chaining_max_folds_keeps_the_latest():
    t, rounds, rng = build_chronological(seed=2)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    everything = forward_chaining_folds(t, edges, min_train_rounds=2)
    limited = forward_chaining_folds(t, edges, min_train_rounds=2, max_folds=2)
    assert len(limited) == 2
    assert [f.label for f in limited] == [f.label for f in everything[-2:]]


def test_forward_chaining_needs_enough_rounds():
    t = Tree()
    r = t.add_node((0.5,), None)
    a = t.add_node((0.4,), r)
    b = t.add_node((0.6,), r)
    e = [t.add_edge(a, b, round=1)]
    with pytest.raises(ValueError, match="distinct rounds"):
        forward_chaining_folds(t, e, min_train_rounds=2)


def test_stratified_split_is_deterministic_and_covers_both_strata():
    t, rounds, rng = build_chronological(seed=3)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    f1 = stratified_folds(t, edges, holdout_frac=0.25, seed=7)[0]
    f2 = stratified_folds(t, edges, holdout_frac=0.25, seed=7)[0]
    assert f1.holdout == f2.holdout                        # deterministic in seed
    counts = stratum_counts(t, edges, [f1])
    assert counts[fit_weights.LINEAGE]["holdout"] >= 1
    assert counts[fit_weights.FOREIGN]["holdout"] >= 1


def test_stratified_different_seeds_differ():
    t, rounds, rng = build_chronological(seed=3)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    a = stratified_folds(t, edges, seed=1)[0].holdout
    b = stratified_folds(t, edges, seed=2)[0].holdout
    assert a != b


def test_stratified_holdout_frac_bounds():
    t, rounds, rng = build_chronological(seed=3)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            stratified_folds(t, edges, holdout_frac=bad)


def test_fold_rejects_leak_and_empty():
    with pytest.raises(ValueError, match="leak"):
        Fold(train=(0, 1), holdout=(1, 2), label="x")
    with pytest.raises(ValueError, match="no training"):
        Fold(train=(), holdout=(0,), label="x")
    with pytest.raises(ValueError, match="no held-out"):
        Fold(train=(0,), holdout=(), label="x")


# --------------------------------------------------------------------------- #
# Objective
# --------------------------------------------------------------------------- #

def _evaluator(seed=4, exam=FORWARD_CHAINING, **kw):
    t, rounds, rng = build_chronological(seed=seed)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    folds = build_folds(t, edges, exam, seed=seed)
    return t, edges, HoldoutEvaluator(t, edges, folds, seed=seed, **kw)


def test_score_reports_ll_accuracy_and_count():
    _, _, ev = _evaluator()
    score = ev(ExpProductWeight(beta=BETA_TRUE, gamma=GAMMA_TRUE))
    assert score.n_holdout > 0
    assert len(score.per_fold) == len(ev.folds)
    assert -5.0 < score.mean_log_likelihood <= 0.0
    assert 0.0 <= score.accuracy <= 1.0


def test_uniform_weight_leaves_stock_likelihood():
    """Uniform weights => σ_e = σ_base for every edge; a sanity anchor."""
    _, _, ev = _evaluator()
    sigma = ev.sigma_for(UniformWeight(), ev.edges, _reference_kernel(1))
    assert torch.allclose(sigma, torch.full_like(sigma, ev.sigma_base))


def test_holdout_sigma_edge_vs_base_differ():
    _, edges, ev_edge = _evaluator(holdout_sigma="edge")
    t, _, ev_base = _evaluator(holdout_sigma="base")
    w = ExpProductWeight(beta=BETA_TRUE, gamma=GAMMA_TRUE)
    assert ev_edge(w).mean_log_likelihood != pytest.approx(ev_base(w).mean_log_likelihood)


def test_evaluator_rejects_bad_holdout_sigma():
    t, rounds, rng = build_chronological(seed=4)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    folds = build_folds(t, edges, FORWARD_CHAINING, seed=0)
    with pytest.raises(ValueError, match="holdout_sigma"):
        HoldoutEvaluator(t, edges, folds, holdout_sigma="nonsense")


def test_hypers_property_is_last_fold():
    _, _, ev = _evaluator()
    assert set(ev.hypers) == {"lengthscale", "outputscale"}


# --------------------------------------------------------------------------- #
# Parameter spaces
# --------------------------------------------------------------------------- #

def test_param_spec_build_describe_roundtrip():
    for spec in SPECS.values():
        theta = spec.x0
        fn = spec.build(theta)
        desc = spec.describe(theta)
        assert set(desc) == set(spec.param_names)
        # describe should agree with the built weight function's own params
        for k, v in desc.items():
            assert fn.params[k] == pytest.approx(v)


@pytest.mark.parametrize("name", list(SPECS))
def test_boxes_contain_the_uniform_weight(name):
    """'weighting does not help' must be reachable inside the box, so a fit is
    never forced to weight. At one corner the induced weights must be ~1."""
    spec = SPECS[name]
    t, rounds, rng = build_chronological(seed=5)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    x_B = t.node(t.active).x
    # Keyed on the box's shape, not on one spec's name: both exp-product specs
    # (l1 and kernel) take the same 2-D corner, and a name test silently sent
    # the kernel one down the 3-parameter sigmoid branch.
    if spec.dim == 2:
        theta = np.array([spec.lower[0], spec.lower[1]])   # β→0, γ→0
    else:
        theta = np.array([spec.lower[0], spec.lower[1], spec.upper[2]])  # η→0, bias→large
    w = spec.build(theta)(edges, x_B, t, _reference_kernel(len(x_B)))
    # σ_e = σ_base / w, so w > 0.98 means at most ~2% noise inflation: uniform
    # for all practical purposes. (β→0 and γ→0 each reach it independently; the
    # box's lower corner takes both, so this is comfortably inside.)
    assert np.all(w > 0.98)


# --------------------------------------------------------------------------- #
# Tracing and optimizer plumbing
# --------------------------------------------------------------------------- #

def test_traced_records_history_and_returns_negative_ll():
    spec = SPECS["exp_product"]
    _, _, ev = _evaluator()
    traced = _Traced(spec, ev)
    val = traced(spec.x0)
    assert len(traced.history) == 1
    assert traced.history[0]["failed"] is False
    assert val == pytest.approx(-traced.history[0]["mean_log_likelihood"])


def test_traced_penalizes_a_failing_objective():
    spec = SPECS["exp_product"]

    class Boom:
        def __call__(self, weight_fn):
            raise RuntimeError("laplace blew up")

    traced = _Traced(spec, Boom())
    val = traced(spec.x0)
    assert val == fit_weights._PENALTY
    assert traced.history[0]["failed"] is True
    assert traced.history[0]["mean_log_likelihood"] is None


def test_traced_clips_to_the_box():
    spec = SPECS["exp_product"]
    _, _, ev = _evaluator()
    traced = _Traced(spec, ev)
    traced(spec.upper + 10.0)                              # way outside
    p = traced.history[0]["params"]
    assert p["beta"] == pytest.approx(float(np.exp(spec.upper[0])))


def test_fallback_optimizer_runs_when_cma_absent(monkeypatch):
    """With cma unavailable, 'auto' must resolve to grid + Nelder-Mead."""
    monkeypatch.setattr(fit_weights, "HAS_CMA", False)
    t, rounds, rng = build_chronological(seed=6)
    edges = emit_edges(t, rounds, rng, _topological_weight_of(t))
    res = fit_weight_function(
        "exp_product", t, exam=FORWARD_CHAINING, seed=0,
        max_evals=40, optimizer="auto", cross_exam=False,
    )
    assert res.optimizer == "grid_nelder_mead"
    assert res.history


def test_requesting_cma_without_it_errors(monkeypatch):
    monkeypatch.setattr(fit_weights, "HAS_CMA", False)
    t, rounds, rng = build_chronological(seed=6)
    emit_edges(t, rounds, rng, _topological_weight_of(t))
    with pytest.raises(RuntimeError, match="cma is not installed"):
        fit_weight_function("exp_product", t, optimizer="cma", cross_exam=False)


# --------------------------------------------------------------------------- #
# Public entry point, errors, and output
# --------------------------------------------------------------------------- #

def test_unknown_weight_exam_optimizer_raise():
    t, rounds, rng = build_chronological(seed=6)
    emit_edges(t, rounds, rng, _topological_weight_of(t))
    with pytest.raises(KeyError):
        fit_weight_function("nope", t)
    with pytest.raises(ValueError, match="unknown exam"):
        fit_weight_function("exp_product", t, exam="weird", cross_exam=False)
    with pytest.raises(ValueError, match="unknown optimizer"):
        fit_weight_function("exp_product", t, optimizer="weird", cross_exam=False)


def test_fit_result_saves_json_without_the_weight_fn(tmp_path):
    t, rounds, rng = build_chronological(seed=6)
    emit_edges(t, rounds, rng, _topological_weight_of(t))
    res = fit_weight_function(
        "exp_product", t, seed=0, max_evals=40, optimizer="grid_nelder_mead",
        cross_exam=False, out_dir=tmp_path,
    )
    path = tmp_path / "weight_fit_exp_product_forward_chaining_seed0.json"
    assert path.exists()
    loaded = json.loads(path.read_text())
    assert "weight_fn" not in loaded
    assert set(loaded["params"]) == {"beta", "gamma"}
    assert "uniform" in loaded["baselines"]
    assert loaded["holdout"]["n_holdout"] > 0


def test_cross_exam_scores_the_other_exam():
    t, rounds, rng = build_chronological(seed=6)
    emit_edges(t, rounds, rng, _topological_weight_of(t))
    res = fit_weight_function(
        "exp_product", t, exam=FORWARD_CHAINING, seed=0, max_evals=40,
        optimizer="grid_nelder_mead", cross_exam=True,
    )
    assert res.cross_exam["exam"] == STRATIFIED
    assert "fitted" in res.cross_exam and "uniform" in res.cross_exam


# --------------------------------------------------------------------------- #
# Task-2 recovery test (slow integration)
# --------------------------------------------------------------------------- #

def _fit_and_measure(regime, seed, max_evals=140):
    """Fit exp_product on synthetic data from ``regime``; return the diagnostics
    the recovery assertions need."""
    t, rounds, rng = build_chronological(seed=seed, n_rounds=11, n_children=4)
    if regime == "topological":
        weight_of = _topological_weight_of(t)
        w_true = ExpProductWeight(beta=BETA_TRUE, gamma=GAMMA_TRUE)(
            list(t.edges) or [], t.node(t.active).x, t,
            _reference_kernel(len(t.node(t.active).x)),
        )
    else:  # shared: every edge equally informative
        weight_of = lambda nid, d: 1.0
        w_true = None
    edges = emit_edges(t, rounds, rng, weight_of)
    x_B = t.node(t.active).x
    if w_true is None:
        w_true = np.ones(len(edges))
    else:
        w_true = ExpProductWeight(beta=BETA_TRUE, gamma=GAMMA_TRUE)(
            edges, x_B, t, _reference_kernel(len(x_B))
        )

    res = fit_weight_function(
        "exp_product", t, exam=FORWARD_CHAINING, seed=seed,
        max_evals=max_evals, max_folds=8, cross_exam=False,
    )
    w_fit = res.weight_fn(edges, x_B, t, _reference_kernel(len(x_B)))
    fit_ll = res.holdout["mean_log_likelihood"]
    uni_ll = res.baselines["uniform"]["mean_log_likelihood"]
    if w_true.std() > 1e-12:
        spearman = float(np.corrcoef(np.argsort(np.argsort(w_fit)),
                                     np.argsort(np.argsort(w_true)))[0, 1])
    else:
        spearman = float("nan")
    return {"fit_ll": fit_ll, "uni_ll": uni_ll, "advantage": fit_ll - uni_ll,
            "spearman": spearman}


@pytest.mark.slow
def test_recovers_identifiable_structure_across_regimes():
    """The Task-2 recovery claim, restricted to what held-out preference LL can
    actually identify (see module docstring).

    Thresholds are calibrated with wide slack against an 8-seed sweep:
    topological advantage ran +0.015..+0.09 (mean +0.05) and Spearman
    +0.20..+0.71 (mean +0.45); the shared advantage ran ≈0..+0.04 (mean +0.02).
    """
    seeds = [30, 31, 32, 33, 34]
    topo = [_fit_and_measure("topological", s) for s in seeds]
    shared = [_fit_and_measure("shared", s) for s in seeds]

    topo_adv = np.array([r["advantage"] for r in topo])
    topo_sp = np.array([r["spearman"] for r in topo])
    shared_adv = np.array([r["advantage"] for r in shared])

    # (a) Weighting genuinely helps when foreign edges are noisier ...
    assert np.mean(topo_adv) > 0.01
    assert np.all(topo_adv > -0.01)                        # never materially hurts
    # ... and the fitted weights recover the ground-truth shape, in rank.
    assert np.mean(topo_sp) > 0.30
    assert np.all(topo_sp > 0.0)                           # always positively correlated

    # (b) No-collapse: when every edge is equally informative, weighting buys
    # much less. The advantage is a fraction of the topological one.
    assert np.mean(shared_adv) < np.mean(topo_adv)
    assert np.mean(shared_adv) < 0.5 * np.mean(topo_adv)


# --------------------------------------------------------------------------- #
# lambda — precision correction for ranking-derived edges (stage 5)
# --------------------------------------------------------------------------- #

def test_evaluator_lambda_defaults_to_a_no_op():
    """Every pre-existing evaluation must be unchanged by the new parameter.

    Asserted on one evaluator with ``lam`` swapped in place, not on two built
    separately: each construction refits its own per-fold kernel hyperparameters.
    The exact half of the claim is on ``sigma_for``, which is closed-form and
    deterministic; the score itself is only reproducible to ~1e-12 because the
    Laplace fit is not bit-stable even across two calls on the same object, so it
    is compared approximately.
    """
    _, _, ev = _evaluator()
    wf = ExpProductWeight(beta=BETA_TRUE, gamma=GAMMA_TRUE)
    kernel = _reference_kernel(1)
    assert ev.lam == 1.0

    exact = ev.sigma_for(wf, ev.edges, kernel)
    ev.lam = 1.0
    assert torch.equal(ev.sigma_for(wf, ev.edges, kernel), exact)

    before = ev(wf)
    after = ev(wf)
    assert after.mean_log_likelihood == pytest.approx(before.mean_log_likelihood)
    assert after.accuracy == before.accuracy
    assert after.n_holdout == before.n_holdout


def test_evaluator_lambda_scales_sigma():
    _, _, ev = _evaluator(lam=fit_weights.LAMBDA_RANK3)
    _, _, ev1 = _evaluator()
    kernel = _reference_kernel(1)
    s_lam = ev.sigma_for(UniformWeight(), ev.edges, kernel)
    s_one = ev1.sigma_for(UniformWeight(), ev1.edges, kernel)
    assert torch.allclose(s_lam, fit_weights.LAMBDA_RANK3 * s_one)


def test_lambda_above_one_reduces_confidence_not_accuracy():
    """The correction must move calibration, not flip the model's ordering.

    sigma enters the held-out prediction as a scale on mu_d, and accuracy is
    ``mu_d > 0`` — a sign test. Inflating sigma cannot change a sign, so a
    lambda that moved accuracy would mean it had leaked into the posterior mean
    rather than only into the noise.
    """
    wf = ExpProductWeight(beta=BETA_TRUE, gamma=GAMMA_TRUE)
    _, _, ev1 = _evaluator()
    _, _, ev2 = _evaluator(lam=2.0)
    assert ev2(wf).accuracy == ev1(wf).accuracy


def test_profile_lambda_returns_a_full_grid_and_restores_the_evaluator():
    _, _, ev = _evaluator(lam=1.0)
    wf = ExpProductWeight(beta=BETA_TRUE, gamma=GAMMA_TRUE)
    fit = fit_weights.profile_lambda(ev, wf, lam_grid=(1.0, 1.25, 1.5))

    assert fit.lam_grid == (1.0, 1.25, 1.5)
    assert len(fit.mean_log_likelihood) == len(fit.accuracy) == 3
    assert fit.lam_hat in fit.lam_grid
    assert fit.lam_theory == pytest.approx(fit_weights.LAMBDA_RANK3)
    assert ev.lam == 1.0, "evaluator was borrowed, not consumed"


def test_profile_lambda_picks_the_grid_argmax():
    _, _, ev = _evaluator()
    wf = ExpProductWeight(beta=BETA_TRUE, gamma=GAMMA_TRUE)
    fit = fit_weights.profile_lambda(ev, wf)
    best = int(np.argmax(fit.mean_log_likelihood))
    assert fit.lam_hat == fit.lam_grid[best]


def test_profile_lambda_restores_lam_even_when_scoring_raises():
    _, _, ev = _evaluator(lam=1.0)

    def exploding(*a, **kw):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        fit_weights.profile_lambda(ev, exploding, lam_grid=(1.0, 2.0))
    assert ev.lam == 1.0


def test_lambda_fit_as_dict_is_json_serialisable():
    _, _, ev = _evaluator()
    wf = ExpProductWeight(beta=BETA_TRUE, gamma=GAMMA_TRUE)
    fit = fit_weights.profile_lambda(ev, wf, lam_grid=(1.0, 1.5))
    json.dumps(fit.as_dict())
