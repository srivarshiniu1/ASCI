"""Phase 5 — PairwiseGP with per-edge probit noise σ_e.

BoTorch's ``PairwiseProbitLikelihood`` hard-codes unit noise: it forms

    z = D @ (f / √2)

where row ``e`` of the comparison matrix ``D`` is ``+1`` at the winner, ``−1``
at the loser, and ``0`` elsewhere. So ``z_e = (f_w − f_l) / √2``.

The observation that makes this module short: **dividing row e of D by σ_e is
exactly per-edge probit noise.** It gives ``z_e = (f_w − f_l) / (σ_e √2)``, and
because ``negative_log_gradient_sum`` and ``negative_log_hessian_sum`` both use
``D`` itself for the chain rule —

    grad = −(h/√2)ᵀ D          hess = Dᵀ diag(h(h+z)/2) D

— the scaled ``D`` propagates the ``1/σ_e`` factor into ∂z/∂f correctly, with no
further changes. Overriding only ``_calc_z`` would scale the probability but
leave the gradient and Hessian at unit noise: silently wrong. Hence
``ScaledProbitLikelihood`` scales at each of the three entry points that
receive ``D``.

``log_p`` is deliberately *not* overridden. It is inherited from
``PairwiseLikelihood`` and defined as ``log(self.p(utility, D))`` with the raw
``D``, so it picks up the scaling through our ``p``. Overriding it would apply
``1/σ_e`` twice.

Row alignment: ``PairwiseGP`` builds ``D`` with one row per row of
``comparisons``, in order, so ``sigma[i]`` belongs to ``comparisons[i]``.
Duplicate-datapoint consolidation merges *columns* of ``D`` (datapoints) and
leaves the row count and row order untouched, so the alignment survives it.

σ_base is fixed at 1.0 — BoTorch's native probit scale — and never optimized.
Weights act as relative inflation only: ``σ_e = σ_base / w(e)``, so a
fully-trusted edge (``w = 1``) recovers the stock likelihood exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import gpytorch
import numpy as np
import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models import PairwiseGP, PairwiseLaplaceMarginalLogLikelihood
from botorch.models.pairwise_gp import PairwiseProbitLikelihood
from gpytorch.kernels import ScaleKernel
from scipy.special import log_ndtr, ndtr
from torch import Tensor


from baseline import _make_covar_module

SIGMA_BASE: float = 1.0

# Hard ceiling on per-edge noise. Weights clamp to W_MIN=1e-6, which would give
# σ_e = σ_base / w up to 1e6 — numerically pointless (such an edge already
# contributes essentially nothing) and actively harmful to the Laplace solve's
# conditioning. Capping σ_e at 1e3 leaves the edge negligible while keeping the
# Hessian well-conditioned. Equivalent to flooring the effective weight at 1e-3.
SIGMA_MAX: float = 1e3


def prior_bootstrap_kernel(dim: int) -> ScaleKernel:
    """The covariance module at its prior/initialization hyperparameters.

    What the weights consult on the cold-start round, before any fit exists to
    lag. ``_make_covar_module`` is the same factory every fit starts from, so
    this is literally the kernel the first fit begins at — the model's own prior
    belief about how far utility information propagates, which is a real answer
    to the question ρ̂ asks, and the only honest one available at round 0.

    Bootstrapping rather than skipping is what keeps the code path uniform. The
    alternative — passing ``None`` and letting ρ̂ fall back to 0 — produces
    output identical to ``spatial_mode="off"``, so a dropped argument would
    silently reconfigure a run into the topology-only ablation arm with nothing
    downstream able to tell the two apart. ``rho_hat`` now refuses ``None``
    outright; this is what callers pass instead.

    Cheap enough to build per round, but the loops build it once and hold it, so
    round 0's weights do not depend on when it was constructed.

    Only ``spatial_mode="kernel"`` reads this now. The default L1 spatial term
    is exogenous and has no cold start to bootstrap — δ is fully determined by
    the tree and the declared box on round 0 as on every other round, which is
    the same property that removes the circularity. The loops still build and
    carry the kernel so the ablation arm stays runnable without a second code
    path.
    """
    return _make_covar_module(dim)


#: Precision correction for edges derived from one ranking of three.
#:
#: A ranking of 3 carries 2 degrees of freedom, not 3. Plackett–Luce factorizes
#: it as P(a first of {a,b,c}) · P(b first of {b,c}) — two independent choices,
#: the third pair being implied by transitivity. Feeding the probit likelihood
#: three edges as if they were three separate elicitations therefore overstates
#: precision by 3/2.
#:
#: Inflating σ on all three by λ = sqrt(3/2) divides each edge's precision by
#: λ² = 3/2, so the round contributes 3/1.5 = 2 edges' worth of information —
#: exactly the degrees of freedom it has. This is the shipped default and the
#: methods-section justification; ``fit_weights`` can also fit λ̂ against
#: held-out preference accuracy as a diagnostic.
LAMBDA_RANK3: float = math.sqrt(1.5)


def sigma_from_weights(
    w, *, sigma_base: float = SIGMA_BASE, sigma_max: float = SIGMA_MAX,
    lam: float = 1.0,
) -> np.ndarray:
    """Per-edge noise ``σ_e = min(λ · σ_base / w, σ_max)`` as a float64 array.

    ``lam`` inflates the noise of every edge uniformly, for logs whose edges came
    from rankings rather than independent pick-one comparisons — see
    ``LAMBDA_RANK3``. It is applied *before* the ``σ_max`` clamp, so the ceiling
    still binds: λ makes the model believe an edge less, it cannot push σ_e past
    the point where the edge is already being ignored.

    The default of 1.0 is an exact no-op, so every existing caller is byte-
    identical.
    """
    if not (lam > 0) or not math.isfinite(lam):
        raise ValueError(f"lam must be finite and strictly positive, got {lam!r}")
    return np.minimum(lam * sigma_base / np.asarray(w, dtype=float), sigma_max)


# --------------------------------------------------------------------------- #
# Per-edge noise
# --------------------------------------------------------------------------- #

class ScaledProbitLikelihood(PairwiseProbitLikelihood):
    """Probit pairwise likelihood with one noise scale σ_e per comparison.

    ``sigma`` is a (m,) tensor aligned with the rows of ``comparisons``. Larger
    σ_e flattens that comparison's contribution toward p = 0.5, i.e. the model
    stops believing it.
    """

    def __init__(self, sigma: Tensor) -> None:
        super().__init__()
        sigma = torch.as_tensor(sigma, dtype=torch.float64).reshape(-1)
        if torch.any(sigma <= 0) or not torch.all(torch.isfinite(sigma)):
            raise ValueError("sigma must be finite and strictly positive")
        self.register_buffer("sigma", sigma)

    def _scaled(self, D: Tensor) -> Tensor:
        if D.shape[-2] != self.sigma.shape[0]:
            raise ValueError(
                f"sigma has {self.sigma.shape[0]} entries but D has "
                f"{D.shape[-2]} comparison rows"
            )
        return D / self.sigma.to(D).unsqueeze(-1)

    # The three methods that receive D. Each scales once, then defers upward.
    def p(self, utility: Tensor, D: Tensor, log: bool = False) -> Tensor:
        return super().p(utility=utility, D=self._scaled(D), log=log)

    def negative_log_gradient_sum(self, utility: Tensor, D: Tensor) -> Tensor:
        return super().negative_log_gradient_sum(utility, self._scaled(D))

    def negative_log_hessian_sum(self, utility: Tensor, D: Tensor) -> Tensor:
        return super().negative_log_hessian_sum(utility, self._scaled(D))


# --------------------------------------------------------------------------- #
# Kernel hyperparameters — fitted once, then frozen
# --------------------------------------------------------------------------- #

_RETRY_JITTER = [1e-8, 1e-6, 1e-4, 1e-3, 1e-2]


def fit_kernel_hyperparameters(
    datapoints: Tensor,
    comparisons: Tensor,
    *,
    seed: int = 0,
    n_attempts: int = 5,
) -> dict[str, float]:
    """Fit Matérn lengthscale/outputscale once, on unweighted comparisons.

    Deliberately fitted at ``w = 1`` (stock likelihood) and then held fixed for
    every weight-parameter evaluation. If the kernel were refit inside the
    objective it could absorb the structure the weights are supposed to explain
    — a long lengthscale can smooth away a contradictory foreign edge just as a
    small weight can — and the two would be unidentifiable.

    Retries with increasing Cholesky jitter, mirroring ``baseline._fit_pairwise_gp``.
    """
    for attempt in range(n_attempts):
        torch.manual_seed((seed * 1_000 + attempt) % (2 ** 32))
        jitter = _RETRY_JITTER[min(attempt, len(_RETRY_JITTER) - 1)]
        try:
            model = PairwiseGP(
                datapoints,
                comparisons,
                covar_module=_make_covar_module(datapoints.shape[-1]),
            )
            mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
            with gpytorch.settings.cholesky_jitter(jitter):
                fit_gpytorch_mll(mll)
            base = model.covar_module.base_kernel
            return {
                "lengthscale": base.lengthscale.detach().reshape(-1).tolist(),
                "outputscale": float(model.covar_module.outputscale.detach()),
            }
        except (ModelFittingError, RuntimeError):
            continue
    raise ModelFittingError("could not fit kernel hyperparameters after retries")


def _clamp_to_constraint(value, constraint):
    """Pull ``value`` a hair inside ``constraint``'s interval.

    A hyperparameter recovered via ``constraint.transform`` can land a rounding
    error *outside* the interval, and gpytorch refuses to have such a value
    assigned back. The sigmoid transform is nearly flat near the bounds, so an
    absolute margin can round back onto the bound; we step in by a small
    fraction of the interval width, which the round-trip preserves.
    """
    lo = float(constraint.lower_bound)
    hi = float(constraint.upper_bound)
    margin = 1e-6 * (hi - lo)
    return torch.as_tensor(value, dtype=torch.float64).clamp(lo + margin, hi - margin)


def _frozen_covar_module(hypers: dict, dim: int) -> ScaleKernel:
    """Rebuild the BO loop's kernel with hyperparameters pinned to ``hypers``."""
    covar = _make_covar_module(dim)
    with torch.no_grad():
        ls = _clamp_to_constraint(
            hypers["lengthscale"], covar.base_kernel.raw_lengthscale_constraint
        ).reshape(1, -1)
        covar.base_kernel.lengthscale = ls
        covar.outputscale = _clamp_to_constraint(
            hypers["outputscale"], covar.raw_outputscale_constraint
        )
    for p in covar.parameters():
        p.requires_grad_(False)
    return covar


# --------------------------------------------------------------------------- #
# Laplace posterior at fixed hyperparameters
# --------------------------------------------------------------------------- #

def laplace_model(
    datapoints: Tensor,
    comparisons: Tensor,
    sigma: Tensor,
    hypers: dict,
    *,
    jitter: float = 1e-6,
) -> PairwiseGP:
    """PairwiseGP whose Laplace posterior over f is computed, hypers frozen.

    ``PairwiseGP.__init__`` runs the Laplace approximation as part of
    ``set_train_data``, so simply constructing the model (with no call to
    ``fit_gpytorch_mll``) is the fit. Measured at ~2ms, versus ~230ms for a
    full hyperparameter refit — which is what makes CMA-ES over the weight
    parameters cheap.
    """
    model = PairwiseGP(
        datapoints,
        comparisons,
        likelihood=ScaledProbitLikelihood(sigma),
        covar_module=_frozen_covar_module(hypers, datapoints.shape[-1]),
        jitter=jitter,
    )
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Weighted refit for the BO loop (kernel fitted jointly, not frozen)
# --------------------------------------------------------------------------- #

def fit_weighted_pairwise_gp(
    datapoints: Tensor,
    comparisons: Tensor,
    sigma: Tensor,
    *,
    run_seed: int,
    round_idx: int,
    n_attempts: int = 5,
) -> Optional[PairwiseGP]:
    """Fit a ``PairwiseGP`` with per-edge noise ``sigma``, kernel fit jointly.

    The BO-loop counterpart to ``baseline._fit_pairwise_gp``: same deterministic
    retry-with-jitter scheme (so two runs on one seed recover identically), but
    the likelihood carries the weights and the Matérn hyperparameters are fit
    *jointly* with the Laplace posterior. Unlike ``laplace_model`` — which
    freezes the kernel so the weight-fitting inner loop stays cheap — at proposal
    time we want the best model given the weights, kernel included.

    ``sigma[i]`` must align with ``comparisons[i]`` (both come from ``tree.edges``
    in order; see the module docstring on row alignment). Returns ``None`` if
    every attempt fails, matching ``_fit_pairwise_gp``'s contract.
    """
    for attempt in range(n_attempts):
        retry_seed = ((run_seed or 0) * 1_000_000 + round_idx * 1_000 + attempt) % (2 ** 32)
        torch.manual_seed(retry_seed)
        jitter = _RETRY_JITTER[min(attempt, len(_RETRY_JITTER) - 1)]
        try:
            model = PairwiseGP(
                datapoints,
                comparisons,
                likelihood=ScaledProbitLikelihood(sigma),
                covar_module=_make_covar_module(datapoints.shape[-1]),
            )
            mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
            with gpytorch.settings.cholesky_jitter(jitter):
                fit_gpytorch_mll(mll)
            model.eval()
            return model
        except (ModelFittingError, RuntimeError):
            continue
    return None


@dataclass(frozen=True)
class PairPrediction:
    """Per-held-out-pair posterior prediction of ``winner ≻ loser``.

    ``log_prob`` is computed with ``log_ndtr`` rather than ``log(prob)``: a
    confidently-wrong held-out edge drives ``prob`` to 0 in float64, and the
    mean held-out log-likelihood — the harness's primary objective — would
    become ``-inf`` and destroy the optimizer's ranking of parameters.
    """

    prob: np.ndarray
    log_prob: np.ndarray
    mu_d: np.ndarray
    var_d: np.ndarray


def predict_pair_probabilities(
    model: PairwiseGP,
    datapoints: Tensor,
    pairs: Tensor,
    *,
    sigma,
) -> PairPrediction:
    """P(winner ≻ loser) for each held-out pair, under the posterior over f.

    Uses the *joint* posterior over the two points so the variance of the latent
    difference is ``v_w + v_l − 2·cov(w,l)`` rather than the (larger, wrong)
    independent sum. Then

        P = Φ( μ_d / sqrt(2·σ² + v_d) ).

    ``sigma`` is either a scalar or a (k,) array of per-pair noise scales.

    Pass the held-out edges' **own** ``σ_e = σ_base / w(e)``. It is tempting to
    score every held-out edge at the constant σ_base instead, on the theory that
    a parameter-independent scale keeps the objective comparable — but then the
    weights enter the objective only through ``f``, and a noise parameter cannot
    be identified by a scoring rule that does not contain it. Empirically the
    ground-truth (β, ℓ_trust) then ranks *below* uniform weights. Worse: on a
    held-out edge that is genuinely a coin flip, a sharp ``f`` predicts
    confidently and is wrong half the time, and since
    ``½·logΦ(z) + ½·logΦ(−z) < log 0.5`` for any ``z ≠ 0``, constant-σ scoring
    rewards a flat, useless ``f``. With σ_e in the denominator the model is
    instead asked to say *which* comparisons it can predict — which is the
    question the weights answer.
    """
    pairs = torch.as_tensor(pairs, dtype=torch.long).reshape(-1, 2)
    if pairs.numel() == 0:
        empty = np.zeros(0)
        return PairPrediction(empty, empty, empty, empty)

    flat = datapoints[pairs.reshape(-1)]                     # (2k, d)
    with torch.no_grad():
        post = model.posterior(flat)
        mean = post.mean.reshape(-1)                         # (2k,)
        cov = post.distribution.covariance_matrix            # (2k, 2k)

    idx_w = torch.arange(0, flat.shape[0], 2)
    idx_l = idx_w + 1
    mu_d = (mean[idx_w] - mean[idx_l]).cpu().numpy()
    var_d = (
        cov[idx_w, idx_w] + cov[idx_l, idx_l] - 2.0 * cov[idx_w, idx_l]
    ).clamp_min(0.0).cpu().numpy()

    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), mu_d.shape)
    z = mu_d / np.sqrt(2.0 * sigma ** 2 + var_d)
    return PairPrediction(
        prob=ndtr(z), log_prob=log_ndtr(z), mu_d=mu_d, var_d=var_d
    )
