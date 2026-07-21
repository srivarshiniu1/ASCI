"""Evaluation metrics for preferential BO runs.

Three concerns live here:

  simple_regret      — tracks optimisation progress in true-utility space.
  rank_correlation   — measures GP quality without raw-value comparison.
                       Preference data identifies utility only up to a
                       positive affine transformation (a*f + b, a>0), so
                       Pearson / RMSE on raw values is meaningless.  Spearman
                       is invariant to monotone transforms, so ρ=1 iff the
                       posterior ranks designs correctly.
  preference_calibration — checks whether the GP's predicted win probabilities
                       are reliable (when it says 70%, does a win 70% of the time?).
"""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor
from torch.distributions import Normal
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Simple regret
# ---------------------------------------------------------------------------

def simple_regret(
    incumbent_x,
    f_true: Callable[[Tensor], Tensor],
    f_star: float,
) -> float:
    """f* − f(incumbent_x).

    Accepts a Tensor, tuple, or list for incumbent_x (matches
    RoundRecord.incumbent_x which stores a plain tuple from the tree).
    """
    x = torch.as_tensor(incumbent_x, dtype=torch.float64)
    if x.ndim <= 1:
        x = x.unsqueeze(0)          # → (1, d)
    with torch.no_grad():
        return float(f_star - f_true(x).squeeze())


# ---------------------------------------------------------------------------
# Rank correlation
# ---------------------------------------------------------------------------

def rank_correlation(posterior_mean: Tensor, u_true: Tensor) -> float:
    """Spearman ρ between posterior mean and true utility on a shared grid.

    Use this instead of Pearson or RMSE because preference data identifies
    utility only up to a positive affine transformation.  Any f' = a·f + b
    (a > 0) produces identical pairwise observations, so two utilities that
    differ only by an affine shift are indistinguishable.  Spearman compares
    ranks, which are invariant to monotone (in particular, affine) transforms:
    a perfect posterior gives ρ = 1.0 even if its scale and offset differ
    arbitrarily from truth.
    """
    rho, _ = spearmanr(
        posterior_mean.detach().cpu().numpy(),
        u_true.detach().cpu().numpy(),
    )
    return float(rho)


# ---------------------------------------------------------------------------
# Preference calibration
# ---------------------------------------------------------------------------

def _p_a_beats_b(model, x_a: Tensor, x_b: Tensor) -> float:
    """P(f_a > f_b) under the GP posterior.

    Under a Gaussian posterior (f_a, f_b) ~ N(μ, Σ):
      Δf = f_a − f_b ~ N(μ_a − μ_b, Var(f_a) + Var(f_b) − 2·Cov(f_a, f_b))
      P(f_a > f_b) = Φ(Δμ / √Var(Δf))
    """
    X = torch.stack([x_a, x_b])     # (2, d)
    with torch.no_grad():
        post = model.posterior(X)
        mu = post.mean.squeeze(-1)   # (2,)
        cov = post.covariance_matrix  # (2, 2)
    delta_mu = mu[0] - mu[1]
    var_delta = (cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]).clamp(min=1e-9)
    return float(Normal(0.0, 1.0).cdf(delta_mu / var_delta.sqrt()))


def preference_calibration(
    model,
    heldout_duels: list[tuple[Tensor, Tensor, float]],
    n_bins: int = 5,
) -> tuple[Tensor, Tensor]:
    """Reliability diagram for pairwise preference predictions.

    Args:
        model:         Fitted PairwiseGP.
        heldout_duels: List of (x_a, x_b, label) where label=1.0 means
                       x_a was preferred, 0.0 means x_b was preferred.
        n_bins:        Number of equal-width probability bins over [0, 1].

    Returns:
        predicted:  (n_bins,) midpoint of each bin.
        empirical:  (n_bins,) empirical win rate in that bin;
                    nan for empty bins.
    """
    p_pred = torch.tensor(
        [_p_a_beats_b(model, x_a, x_b) for x_a, x_b, _ in heldout_duels],
        dtype=torch.float64,
    )
    labels = torch.tensor(
        [label for _, _, label in heldout_duels],
        dtype=torch.float64,
    )

    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    midpoints = (edges[:-1] + edges[1:]) / 2.0
    empirical = torch.full((n_bins,), math.nan, dtype=torch.float64)

    for k in range(n_bins):
        lo, hi = edges[k].item(), edges[k + 1].item()
        # Include the right edge in the last bin so p=1.0 is captured.
        mask = (p_pred >= lo) & (p_pred <= hi if k == n_bins - 1 else p_pred < hi)
        if mask.any():
            empirical[k] = labels[mask].mean()

    return midpoints, empirical


# ---------------------------------------------------------------------------
# Dual-basin regret  (for bimodal benchmarks such as mirrored_forrester)
# ---------------------------------------------------------------------------

def dual_regret(
    visited_xs,
    f_true: Callable[[Tensor], Tensor],
    f_peaks: tuple[float, float],
    basin_fn: Callable[[float], int],
) -> tuple[float, float, float]:
    """Per-basin simple regret plus the maximum of the two.

    For each basin b in {0=left, 1=right}:
      - collect every visited x that belongs to basin b
      - regret_b = f_peaks[b] − max_{x in basin b} f_true(x)
      - if no x was visited in basin b: regret_b = f_peaks[b] (worst case)

    Args:
        visited_xs: Iterable of x values (each a Tensor, tuple, or list).
        f_true:     True utility function.
        f_peaks:    (f_left_peak, f_right_peak) — per-basin optima.
        basin_fn:   Maps a scalar float → 0 or 1.

    Returns:
        (regret_left, regret_right, max_regret)
    """
    by_basin: dict[int, list[Tensor]] = {0: [], 1: []}
    for xv in visited_xs:
        xt = torch.as_tensor(xv, dtype=torch.float64)
        if xt.ndim <= 1:
            xt = xt.unsqueeze(0)          # → (1, d)
        b = basin_fn(float(xt.squeeze()))
        by_basin[b].append(xt)

    regrets: list[float] = []
    for b in (0, 1):
        if by_basin[b]:
            xs_b = torch.cat(by_basin[b], dim=0)
            with torch.no_grad():
                best = float(f_true(xs_b).max())
            regrets.append(f_peaks[b] - best)
        else:
            regrets.append(float(f_peaks[b]))  # never visited → maximum regret

    return regrets[0], regrets[1], max(regrets)


# ---------------------------------------------------------------------------
# Mode recovery  (for bimodal benchmarks)
# ---------------------------------------------------------------------------

def _edges_to_tensors(edges) -> tuple[Tensor, Tensor]:
    """Flatten (x_winner, x_loser) edges into (datapoints, comparisons).

    Each edge contributes two consecutive rows to ``datapoints`` and one row
    ``[winner_idx, loser_idx]`` to ``comparisons``. Identical points across
    edges are left duplicated; PairwiseGP consolidates duplicate datapoints
    internally, so no dedup logic is needed here.
    """
    pts: list[Tensor] = []
    comps: list[list[int]] = []
    for xw, xl in edges:
        i = len(pts)
        pts.append(torch.as_tensor(xw, dtype=torch.float64).reshape(-1))
        pts.append(torch.as_tensor(xl, dtype=torch.float64).reshape(-1))
        comps.append([i, i + 1])
    return torch.stack(pts), torch.tensor(comps, dtype=torch.long)


def foreign_edge_accuracy(
    edges,
    region_fn: Callable[[Tensor], Tensor],
    target_region: int = 1,
    *,
    run_seed: int = 0,
) -> float:
    """Accuracy of a region-A-trained weighted GP at predicting region-B edges.

    Fit the stock (w == 1) weighted GP on comparisons whose *both* candidates
    lie in the complementary region, then score its probit predictions on
    held-out comparisons whose both candidates lie in ``target_region``. Edges
    that straddle the two regions are used by neither split.

    Args:
        edges:         Sequence of ``(x_winner, x_loser)``, each an array-like
                       of length ``dim`` in normalised [0, 1]. Winner-first —
                       the endorsed design — so every held-out label is "winner
                       won" and accuracy is ``mean(P(winner > loser) > 0.5)``.
        region_fn:     Maps ``(..., dim)`` to integer region labels {0, 1}.
        target_region: The held-out ("foreign") region; train on the other one.
        run_seed:      Deterministic retry seed for the GP fit.

    Reuses ``weighted_gp`` with uniform ``w == 1`` (stock likelihood). Following
    the project rule, the held-out probit prediction uses each edge's own
    ``sigma_e = sigma_base / w`` — here ``sigma_base``, since ``w == 1``.

    Interpretation (why this metric exists):
        ~0.75  foreign edges transfer correctly   -> chain should win
        ~0.50  foreign edges say nothing           -> weighting is neutral
        <0.50  foreign edges are ACTIVELY WRONG    -> weighting should win
    Below 0.5 is the only regime where suppressing an edge beats using it.

    Returns ``nan`` if either split is empty or the GP fit fails.
    """
    # Local import: weighted_gp -> baseline is a heavy import chain, and keeping
    # it here avoids a load-time cycle with bench/ latents.
    from weighted_gp import (
        fit_weighted_pairwise_gp,
        predict_pair_probabilities,
        sigma_from_weights,
    )

    other = 1 - target_region

    def _reg(x) -> int:
        r = region_fn(torch.as_tensor(x, dtype=torch.float64).reshape(1, -1))
        return int(torch.as_tensor(r).reshape(-1)[0])

    train, test = [], []
    for xw, xl in edges:
        rw, rl = _reg(xw), _reg(xl)
        if rw == other and rl == other:
            train.append((xw, xl))
        elif rw == target_region and rl == target_region:
            test.append((xw, xl))

    if not train or not test:
        return float("nan")

    dp_tr, comp_tr = _edges_to_tensors(train)
    sigma_tr = sigma_from_weights(torch.ones(comp_tr.shape[0]))
    model = fit_weighted_pairwise_gp(
        dp_tr, comp_tr, sigma_tr, run_seed=run_seed, round_idx=0
    )
    if model is None:
        return float("nan")

    dp_te, comp_te = _edges_to_tensors(test)
    sigma_te = sigma_from_weights(torch.ones(comp_te.shape[0]))
    pred = predict_pair_probabilities(model, dp_te, comp_te, sigma=sigma_te)
    return float((pred.prob > 0.5).mean())


def mode_recovery(
    model,
    grid: Tensor,
    peaks: tuple[float, float],
    delta: float,
) -> int:
    """Count how many true peaks are near a posterior-mean local maximum.

    An interior grid point x_i is a local maximum if:
        posterior_mean[i] > posterior_mean[i-1]  and
        posterior_mean[i] > posterior_mean[i+1]

    For each true peak p in `peaks`, the function increments the count if any
    such local maximum x_i satisfies |x_i − p| ≤ δ.

    Args:
        model:  Fitted GP with a .posterior() method.
        grid:   (n, 1) tensor of evaluation points, assumed sorted ascending.
        peaks:  True peak x-locations (one per mode).
        delta:  Neighbourhood half-width for matching.

    Returns:
        Integer in {0, 1, …, len(peaks)}.
    """
    with torch.no_grad():
        mu = model.posterior(grid).mean.squeeze(-1)  # (n,)

    x_grid = grid.squeeze(-1)
    is_local_max = (mu[1:-1] > mu[:-2]) & (mu[1:-1] > mu[2:])
    local_max_xs = x_grid[1:-1][is_local_max]

    count = 0
    for p in peaks:
        if local_max_xs.numel() > 0 and (local_max_xs - p).abs().min().item() <= delta:
            count += 1
    return count
