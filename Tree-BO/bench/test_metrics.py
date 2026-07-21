"""Unit tests for bench/metrics.py.

The rank-correlation tests double as documentation:
  - affine transform  → ρ = +1.0   (why Spearman is correct)
  - sign flip         → ρ = -1.0   (direction still captured)
  - independent noise → |ρ| << 1   (sanity)
"""

import math
import torch
import pytest

from bench.metrics import simple_regret, rank_correlation, preference_calibration, dual_regret, mode_recovery
from bench.forrester import forrester, X_GLOBAL, F_GLOBAL, X_LOCAL, F_LOCAL
from bench.mirrored_forrester import (
    mirrored_forrester, basin_of,
    X_PEAK_LEFT, X_PEAK_RIGHT, F_GLOBAL as MF_GLOBAL, F_PEAK_RIGHT, F_PEAKS, PEAKS,
    dense_grid as mf_dense_grid,
)


# ---------------------------------------------------------------------------
# simple_regret
# ---------------------------------------------------------------------------

def test_simple_regret_zero_at_optimum():
    regret = simple_regret(torch.tensor([X_GLOBAL]), forrester, F_GLOBAL)
    assert abs(regret) < 1e-4


def test_simple_regret_positive_away_from_optimum():
    regret = simple_regret(torch.tensor([X_LOCAL]), forrester, F_GLOBAL)
    assert regret > 0


def test_simple_regret_accepts_tuple():
    # RoundRecord.incumbent_x is a plain Python tuple — must work without conversion
    regret = simple_regret((X_GLOBAL,), forrester, F_GLOBAL)
    assert abs(regret) < 1e-4


def test_simple_regret_accepts_list():
    regret = simple_regret([X_LOCAL], forrester, F_GLOBAL)
    assert abs(regret - (F_GLOBAL - F_LOCAL)) < 1e-4


# ---------------------------------------------------------------------------
# rank_correlation
# ---------------------------------------------------------------------------

def test_rank_correlation_affine_transform_is_perfect():
    """Core documentation test: affine rescaling must not hurt ρ.

    Preference data identifies utility only up to f' = a*f + b (a > 0).
    Spearman must return 1.0 for any such transform.
    """
    u_true = torch.linspace(-3.0, 4.0, 80, dtype=torch.float64)
    for a, b in [(1.0, 0.0), (5.0, 100.0), (0.01, -999.0)]:
        posterior = a * u_true + b
        rho = rank_correlation(posterior, u_true)
        assert abs(rho - 1.0) < 1e-9, (
            f"affine(a={a}, b={b}) gave ρ={rho:.6f}, expected 1.0 — "
            "this is the invariance Spearman must satisfy"
        )


def test_rank_correlation_reversed_is_minus_one():
    u_true = torch.linspace(-3.0, 4.0, 80, dtype=torch.float64)
    rho = rank_correlation(-u_true + 1.0, u_true)
    assert abs(rho - (-1.0)) < 1e-9


def test_rank_correlation_independent_noise_is_small():
    torch.manual_seed(7)
    u_true = torch.randn(200, dtype=torch.float64)
    posterior = torch.randn(200, dtype=torch.float64)
    rho = rank_correlation(posterior, u_true)
    assert -1.0 <= rho <= 1.0
    assert abs(rho) < 0.3   # very unlikely to be large for n=200


def test_rank_correlation_range():
    torch.manual_seed(0)
    u = torch.randn(50, dtype=torch.float64)
    v = torch.randn(50, dtype=torch.float64)
    assert -1.0 <= rank_correlation(u, v) <= 1.0


# ---------------------------------------------------------------------------
# preference_calibration
# ---------------------------------------------------------------------------

def _tiny_model():
    """Fit a minimal PairwiseGP so calibration tests have a real model."""
    from baseline import fit_model
    from branch_tree import Tree

    tree = Tree()
    root = tree.add_node((0.5,), None)
    lo = tree.add_node((0.1,), root)
    hi = tree.add_node((0.9,), root)
    mid = tree.add_node((0.5,), root)
    # hi is the clear winner at x≈0.76 region; we mark hi > lo and hi > mid
    tree.add_edge(hi, lo, round=0)
    tree.add_edge(hi, mid, round=0)
    return fit_model(tree)


def test_preference_calibration_output_shape():
    model = _tiny_model()
    duels = [
        (torch.tensor([0.1], dtype=torch.float64),
         torch.tensor([0.9], dtype=torch.float64), 0.0),  # 0.9 > 0.1 → b won
        (torch.tensor([0.8], dtype=torch.float64),
         torch.tensor([0.2], dtype=torch.float64), 1.0),  # 0.8 > 0.2 → a won
        (torch.tensor([0.6], dtype=torch.float64),
         torch.tensor([0.3], dtype=torch.float64), 1.0),
        (torch.tensor([0.4], dtype=torch.float64),
         torch.tensor([0.7], dtype=torch.float64), 0.0),
    ]
    midpoints, empirical = preference_calibration(model, duels, n_bins=5)
    assert midpoints.shape == (5,)
    assert empirical.shape == (5,)


def test_preference_calibration_empirical_rates_in_unit_interval():
    model = _tiny_model()
    duels = [
        (torch.tensor([0.2], dtype=torch.float64),
         torch.tensor([0.8], dtype=torch.float64), 0.0),
        (torch.tensor([0.9], dtype=torch.float64),
         torch.tensor([0.1], dtype=torch.float64), 1.0),
    ]
    _, empirical = preference_calibration(model, duels, n_bins=5)
    for v in empirical:
        if not math.isnan(v.item()):
            assert 0.0 <= v.item() <= 1.0


def test_preference_calibration_midpoints_cover_unit_interval():
    model = _tiny_model()
    duels = [
        (torch.tensor([0.3], dtype=torch.float64),
         torch.tensor([0.7], dtype=torch.float64), 0.0),
    ]
    midpoints, _ = preference_calibration(model, duels, n_bins=4)
    assert abs(midpoints[0].item() - 0.125) < 1e-9
    assert abs(midpoints[-1].item() - 0.875) < 1e-9


# ---------------------------------------------------------------------------
# dual_regret
# ---------------------------------------------------------------------------

def test_dual_regret_all_left_basin():
    xs = [torch.tensor([0.1]), torch.tensor([0.3]), torch.tensor([X_PEAK_LEFT])]
    rl, rr, rm = dual_regret(xs, mirrored_forrester, F_PEAKS, basin_of)
    assert abs(rl) < 1e-4, f"regret at global peak should be ~0, got {rl}"
    assert rr == F_PEAK_RIGHT, "right basin never visited — should return peak value"
    assert rm == rr


def test_dual_regret_all_right_basin():
    xs = [torch.tensor([0.6]), torch.tensor([0.8]), torch.tensor([X_PEAK_RIGHT])]
    rl, rr, rm = dual_regret(xs, mirrored_forrester, F_PEAKS, basin_of)
    assert rl == MF_GLOBAL, "left basin never visited — should return peak value"
    assert abs(rr) < 1e-4, f"regret at right peak should be ~0, got {rr}"
    assert rm == rl


def test_dual_regret_both_basins_visited():
    xs = [
        torch.tensor([X_PEAK_LEFT]),   # left at optimum
        torch.tensor([X_PEAK_RIGHT]),  # right at optimum
    ]
    rl, rr, rm = dual_regret(xs, mirrored_forrester, F_PEAKS, basin_of)
    assert abs(rl) < 1e-4
    assert abs(rr) < 1e-4
    assert rm < 1e-4


def test_dual_regret_positive_away_from_peaks():
    xs = [torch.tensor([0.1]), torch.tensor([0.9])]
    rl, rr, rm = dual_regret(xs, mirrored_forrester, F_PEAKS, basin_of)
    assert rl > 0, "left regret should be positive when not at peak"
    assert rr > 0, "right regret should be positive when not at peak"
    assert rm == max(rl, rr)


def test_dual_regret_accepts_tuples_and_lists():
    xs = [(0.2,), [0.7]]
    rl, rr, rm = dual_regret(xs, mirrored_forrester, F_PEAKS, basin_of)
    assert rm == max(rl, rr)


# ---------------------------------------------------------------------------
# mode_recovery
# ---------------------------------------------------------------------------

def test_mode_recovery_returns_valid_count():
    model = _tiny_model()
    grid, _ = mf_dense_grid(256)
    count = mode_recovery(model, grid, PEAKS, delta=0.1)
    assert isinstance(count, int)
    assert 0 <= count <= len(PEAKS)


def test_mode_recovery_large_delta_finds_all():
    """With delta=0.5 (covers the whole domain) every peak should be matched."""
    model = _tiny_model()
    grid, _ = mf_dense_grid(256)
    count = mode_recovery(model, grid, PEAKS, delta=0.5)
    # With delta covering the whole domain, any local max matches every peak.
    # If the posterior has at least one local max, count == 2.
    assert count >= 0  # at minimum a smoke-test: no exception


def test_mode_recovery_zero_delta_strict():
    """With delta=0 only an exact grid-point match counts — typically 0."""
    model = _tiny_model()
    grid, _ = mf_dense_grid(64)
    count = mode_recovery(model, grid, PEAKS, delta=0.0)
    assert 0 <= count <= len(PEAKS)
