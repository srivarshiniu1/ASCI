"""Unit tests for bench/mirrored_forrester.py.

Acceptance criteria:
  - symmetry test (unscaled function is mirror-symmetric across x=0.5)
  - peak value tests (F_GLOBAL > F_PEAK_RIGHT, correct locations)
  - basin_of tests
  - a saved plot of the function
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import pytest
from pathlib import Path

from bench.mirrored_forrester import (
    mirrored_forrester,
    basin_of,
    dense_grid,
    X_PEAK_LEFT, X_PEAK_RIGHT,
    F_GLOBAL, F_PEAK_RIGHT,
    PEAKS, F_PEAKS,
    SCALE_RIGHT,
)
from bench.forrester import forrester as _g


# ---------------------------------------------------------------------------
# Symmetry
# ---------------------------------------------------------------------------

def test_unscaled_is_symmetric():
    """Mirror symmetry: u(x) == u(1-x) before scaling.

    With SCALE_RIGHT applied, u(1-x) = SCALE_RIGHT * u(x) for x in the left basin.
    Dividing out the scale must recover the left-branch values exactly.
    """
    xs_left  = torch.linspace(0.0, 0.48, 50, dtype=torch.float64)   # left basin
    xs_right = 1.0 - xs_left                                         # mirror points in right basin
    u_left  = mirrored_forrester(xs_left)
    u_right = mirrored_forrester(xs_right)
    assert torch.allclose(u_left, u_right / SCALE_RIGHT, atol=1e-10), (
        "Unscaled mirrored function is not symmetric: u(x) ≠ u(1-x) / SCALE_RIGHT"
    )


def test_scale_applied_exactly_to_right_basin():
    """For x > 0.5 the function equals SCALE_RIGHT * g(2(1-x))."""
    xs = torch.linspace(0.51, 1.0, 50, dtype=torch.float64)
    u_right    = mirrored_forrester(xs)
    u_expected = SCALE_RIGHT * _g(2.0 * (1.0 - xs))
    assert torch.allclose(u_right, u_expected, atol=1e-10)


def test_left_basin_unchanged():
    """For x <= 0.5 the function equals g(2x) with no scaling."""
    xs = torch.linspace(0.0, 0.5, 50, dtype=torch.float64)
    u_left     = mirrored_forrester(xs)
    u_expected = _g(2.0 * xs)
    assert torch.allclose(u_left, u_expected, atol=1e-10)


# ---------------------------------------------------------------------------
# Peak values
# ---------------------------------------------------------------------------

def test_global_is_left_peak():
    """Left peak is the unique global optimum."""
    assert F_GLOBAL > F_PEAK_RIGHT, (
        f"F_GLOBAL={F_GLOBAL:.4f} must exceed F_PEAK_RIGHT={F_PEAK_RIGHT:.4f}"
    )


def test_right_peak_is_scale_times_global():
    """Right peak value is SCALE_RIGHT × F_GLOBAL (the whole branch is scaled)."""
    assert abs(F_PEAK_RIGHT / F_GLOBAL - SCALE_RIGHT) < 1e-6, (
        f"F_PEAK_RIGHT/F_GLOBAL = {F_PEAK_RIGHT/F_GLOBAL:.6f}, expected {SCALE_RIGHT}"
    )


def test_left_peak_on_grid():
    """Grid argmax must be within 0.01 of X_PEAK_LEFT."""
    X, u = dense_grid(1024)
    x_best = X[u.argmax()].item()
    assert abs(x_best - X_PEAK_LEFT) < 0.01, (
        f"Grid argmax {x_best:.4f} not within 0.01 of X_PEAK_LEFT={X_PEAK_LEFT:.4f}"
    )


def test_f_global_at_least_grid_max():
    _, u = dense_grid(1024)
    assert F_GLOBAL >= u.max().item() - 1e-3


def test_left_peak_is_local_max():
    dx = 0.02
    xs = torch.tensor([X_PEAK_LEFT - dx, X_PEAK_LEFT, X_PEAK_LEFT + dx], dtype=torch.float64)
    u = mirrored_forrester(xs)
    assert u[1] > u[0] and u[1] > u[2], f"X_PEAK_LEFT not a local max: {u.tolist()}"


def test_right_peak_is_local_max():
    dx = 0.02
    xs = torch.tensor([X_PEAK_RIGHT - dx, X_PEAK_RIGHT, X_PEAK_RIGHT + dx], dtype=torch.float64)
    u = mirrored_forrester(xs)
    assert u[1] > u[0] and u[1] > u[2], f"X_PEAK_RIGHT not a local max: {u.tolist()}"


def test_peaks_tuple_matches_constants():
    assert PEAKS == (X_PEAK_LEFT, X_PEAK_RIGHT)
    assert F_PEAKS == (F_GLOBAL, F_PEAK_RIGHT)


def test_valley_is_deep():
    """Valley at x=0.5 must be far below both peaks (deep separation)."""
    u_valley = float(mirrored_forrester(torch.tensor([0.5], dtype=torch.float64)))
    assert u_valley < F_PEAK_RIGHT - 5.0, (
        f"Valley u(0.5)={u_valley:.2f} is too shallow relative to F_PEAK_RIGHT={F_PEAK_RIGHT:.2f}"
    )


# ---------------------------------------------------------------------------
# basin_of
# ---------------------------------------------------------------------------

def test_basin_of_left_float():
    assert basin_of(0.0) == 0
    assert basin_of(0.3) == 0
    assert basin_of(0.5) == 0   # boundary belongs to left


def test_basin_of_right_float():
    assert basin_of(0.50001) == 1
    assert basin_of(0.6) == 1
    assert basin_of(1.0) == 1


def test_basin_of_tensor_1d():
    assert basin_of(torch.tensor([0.2], dtype=torch.float64)) == 0
    assert basin_of(torch.tensor([0.8], dtype=torch.float64)) == 1


def test_basin_of_scalar_tensor():
    assert basin_of(torch.tensor(0.25, dtype=torch.float64)) == 0
    assert basin_of(torch.tensor(0.75, dtype=torch.float64)) == 1


# ---------------------------------------------------------------------------
# Shape / dtype
# ---------------------------------------------------------------------------

def test_shapes_1d():
    u = mirrored_forrester(torch.linspace(0, 1, 10, dtype=torch.float64))
    assert u.shape == (10,)


def test_shapes_2d():
    u = mirrored_forrester(torch.linspace(0, 1, 10, dtype=torch.float64).unsqueeze(1))
    assert u.shape == (10,)


def test_shapes_consistent():
    xs = torch.linspace(0, 1, 20, dtype=torch.float64)
    u1 = mirrored_forrester(xs)
    u2 = mirrored_forrester(xs.unsqueeze(1))
    assert torch.allclose(u1, u2)


def test_dense_grid_shape():
    X, u = dense_grid(256)
    assert X.shape == (256, 1)
    assert u.shape == (256,)
    assert X.dtype == torch.float64
    assert u.dtype == torch.float64


# ---------------------------------------------------------------------------
# Plot (saves to results/ so it can be inspected visually)
# ---------------------------------------------------------------------------

def test_plot_function():
    """Generate and save a plot of the mirrored Forrester function."""
    X, u = dense_grid(512)
    x_np = X.squeeze().numpy()
    u_np = u.numpy()

    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(x_np, u_np, "k-", lw=2, label="u(x)")
    ax.axvline(X_PEAK_LEFT,  color="#2ca02c", ls="--", lw=1.5,
               label=f"Global peak (left)  x={X_PEAK_LEFT:.4f}  f={F_GLOBAL:.3f}")
    ax.axvline(X_PEAK_RIGHT, color="#d62728", ls="--", lw=1.5,
               label=f"Secondary peak (right)  x={X_PEAK_RIGHT:.4f}  f={F_PEAK_RIGHT:.3f}")
    ax.axvline(0.5, color="grey", ls=":", lw=1.2, label="Basin boundary (x=0.5)")
    ax.scatter([X_PEAK_LEFT],  [F_GLOBAL],     color="#2ca02c", s=120, zorder=5)
    ax.scatter([X_PEAK_RIGHT], [F_PEAK_RIGHT], color="#d62728", s=120, zorder=5)
    ax.set_xlabel("x")
    ax.set_ylabel("u(x)")
    ax.set_title(
        f"Piecewise Mirrored Forrester   "
        f"(right basin scaled by {SCALE_RIGHT}×, "
        f"valley at x=0.5 ≈ {float(u_np[256]):.1f})"
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = results_dir / "mirrored_forrester.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    assert save_path.exists(), f"Plot not saved to {save_path}"
