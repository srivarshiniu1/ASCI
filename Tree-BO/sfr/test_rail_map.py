"""Tests for the μ/σ/EI round maps.

Two groups. The pure ones lock the tie statistics and the rail detector against
hand-built inputs — those are the numbers the figure is *for*, so they are
tested on surfaces whose answer is known rather than on whatever a GP happens to
produce. The slow one runs a real short loop and checks the figure renders and
its statistics stay in range, because most of what can break here (a missing
model, a reshape that transposes a panel, an empty basin mask) only shows up
against real round records.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from backtrack.policy import BacktrackPolicy
from baseline import LENGTHSCALE_BOUNDS, OUTPUTSCALE_BOUNDS, WARMUP_ROUNDS
from bench.sign_flipped_ridge import CENTER_A
from sfr.dynamic_loop import run_dynamic_sfr
from sfr.oracle import BOUNDS, utility
from sfr.rail_map import (
    _span,
    _tie_set,
    basin_mask,
    build_grid,
    closest_to_rail,
    plot_rail_maps,
    rail_report,
    railed_rounds,
    surface_stats,
)
from weights import ExpProductWeight


class _Rec:
    """Minimal stand-in for an SFRRoundRecord carrying only diagnostics."""

    def __init__(self, round_, lengthscale, outputscale):
        self.round = round_
        self.diagnostics = {"lengthscale": lengthscale,
                            "outputscale": outputscale}


# ── grid ─────────────────────────────────────────────────────────────────────

def test_grid_reshape_aligns_with_meshgrid():
    # Everything in the module reshapes a flat (n,) surface back onto (X0, X1);
    # if that alignment ever transposes, every panel silently mirrors.
    X0, X1, flat = build_grid(per_axis=8)
    assert flat.shape == (64, 2)
    assert np.allclose(flat[:, 0].numpy().reshape(8, 8), X0)
    assert np.allclose(flat[:, 1].numpy().reshape(8, 8), X1)


# ── masks ────────────────────────────────────────────────────────────────────

def test_basin_mask_is_the_active_side_of_the_split():
    # basin_lock=True is required: the default is False (the whole domain),
    # matching run_dynamic_sfr, which has no basin clip. The partition below is
    # the locked behaviour — scripted_loop's, and how older runs are read.
    # test_basin_lock_off_takes_the_whole_domain covers the other mode.
    _, _, flat = build_grid(per_axis=16)
    left = basin_mask((0.2, 0.5), flat, basin_lock=True)
    right = basin_mask((0.8, 0.5), flat, basin_lock=True)
    assert left.any() and right.any()
    assert not (left & right).any()
    assert (flat[:, 0].numpy()[left] <= 0.5).all()
    assert (flat[:, 0].numpy()[right] >= 0.5).all()


def test_basin_lock_off_takes_the_whole_domain():
    _, _, flat = build_grid(per_axis=16)
    assert basin_mask((0.2, 0.5), flat, basin_lock=False).all()


# ── tie statistics ───────────────────────────────────────────────────────────

def test_tie_set_on_a_flat_surface_is_everything():
    mask = np.ones((8, 8), dtype=bool)
    tie, thr = _tie_set(np.ones((8, 8)), mask)
    assert tie.all()
    assert thr == pytest.approx(0.99)


def test_tie_set_on_a_single_peak_is_the_peak():
    vals = np.zeros((8, 8))
    vals[3, 4] = 1.0
    tie, _ = _tie_set(vals, np.ones((8, 8), dtype=bool))
    assert tie.sum() == 1 and tie[3, 4]


def test_tie_set_respects_the_mask():
    # The maximum outside the mask must not set the threshold — the statistic is
    # about the region the loop can propose in, not the whole domain.
    vals = np.zeros((4, 4))
    vals[0, 0] = 10.0     # outside
    vals[3, 3] = 1.0      # inside
    mask = np.zeros((4, 4), dtype=bool)
    mask[2:, 2:] = True
    tie, thr = _tie_set(vals, mask)
    assert thr == pytest.approx(0.99)
    assert tie.sum() == 1 and tie[3, 3]


def test_span_of_a_single_cell_is_zero():
    X0, X1, _ = build_grid(per_axis=8)
    sel = np.zeros((8, 8), dtype=bool)
    sel[2, 5] = True
    assert _span(X0, X1, sel) == 0.0


def test_span_of_everything_is_the_domain_diagonal():
    X0, X1, _ = build_grid(per_axis=8)
    assert _span(X0, X1, np.ones((8, 8), dtype=bool)) == pytest.approx(np.sqrt(2.0))


def test_stats_separate_a_tie_from_a_peak():
    # The distinction the whole figure exists to draw: a flat EI reads tie=100%
    # spanning the region, a peaked one reads a hair of it.
    X0, X1, _ = build_grid(per_axis=16)
    mask = np.ones((16, 16), dtype=bool)
    mu = np.zeros((16, 16))
    sd = np.ones((16, 16))

    flat = surface_stats(X0, X1, mu, sd, np.ones((16, 16)), mask)
    assert flat["ei_tie_frac"] == pytest.approx(1.0)
    assert flat["ei_tie_span_frac"] == pytest.approx(1.0)
    assert flat["sd_plateau_frac"] == pytest.approx(1.0)

    peak = np.zeros((16, 16))
    peak[8, 8] = 1.0
    sharp = surface_stats(X0, X1, mu, sd, peak, mask)
    assert sharp["ei_tie_frac"] == pytest.approx(1 / 256)
    assert sharp["ei_tie_span"] == 0.0


def test_mu_flatness_is_a_fraction_of_the_domain_range():
    X0, X1, _ = build_grid(per_axis=8)
    mu = np.tile(np.linspace(0.0, 1.0, 8), (8, 1))     # varies along x0
    mask = np.zeros((8, 8), dtype=bool)
    mask[:, :4] = True                                  # left half only
    st = surface_stats(X0, X1, mu, np.ones((8, 8)), np.ones((8, 8)), mask)
    assert st["mu_ptp_domain"] == pytest.approx(1.0)
    assert st["mu_ptp_basin"] == pytest.approx(3 / 7)
    assert st["mu_flatness"] == pytest.approx(3 / 7)


# ── rail detection ───────────────────────────────────────────────────────────

def test_rail_report_flags_a_lengthscale_on_its_upper_bound():
    hits, prox = rail_report(_Rec(0, [LENGTHSCALE_BOUNDS[1], 0.3], 1.0))
    assert [h[0] for h in hits] == ["lengthscale[0]"]
    assert hits[0][2] == "upper"
    assert prox == pytest.approx(1.0)


def test_rail_report_flags_the_lower_bound_too():
    hits, _ = rail_report(_Rec(0, [0.3, LENGTHSCALE_BOUNDS[0]], 1.0))
    assert hits == [("lengthscale[1]", pytest.approx(LENGTHSCALE_BOUNDS[0]), "lower")]


def test_pinned_outputscale_does_not_read_as_railed():
    # baseline pins the outputscale at 1.0 strictly inside (0.1, 10). If that
    # ever reads as railed, every round is flagged and the selector is useless.
    hits, _ = rail_report(_Rec(0, [0.3, 0.3], 1.0))
    assert hits == []


def test_rail_report_still_flags_a_free_outputscale():
    # Guards the reason both parameters are checked rather than just the
    # lengthscale: unpinning the outputscale must not silently disable detection.
    hits, _ = rail_report(_Rec(0, [0.3, 0.3], OUTPUTSCALE_BOUNDS[1]))
    assert hits == [("outputscale", pytest.approx(OUTPUTSCALE_BOUNDS[1]), "upper")]


def test_rail_report_tolerates_a_round_with_no_fit():
    assert rail_report(_Rec(0, None, None)) == ([], 0.0)


def test_railed_and_closest_pick_the_right_rounds():
    log = [_Rec(0, [0.5, 0.5], 1.0),
           _Rec(1, [1.9, 0.5], 1.0),
           _Rec(2, [LENGTHSCALE_BOUNDS[1], 0.5], 1.0)]
    assert railed_rounds(log) == [2]
    assert closest_to_rail(log) == 2
    # With nothing railed the fallback is still the most extreme round, so the
    # probe always has something to render.
    assert closest_to_rail(log[:2]) == 1


def test_closest_to_rail_is_none_without_any_fit():
    assert closest_to_rail([_Rec(0, None, None)]) is None


# ── end to end ───────────────────────────────────────────────────────────────

@pytest.mark.slow
def test_plot_rail_maps_writes_a_figure_and_sane_stats(tmp_path: Path):
    tree, log = run_dynamic_sfr(
        WARMUP_ROUNDS + 3, BOUNDS, utility(1.0), CENTER_A,
        policy=BacktrackPolicy(tau=2.0, warm_rounds=0, forced_rounds=3),
        weight_fn=ExpProductWeight(beta=1.0, gamma=1.0),
        warmup_rounds=WARMUP_ROUNDS, seed=3, capture_models=True,
    )
    r = len(log) - 1
    out = tmp_path / "maps.png"
    # per_axis is cut down from the default 64: this is exercising the plumbing,
    # and a real qLogNEI pass over 4096 points is the slowest thing in the test.
    stats = plot_rail_maps(tree, log, r, out, flip=1.0, arm="weighted-EI",
                           seed=3, per_axis=16)

    assert out.exists() and out.stat().st_size > 0
    assert stats["round"] == r
    assert 0.0 < stats["ei_tie_frac"] <= 1.0
    assert 0.0 <= stats["sd_plateau_frac"] <= 1.0
    assert stats["n_basin_cells"] > 0
    assert stats["ei_max_basin"] <= stats["ei_max_domain"] + 1e-12
    assert stats["mu_ptp_basin"] <= stats["mu_ptp_domain"] + 1e-12
    # x_B is the round's winner — the frontier the weights key on. If these ever
    # disagree the overlay is marking the wrong point.
    assert (stats["x_b0"], stats["x_b1"]) == pytest.approx(tuple(log[r].active_x))
    # The in-basin argmax must lie in the basin; the global one need not.
    assert basin_mask(
        (stats["x_b0"], stats["x_b1"]),
        torch.tensor([[stats["ei_argmax_basin0"], stats["ei_argmax_basin1"]]],
                     dtype=torch.float64),
    )[0]


@pytest.mark.slow
def test_plot_rail_maps_refuses_a_round_with_no_model(tmp_path: Path):
    _, log = run_dynamic_sfr(
        WARMUP_ROUNDS + 1, BOUNDS, utility(1.0), CENTER_A,
        warmup_rounds=WARMUP_ROUNDS, seed=3, capture_models=False,
    )
    tree, _ = run_dynamic_sfr(
        WARMUP_ROUNDS + 1, BOUNDS, utility(1.0), CENTER_A,
        warmup_rounds=WARMUP_ROUNDS, seed=3, capture_models=False,
    )
    with pytest.raises(ValueError, match="capture_models"):
        plot_rail_maps(tree, log, 0, tmp_path / "x.png", per_axis=8)
