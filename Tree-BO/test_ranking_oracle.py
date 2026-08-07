"""Stage 2 tests — the rank-three probit oracle.

Guards the three properties the migration relies on: the ordering is a genuine
permutation, it degenerates to the existing pick-one oracle at s=0, and it is
reproducible under a fixed generator so a seeded sweep stays a seeded sweep.
"""

import torch

from baseline import make_oracle, make_probit_oracle, make_probit_ranking_oracle


def true_fn(x: torch.Tensor) -> torch.Tensor:
    """Monotone in the single design coordinate — a known ground-truth order."""
    return -((x - 0.9) ** 2).sum(dim=-1)


CANDS = torch.tensor([[0.1], [0.9], [0.5]], dtype=torch.float64)


def test_returns_a_permutation():
    oracle = make_probit_ranking_oracle(true_fn, s=0.3,
                                        rng=torch.Generator().manual_seed(0))
    for _ in range(20):
        order = oracle(CANDS)
        assert sorted(order) == [0, 1, 2]
        assert all(isinstance(i, int) for i in order)


def test_noiseless_ordering_is_the_true_ordering():
    order = make_probit_ranking_oracle(true_fn, s=0.0)(CANDS)
    assert order == [1, 2, 0]          # utilities: 0.9 > 0.5 > 0.1


def test_noiseless_first_element_matches_make_oracle():
    order = make_probit_ranking_oracle(true_fn, s=0.0)(CANDS)
    assert order[0] == make_oracle(true_fn)(CANDS)


def test_fixed_seed_is_reproducible():
    a = make_probit_ranking_oracle(true_fn, s=0.5,
                                   rng=torch.Generator().manual_seed(7))
    b = make_probit_ranking_oracle(true_fn, s=0.5,
                                   rng=torch.Generator().manual_seed(7))
    assert [a(CANDS) for _ in range(10)] == [b(CANDS) for _ in range(10)]


def test_shares_the_noise_stream_with_the_pick_one_oracle():
    """Same draws in the same order, so an arm swap is not a reseed.

    The rank oracle's first element must equal what ``make_probit_oracle`` would
    have chosen from the identical epsilon vector — otherwise the 2-edge control
    arm and the 3-edge arm would diverge on noise as well as on elicitation, and
    stage 6 could not attribute the difference.
    """
    pick = make_probit_oracle(true_fn, s=0.5,
                              rng=torch.Generator().manual_seed(11))
    rank = make_probit_ranking_oracle(true_fn, s=0.5,
                                      rng=torch.Generator().manual_seed(11))
    for _ in range(10):
        assert rank(CANDS)[0] == pick(CANDS)


def test_ordering_is_internally_consistent():
    """One epsilon draw per candidate, so the induced preferences are acyclic."""
    oracle = make_probit_ranking_oracle(true_fn, s=1.0,
                                        rng=torch.Generator().manual_seed(3))
    for _ in range(50):
        order = oracle(CANDS)
        rank = {nid: pos for pos, nid in enumerate(order)}
        pairs = [(order[i], order[j])
                 for i in range(len(order)) for j in range(i + 1, len(order))]
        for w, l in pairs:
            assert rank[w] < rank[l]
            assert (l, w) not in pairs


# --------------------------------------------------------------------------- #
# invoke_round_callback — opt-in ordering (RANKING_MIGRATION stage 4b)
# --------------------------------------------------------------------------- #

from baseline import invoke_round_callback


def test_legacy_callback_is_called_without_order():
    """The existing four-positional shape must keep working untouched."""
    seen = {}

    def legacy(r, model, candidates, choice):
        seen.update(r=r, choice=choice)

    invoke_round_callback(legacy, 3, None, None, 1, order=[1, 2, 0])
    assert seen == {"r": 3, "choice": 1}


def test_opted_in_callback_receives_the_full_ordering():
    seen = {}

    def modern(r, model, candidates, choice, order=None):
        seen.update(choice=choice, order=order)

    invoke_round_callback(modern, 3, None, None, 1, order=[1, 2, 0])
    assert seen == {"choice": 1, "order": [1, 2, 0]}


def test_kwargs_callback_counts_as_opted_in():
    seen = {}

    def flexible(r, model, candidates, choice, **kw):
        seen.update(choice=choice, **kw)

    invoke_round_callback(flexible, 3, None, None, 2, order=[2, 0, 1])
    assert seen == {"choice": 2, "order": [2, 0, 1]}


def test_winner_marker_still_works_in_a_legacy_consumer():
    """The silent-failure mode this dispatch exists to prevent.

    Both diagnostic consumers mark the winner with ``if i == choice``. Had the
    ordering been widened into the positional, that comparison would be False
    for every i — no exception, just a figure with no winner marked.
    """
    marked = []

    def plotting_callback(r, model, candidates, choice):
        for i in range(3):
            if i == choice:
                marked.append(i)

    invoke_round_callback(plotting_callback, 0, None, None, 2, order=[2, 0, 1])
    assert marked == [2]
