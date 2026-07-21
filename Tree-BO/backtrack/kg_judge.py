"""One-step Knowledge Gradient judge for backtrack candidate selection.

After the EI trigger in BacktrackPolicy fires, the KG judge refines the
selection among the top-m EI-ranked candidates by estimating the value of
one fantasy pairwise comparison with the incumbent.

For candidate node n at location x_n:
  1. Compute P(f(x_n) > f(x_inc)) from the GP's joint predictive.
  2. Fantasy win:  add (x_n > x_inc) to dataset, refit GP, record max mean.
  3. Fantasy loss: add (x_inc > x_n) to dataset, refit GP, record max mean.
  4. KG(n) = P_win * max_mean_win + P_loss * max_mean_loss - current_max_mean

A node with HIGH posterior uncertainty will have:
  * P_win closer to 0.5 (the duel is more informative)
  * A larger spread between max_mean_win and max_mean_loss
and therefore a larger KG score than an equally-positioned but low-uncertainty
node whose outcome is already decided.

Returns a list of KGResult sorted best-first by kg_score.
Runtime is logged at INFO level for each node and in total.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor
from torch.distributions import Normal

from botorch.models import PairwiseGP

from branch_tree import Tree
from baseline import _fit_pairwise_gp, _tree_to_model_inputs

_log = logging.getLogger(__name__)
_STANDARD_NORMAL = Normal(torch.tensor(0.0, dtype=torch.float64),
                          torch.tensor(1.0, dtype=torch.float64))


# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------

@dataclass
class KGResult:
    """KG evaluation for one candidate resume node."""
    node_id:    int
    kg_score:   float   # E[max posterior mean after duel] - current_max_mean
    win_prob:   float   # P(candidate beats incumbent) under current posterior
    score_win:  float   # max posterior mean if candidate wins the fantasy duel
    score_loss: float   # max posterior mean if candidate loses the fantasy duel
    runtime_s:  float   # wall-clock seconds for this node's evaluation


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _max_posterior_mean(model: PairwiseGP, eval_grid: Tensor) -> float:
    """Max posterior mean over eval_grid under torch.no_grad."""
    with torch.no_grad():
        mu = model.posterior(eval_grid).mean.squeeze(-1)   # (M,)
    return float(mu.max())


def _win_prob(model: PairwiseGP, x_f: Tensor, x_inc: Tensor) -> float:
    """P(f(x_f) > f(x_inc)) from the GP's joint predictive distribution.

    Computes Φ(Δμ / sqrt(Δvar)) where:
      Δμ   = μ(x_f) - μ(x_inc)
      Δvar = Cov(x_f, x_f) + Cov(x_inc, x_inc) - 2 * Cov(x_f, x_inc)
    from the posterior covariance matrix at the pair [x_f, x_inc].
    """
    X = torch.stack([x_f.reshape(-1), x_inc.reshape(-1)], dim=0)   # (2, d)
    with torch.no_grad():
        post = model.posterior(X)
        mu  = post.mean.squeeze(-1)                  # (2,)  or (1, 2)
        cov = post.covariance_matrix                 # (2, 2) or (1, 2, 2)

    # Normalise shapes regardless of batch dimension
    if mu.dim() > 1:
        mu = mu.reshape(-1)
    if cov.dim() == 3:
        cov = cov.squeeze(0)

    diff_mu  = float(mu[0] - mu[1])
    diff_var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    diff_var = max(diff_var, 1e-12)    # numerical floor

    z = torch.tensor(diff_mu / diff_var ** 0.5, dtype=torch.float64)
    return float(_STANDARD_NORMAL.cdf(z))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def kg_judge(
    model: PairwiseGP,
    candidate_node_ids: list[int],
    tree: Tree,
    eval_grid: Tensor,
    noise_scale: float = 1.0,
    seed: Optional[int] = None,
    round_idx: int = 0,
) -> list[KGResult]:
    """Compute one-step KG scores for each candidate resume node.

    Parameters
    ----------
    model:
        Fitted PairwiseGP — the current posterior.
    candidate_node_ids:
        Resume nodes to score (typically top-m by EI, pre-filtered by
        BacktrackPolicy before calling this function).
    tree:
        Current tree; ``tree.active`` is the incumbent for fantasy duels.
    eval_grid:
        (M, d) tensor used to evaluate max posterior mean.
    noise_scale:
        Retained for API consistency; the probit noise scale is internal
        to PairwiseGP and not separately needed here.
    seed:
        Forwarded to ``_fit_pairwise_gp`` for reproducible fantasy refits.
        Defaults to 0 when None.
    round_idx:
        Round index forwarded to ``_fit_pairwise_gp`` for seed derivation.

    Returns
    -------
    list[KGResult]
        Sorted by ``kg_score`` descending (best candidate first).
        Empty if ``candidate_node_ids`` is empty.

    Notes
    -----
    Runtime per node and total is logged at INFO level.  Access via::

        import logging
        logging.getLogger("backtrack.kg_judge").setLevel(logging.INFO)
    """
    t_start = time.perf_counter()

    _run_seed = seed if seed is not None else 0
    current_max = _max_posterior_mean(model, eval_grid)

    inc_id      = tree.active
    x_inc       = torch.tensor(tree.node(inc_id).x, dtype=torch.float64)
    datapoints, comparisons = _tree_to_model_inputs(tree)
    fantasy_idx = datapoints.shape[0]   # new point will occupy this row

    results: list[KGResult] = []

    for node_id in candidate_node_ids:
        t0 = time.perf_counter()

        x_f = torch.tensor(tree.node(node_id).x, dtype=torch.float64)   # (d,)

        # --- win probability under current posterior ---
        p_win  = _win_prob(model, x_f, x_inc)
        p_loss = 1.0 - p_win

        # --- extended dataset: append fantasy point x_f ---
        dp_ext = torch.cat([datapoints, x_f.unsqueeze(0)], dim=0)        # (n+1, d)

        # --- fantasy outcome 1: x_f wins (fantasy_idx beats inc_id) ---
        comps_win = torch.cat(
            [comparisons,
             torch.tensor([[fantasy_idx, inc_id]], dtype=torch.long)],
            dim=0,
        )
        m_win  = _fit_pairwise_gp(dp_ext, comps_win,
                                   run_seed=_run_seed, round_idx=round_idx)
        score_win = _max_posterior_mean(m_win, eval_grid) if m_win is not None else current_max

        # --- fantasy outcome 2: incumbent wins (inc_id beats fantasy_idx) ---
        comps_loss = torch.cat(
            [comparisons,
             torch.tensor([[inc_id, fantasy_idx]], dtype=torch.long)],
            dim=0,
        )
        m_loss = _fit_pairwise_gp(dp_ext, comps_loss,
                                   run_seed=_run_seed, round_idx=round_idx)
        score_loss = _max_posterior_mean(m_loss, eval_grid) if m_loss is not None else current_max

        kg_score  = p_win * score_win + p_loss * score_loss - current_max
        runtime_s = time.perf_counter() - t0

        _log.info(
            "kg_judge node=%d  kg=%.4f  p_win=%.3f  "
            "s_win=%.4f  s_loss=%.4f  t=%.2fs",
            node_id, kg_score, p_win, score_win, score_loss, runtime_s,
        )
        results.append(KGResult(
            node_id=node_id,
            kg_score=kg_score,
            win_prob=p_win,
            score_win=score_win,
            score_loss=score_loss,
            runtime_s=runtime_s,
        ))

    total_s = time.perf_counter() - t_start
    _log.info("kg_judge: %d candidates evaluated in %.2fs total",
              len(results), total_s)

    results.sort(key=lambda r: r.kg_score, reverse=True)
    return results
