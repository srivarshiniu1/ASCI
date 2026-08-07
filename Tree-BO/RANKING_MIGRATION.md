# Task: migrate elicitation from pick-one to rank-three

Repo: `Tree-BO/`. Work through the stages in order. **Run the full test suite after each
stage and stop if it is red.** Do not start the next stage until the current one is green.

Ordinal rankings only — the designer orders the 3 candidates 1/2/3. There are no
cardinal ratings, no magnitudes, no scale. Do not introduce any rating-valued field.

---

## Context you need before touching anything

Read these first: `branch_tree.py` (Edge/Node/Tree, `record_selection`, `d_topo`),
`weights.py` (`edge_features`), `weighted_gp.py` (`sigma_from_weights`,
`ScaledProbitLikelihood`), `fit_weights.py` (`HoldoutEvaluator`).

Today one round emits **2** edges: `a≻b`, `a≻c` (`Tree.record_selection`,
`branch_tree.py:130`). After this change a round emits **3**: `a≻b`, `a≻c`, `b≻c`.

Two facts that determine the design:

1. **`d_topo` already handles the new edge correctly.** `Tree.d_topo`
   (`branch_tree.py:246`) anchors an edge at `lca(winner, loser)`. For two siblings
   `b`, `c` the LCA is their shared parent — i.e. the node the round was generated
   from. So the loser-vs-loser edge gets exactly the same topological anchor as the
   two winner edges, automatically. **Do not add an `origin_node` field to `Edge`.**
   The LCA anchoring already encodes it.

2. **Only the spatial anchor is wrong.** `edge_features` (`weights.py:79`) sets
   `x_e = tree.node(e.winner).x`. For a `b≻c` edge the winner is `b`, a rejected
   sibling, so the edge anchors away from `x_B` and `g_spatial` down-weights it —
   discounting new information via the mechanism that is supposed to protect locality.
   Stage 3 fixes this. Nothing else in the weighting apparatus changes shape.

`weights.py`, `fit_weights.py` and `weighted_gp.py` keep their current interfaces
throughout. Edges are still edges.

---

## Stage 1 — `Tree.record_ranking`

In `branch_tree.py`, add alongside `record_selection` (keep `record_selection`; do not
delete or reimplement it in terms of the new method yet):

```python
def record_ranking(self, ordered: list[int], round: int) -> list[Edge]:
    """Record a full ordering, best first. Emits one edge per ordered pair."""
```

For `[a, b, c]` emit `a≻b`, `a≻c`, `b≻c`, **in that order**. Raise on duplicate ids or
fewer than 2 entries. Make edge order deterministic — downstream weight arrays are
positionally aligned with `tree.edges` and several tests index into them.

Tests in `test_tree.py`:
- `[a,b,c]` emits exactly 3 edges in the documented order
- pairwise-completeness: every ordered pair appears exactly once
- `record_ranking([a,b])` is equivalent to `record_selection(a,[b])`
- duplicate ids raise; immutability invariants (I1/I2) still hold
- `d_topo` of the `b≻c` edge equals `d_topo` of the `a≻b` edge when the active node is
  the shared parent — this is the LCA-anchoring property from above, assert it
  explicitly so a future refactor cannot silently break it

## Stage 2 — ranking oracle

In `baseline.py`, next to `make_probit_oracle` (~line 297), add `make_probit_ranking_oracle`
with the same signature and noise model, returning `list[int]` — the candidate indices
sorted by descending noisy utility (`torch.argsort(u, descending=True)`), not `argmax`.
Same generator/seed semantics, so a fixed seed reproduces the same draws.

Test: with `s=0` the first element equals `make_oracle`'s choice on the same candidates;
with `s>0` and a fixed seed the ordering is reproducible; the return is always a
permutation of `range(n)`.

## Stage 3 — spatial anchor for loser-vs-loser edges

In `weights.py`, extend `edge_features` with a keyword-only argument controlling the
spatial anchor. Default must reproduce today's behaviour exactly (`winner`), so no
existing result changes unless the flag is set:

- `"winner"` — current behaviour, `x_e = x_winner`
- `"midpoint"` — `x_e = (x_winner + x_loser) / 2`

Thread the choice through the `WeightFunction` implementations without changing the
`__call__` signature — construction-time parameter on the frozen dataclasses, exposed in
`params` so it appears in sweep logs.

Test that under `"midpoint"` a loser-vs-loser edge whose two endpoints straddle `x_B`
gets materially higher weight than under `"winner"`, and that on a chain with no
branching the two settings agree to within the tolerance you'd expect.

**Do not pick a default here.** Both settings must run; the choice is Stage 6's
experiment. See "Research decisions" below.

## Stage 4 — call sites

Four places build `winner_id` / `loser_ids` from an integer `choice` and call
`record_selection`. Convert each to consume an ordering and call `record_ranking`:

- `baseline.py:230` (helper)
- `baseline.py:369–373`
- `sfr/scripted_loop.py:179–182`
- `backtrack/run_branching.py:353–357`

`RoundRecord.choice: int` (`baseline.py:~292`) becomes `order: list[int]`. Anything
reading `record.choice` should read `record.order[0]`. Check the round callbacks —
`baseline.py:383`, `backtrack/run_branching.py:254` and `:389` pass `choice` positionally.

Gate this behind a module-level `EDGES_PER_ROUND` / `elicitation="rank"|"pick"` switch
plumbed through the loop entry points. **The 2-edge path must stay runnable** — it is the
control arm in Stage 6 and it is what `results/sfr/` was generated under.

## Stage 5 — λ correction for ranking-derived edges

A ranking of 3 has **2 degrees of freedom**, not 3: Plackett–Luce factorizes it as
`P(a first of {a,b,c}) · P(b first of {b,c})`. Emitting 3 independent probit edges
therefore over-counts precision by 3/2, because one elicitation act produced all three.

Correct by inflating σ on ranking-derived edges by `λ = sqrt(3/2) ≈ 1.2247`. Implement in
`weighted_gp.py` as a keyword-only `lam: float = 1.0` on `sigma_from_weights`, applied as
`σ_e = min(λ · σ_base / w, σ_max)` — after the `w` clamp, before the `σ_max` clamp, so the
ceiling still binds. Default 1.0 keeps every existing call byte-identical; the loop passes
`sqrt(1.5)` when running in rank mode.

Then expose λ as a fittable scalar through `HoldoutEvaluator` (`fit_weights.py:242`)
alongside β and ℓ_trust, so the theoretical value can be checked against held-out
preference accuracy rather than asserted. Report both: λ = √1.5 is the shipped default and
the methods-section justification; the fitted λ̂ is the diagnostic.

Test: λ=1 is a no-op; λ>1 monotonically increases σ_e and pulls
`predict_pair_probabilities` toward 0.5; the `σ_max` clamp still binds at large λ.

## Stage 6 — ablation

Add an experiment under `experiments/` running 2-edge vs 3-edge across seeds on the
existing `sfr` / `sign_flipped_ridge` harness, and separately across the two Stage-3
anchor settings. Report:

1. **Overall sample efficiency** — simple regret vs round, the usual curve.
2. **Backtrack-conditional regret** — regret on the first *k* rounds after each
   `set_active` move (k ≈ 3), pooled across backtrack events.

(2) is the result that matters. The mechanism argument is that the loser-vs-loser edge
pays off specifically at a revisited rejected node, because `a≻c` points back at the
abandoned branch and `b≻c` is the only edge giving a forward direction. If the gap in (2)
is larger than the gap in (1), the extra edge is doing branching-specific work rather than
just adding data — that is the claim worth writing up. Use `backtrack/run_branching.py`
for the runs, since it already has the trigger and resume machinery.

---

## Research decisions — surface, do not resolve

Stop and report rather than choosing:

- **Ties.** Rank-only elicitation forces a decision at 2nd-vs-3rd, which is the designer's
  least-considered judgment, and without magnitudes there is no gap term to down-weight
  it automatically. The interface should allow an explicit tie at 2nd/3rd. For v1: emit no
  edge for a tied pair, but **log the tie rate** as a study statistic. Add the tie path to
  `record_ranking` (accept `list[int | list[int]]` or a separate `ties` argument) but leave
  the UI affordance out of scope here.
- **`x_e` convention.** Stage 3 makes it a flag rather than picking a default on purpose.
  Midpoint is the more consistent reading of the convention (utility rises from loser to
  winner, so the gradient lives between them) but for a loser-vs-loser edge whose endpoints
  straddle the winner it can land the least-reliable observation nearest `x_B`. Decide from
  Stage 6, not from taste.
- **Lineage exemption.** If your local tree has a lineage-exemption predicate on
  `edge_features` (it is not in the pushed snapshot — GitHub shows a single squashed
  commit), check whether it keys on edge *endpoints*. If it does, a loser-vs-loser edge
  will be classed foreign even though it was generated at an active-lineage node. The fix
  is to key the predicate on `lca(winner, loser)` — consistent with `d_topo`, and no new
  `Edge` field needed. Report what you find before changing it.

## Out of scope

Do not touch `weights.py`'s weight-function algebra, do not unpin `OUTPUTSCALE_FIXED`, do
not replace `PairwiseGP`, do not regenerate anything under `results/`.
