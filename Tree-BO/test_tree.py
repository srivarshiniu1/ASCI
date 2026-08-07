"""Phase 1 tests — tree bookkeeping, immutability, d_topo, backtracking.

These guard the two hard invariants (nodes/edges append-only) and the property
that d_topo recomputes correctly when the active pointer moves — which is the
entire mechanism of backtracking.
"""

import pytest

from branch_tree import Tree, Node, Edge


# --------------------------------------------------------------------------- #
# Build a known tree:
# --------------------------------------------------------------------------- #

def build_tree():
    t = Tree()
    r = t.add_node((0.5,), None)
    a = t.add_node((0.5,), r)
    b = t.add_node((0.4,), a)
    c = t.add_node((0.6,), a)
    d = t.add_node((0.3,), b)
    e = t.add_node((0.7,), c)
    return t, dict(r=r, a=a, b=b, c=c, d=d, e=e)


def test_root_rules():
    t = Tree()
    t.add_node((0.0,), None)
    with pytest.raises(ValueError):
        t.add_node((1.0,), None)  # second root forbidden


def test_unknown_parent():
    t = Tree()
    t.add_node((0.0,), None)
    with pytest.raises(KeyError):
        t.add_node((1.0,), 999)


def test_depths_and_children():
    t, ids = build_tree()
    assert t.node(ids["r"]).depth == 0
    assert t.node(ids["a"]).depth == 1
    assert t.node(ids["d"]).depth == 3
    assert sorted(t.children(ids["a"])) == sorted([ids["b"], ids["c"]])


def test_nodes_are_frozen():
    t, ids = build_tree()
    node = t.node(ids["b"])
    with pytest.raises(Exception):
        node.x = (9.9,)  # frozen dataclass


def test_edge_log_append_only_and_copy_safe():
    t, ids = build_tree()
    t.add_edge(ids["b"], ids["c"], round=1)
    edges_snapshot = t.edges
    edges_snapshot.clear()  # mutate the returned copy
    assert len(t.edges) == 1  # internal log untouched


def test_self_comparison_rejected():
    t, ids = build_tree()
    with pytest.raises(ValueError):
        t.add_edge(ids["b"], ids["b"], round=1)


def test_record_selection_emits_edges():
    t, ids = build_tree()
    edges = t.record_selection(ids["b"], [ids["c"]], round=1)
    assert len(edges) == 1
    assert edges[0] == Edge(winner=ids["b"], loser=ids["c"], round=1)


def test_branch_point_detection():
    t, ids = build_tree()
    assert t.is_branch_point(ids["r"])      # root
    assert t.is_branch_point(ids["a"])      # two children
    assert not t.is_branch_point(ids["b"])  # single child
    assert t.branch_point_of(ids["d"]) == ids["a"]  # nearest fork above d
    assert t.branch_point_of(ids["b"]) == ids["a"]


def test_topo_distance_symmetry_and_zero():
    t, ids = build_tree()
    assert t.topo_distance_nodes(ids["d"], ids["d"]) == 0
    assert t.topo_distance_nodes(ids["d"], ids["e"]) == t.topo_distance_nodes(ids["e"], ids["d"])
    # d(4): r-a-b-d ; e(5): r-a-c-e ; lca=a(depth1); (3-1)+(3-1)=4 edges
    assert t.topo_distance_nodes(ids["d"], ids["e"]) == 4


def test_lca():
    t, ids = build_tree()
    assert t.lca(ids["d"], ids["e"]) == ids["a"]
    assert t.lca(ids["b"], ids["d"]) == ids["b"]


# ---------------------- d_topo + backtracking behavior --------------------- #

def test_d_topo_active_lineage_is_zero():
    """An edge anchored on the active branch point has d_topo = 0."""
    t, ids = build_tree()
    # Edge b ≻ c is anchored at lca(b,c)=a, branch_point=a.
    edge = t.add_edge(ids["b"], ids["c"], round=1)
    t.set_active(ids["d"])  # active branch point is also a
    assert t.d_topo(edge) == 0


def test_d_topo_recomputes_on_backtrack():
    """Moving the active pointer changes d_topo for a foreign edge — the core
    backtracking property. We build a fork deeper down so a foreign edge is
    genuinely topologically distant from one active node and near another."""
    t = Tree()
    r = t.add_node((0.5,), None)
    a = t.add_node((0.5,), r)
    # First branch from a:
    b = t.add_node((0.4,), a)
    b2 = t.add_node((0.35,), b)   # b now has child b2
    # b becomes a branch point by adding a second child later:
    b3 = t.add_node((0.45,), b)   # b now has two children -> branch point
    # Second branch from a:
    c = t.add_node((0.6,), a)
    c2 = t.add_node((0.65,), c)

    # A foreign comparison down the c-branch: c2 vs c (anchored at c, bp=c).
    foreign = t.add_edge(c2, c, round=2)

    # Active deep on the b-branch (active bp = b): distance b -> c.
    t.set_active(b2)
    d_far = t.d_topo(foreign)

    # Backtrack toward the fork: active = c2 (active bp = c == foreign's bp).
    t.set_active(c2)
    d_near = t.d_topo(foreign)

    assert d_near == 0
    assert d_far > d_near  # foreign edge is closer after backtracking onto it


def test_promoted_rejected_node_edge_returns_to_full_topo_weight():
    """A rejected node's losing edge becomes d_topo=0 once we make it active —
    the 'climb out of a known-deficient point' prior. Here c was rejected in
    favor of b at fork a; we later activate c."""
    t, ids = build_tree()
    losing = t.add_edge(ids["b"], ids["c"], round=1)  # c rejected here
    # While active on the b-branch, the edge is on the shared fork a -> d_topo 0
    t.set_active(ids["d"])
    assert t.d_topo(losing) == 0
    # Activating c (backtracking onto the rejected node): still anchored at a,
    # active bp also a -> 0. The edge is never deleted and stays consistent.
    t.set_active(ids["c"])
    assert t.d_topo(losing) == 0
    # And the losing edge is still in the log, unchanged.
    assert losing in t.edges


def test_set_active_mutates_nothing():
    t, ids = build_tree()
    t.add_edge(ids["b"], ids["c"], round=1)
    nodes_before = {k: t.node(k) for k in t.nodes}
    edges_before = t.edges
    t.set_active(ids["c"])
    t.set_active(ids["e"])
    assert {k: t.node(k) for k in t.nodes} == nodes_before
    assert t.edges == edges_before

# --------------------------------------------------------------------------- #
# record_ranking — rank-three elicitation (RANKING_MIGRATION stage 1)
# --------------------------------------------------------------------------- #

def build_round():
    """Root P with three candidate children a, b, c — one elicitation round."""
    t = Tree()
    p = t.add_node((0.5,), None)
    a = t.add_node((0.55,), p)
    b = t.add_node((0.45,), p)
    c = t.add_node((0.65,), p)
    return t, p, a, b, c


def test_record_ranking_emits_three_edges_in_documented_order():
    t, p, a, b, c = build_round()
    edges = t.record_ranking([a, b, c], round=1)
    assert [(e.winner, e.loser) for e in edges] == [(a, b), (a, c), (b, c)]
    assert t.edges == edges
    assert all(e.round == 1 for e in edges)


def test_record_ranking_is_pairwise_complete():
    """Every ordered pair appears exactly once, and no reversed pair appears."""
    t, p, a, b, c = build_round()
    edges = t.record_ranking([a, b, c], round=1)
    pairs = [(e.winner, e.loser) for e in edges]
    assert len(pairs) == len(set(pairs)) == 3
    for w, l in pairs:
        assert (l, w) not in pairs


def test_record_ranking_of_two_matches_record_selection():
    t1, p1, a1, b1, _ = build_round()
    t2, p2, a2, b2, _ = build_round()
    from_ranking = t1.record_ranking([a1, b1], round=2)
    from_selection = t2.record_selection(a2, [b2], round=2)
    assert [(e.winner, e.loser, e.round) for e in from_ranking] == \
           [(e.winner, e.loser, e.round) for e in from_selection]


def test_record_ranking_rejects_duplicates_and_short_input():
    t, p, a, b, c = build_round()
    with pytest.raises(ValueError):
        t.record_ranking([a, b, a], round=1)
    with pytest.raises(ValueError):
        t.record_ranking([[a, b], a], round=1)   # duplicate across a tie group
    with pytest.raises(ValueError):
        t.record_ranking([a], round=1)
    assert t.edges == []                          # nothing was appended


def test_record_ranking_is_atomic_on_unknown_id():
    """A ranking lands whole or not at all — I2 makes partial writes permanent."""
    t, p, a, b, c = build_round()
    with pytest.raises(KeyError):
        t.record_ranking([a, b, 999], round=1)
    assert t.edges == []


def test_record_ranking_ties_emit_no_edge_within_the_group():
    t, p, a, b, c = build_round()
    edges = t.record_ranking([a, [b, c]], round=1)
    assert [(e.winner, e.loser) for e in edges] == [(a, b), (a, c)]
    t2, p2, a2, b2, c2 = build_round()
    assert t2.record_ranking([[a2, b2, c2]], round=1) == []


def test_record_ranking_preserves_immutability_invariants():
    t, p, a, b, c = build_round()
    nodes_before = {k: t.node(k) for k in t.nodes}
    edges = t.record_ranking([a, b, c], round=1)
    assert {k: t.node(k) for k in t.nodes} == nodes_before   # I1
    snapshot = t.edges
    snapshot.append(Edge(winner=c, loser=a, round=99))
    assert t.edges == edges                                  # I2: log is copy-safe
    with pytest.raises(Exception):
        edges[0].winner = c                                  # frozen dataclass


def test_loser_vs_loser_edge_shares_the_lca_anchor_of_the_winner_edges():
    """LCA anchoring: b≻c is anchored at the node the round was generated from.

    This is the property that lets the third edge exist without an ``origin_node``
    field on ``Edge``. ``d_topo`` anchors a foreign edge at ``lca(winner, loser)``,
    which for two siblings is their shared parent — the same node ``a≻b`` and
    ``a≻c`` hang off. Asserted explicitly so a refactor of ``d_topo`` cannot
    silently break the assumption stage 3 rests on.
    """
    t, p, a, b, c = build_round()
    e_ab, e_ac, e_bc = t.record_ranking([a, b, c], round=1)
    assert t.lca(e_bc.winner, e_bc.loser) == p
    assert t.lca(e_ab.winner, e_ab.loser) == p
    # With the pointer on the shared parent, no *endpoint* is on the path. The
    # two decision edges therefore fall through to the fork count and score 1;
    # the informational edge is exempted by its anchor, which is that parent.
    t.set_active(p)
    assert t.d_topo(e_ab) == t.d_topo(e_ac) == 1
    assert t.d_topo(e_bc) == 0


def test_all_three_edges_of_a_round_are_lineage_while_the_run_stays_in_it():
    """One elicitation act, one weight — the whole round is own history.

    The two decision edges qualify on their endpoints (the winner is active).
    The informational edge qualifies on its anchor: neither of its endpoints can
    ever reach the path, since neither was selected, so an endpoint-only test
    classed it foreign from birth and let the spatial term decay it to zero on
    an unbranched chain. It is a preference expressed at this node, in this
    round, alongside the two edges beside it.
    """
    t, p, a, b, c = build_round()
    e_ab, e_ac, e_bc = t.record_ranking([a, b, c], round=1)
    t.set_active(a)
    for e in (e_ab, e_ac, e_bc):
        assert t.is_lineage_edge(e) and t.d_topo(e) == 0


def test_informational_edge_goes_foreign_when_the_run_leaves_its_subtree():
    """The exemption is scoped to the branch, not granted forever.

    Once the run is somewhere the round's anchor is no longer an ancestor of,
    the informational edge is news from a branch it did not take, and is
    discounted like any other foreign evidence.
    """
    t = Tree()
    root = t.add_node((0.5,), None)
    p = t.add_node((0.5,), root)
    a = t.add_node((0.50,), p)
    b = t.add_node((0.45,), p)
    c = t.add_node((0.65,), p)
    _, _, e_bc = t.record_ranking([a, b, c], round=0)

    t.set_active(a)
    assert t.is_lineage_edge(e_bc), "inside the round's own subtree"

    other = t.add_node((0.1,), root)          # a different branch off the root
    t.set_active(other)
    assert not t.is_lineage_edge(e_bc), "anchor p is no longer on the path"
    assert t.d_topo(e_bc) >= 1


# --------------------------------------------------------------------------- #
# emit_round — the extracted round helper (RANKING_MIGRATION stage 4a)
# --------------------------------------------------------------------------- #

def _hand_written_block(tree, node_ids, candidates, oracle, r):
    """The five-call-site block emit_round replaced, verbatim.

    Kept as the oracle-of-record for the refactor: stage 4a's whole claim is
    that emit_round is this block, so the claim is asserted against a copy of it
    rather than against a restatement of what it was believed to do.
    """
    choice = oracle(candidates)
    winner_id = node_ids[choice]
    loser_ids = [nid for i, nid in enumerate(node_ids) if i != choice]
    tree.record_selection(winner_id, loser_ids, round=r)
    tree.set_active(winner_id)
    return choice


@pytest.mark.parametrize("choice", [0, 1, 2])
def test_emit_round_pick_matches_the_block_it_replaced(choice):
    """Same edges, same order, same active pointer — for every winner index."""
    from branch_tree import emit_round

    oracle = lambda cands: choice
    t_new, p_new, *cands_new = build_round()
    t_old, p_old, *cands_old = build_round()

    order = emit_round(t_new, cands_new, None, oracle, round=4)
    _hand_written_block(t_old, cands_old, None, oracle, 4)

    assert [(e.winner, e.loser, e.round) for e in t_new.edges] == \
           [(e.winner, e.loser, e.round) for e in t_old.edges]
    assert t_new.active == t_old.active
    assert order[0] == choice


@pytest.mark.parametrize("choice", [0, 1, 2])
def test_emit_round_preserves_original_loser_index_order(choice):
    """Load-bearing: edge order is the positional alignment weights.py assumes."""
    from branch_tree import emit_round

    t, p, a, b, c = build_round()
    node_ids = [a, b, c]
    order = emit_round(t, node_ids, None, lambda cands: choice, round=0)

    assert order == [choice] + [i for i in range(3) if i != choice]
    losers = [node_ids[i] for i in range(3) if i != choice]
    assert [e.loser for e in t.edges] == losers
    assert all(e.winner == node_ids[choice] for e in t.edges)


def test_emit_round_advance_false_leaves_the_pointer_alone():
    from branch_tree import emit_round

    t, p, a, b, c = build_round()
    t.set_active(p)
    emit_round(t, [a, b, c], None, lambda cands: 1, round=0, advance=False)
    assert t.active == p
    assert len(t.edges) == 2


def test_emit_round_rejects_unknown_mode():
    from branch_tree import emit_round

    t, p, a, b, c = build_round()
    with pytest.raises(ValueError):
        emit_round(t, [a, b, c], None, lambda cands: 0, round=0, mode="rate")


# --------------------------------------------------------------------------- #
# emit_round rank mode (RANKING_MIGRATION stage 4b)
# --------------------------------------------------------------------------- #

def test_emit_round_rank_emits_three_edges():
    from branch_tree import emit_round

    t, p, a, b, c = build_round()
    node_ids = [a, b, c]
    order = emit_round(t, node_ids, None, lambda cands: [2, 0, 1],
                       round=0, mode="rank")
    assert order == [2, 0, 1]
    assert [(e.winner, e.loser) for e in t.edges] == [(c, a), (c, b), (a, b)]
    assert t.active == c


def test_emit_round_rank_and_pick_agree_on_the_winner():
    """Same underlying judgment, so the frontier moves to the same node.

    The rank log contains the same two winner edges plus the loser-vs-loser one,
    but **not necessarily in the same order**: pick mode emits losers in
    candidate-index order, rank mode in elicited-preference order. Since weight
    vectors align positionally with ``tree.edges``, an arm swap permutes the
    weight vector as well as lengthening it — the two logs are not a prefix of
    one another, and stage 6 cannot pair them up row by row.
    """
    from branch_tree import emit_round

    t_pick, _, *ids_pick = build_round()
    t_rank, _, *ids_rank = build_round()
    emit_round(t_pick, ids_pick, None, lambda c: 1, round=0)
    emit_round(t_rank, ids_rank, None, lambda c: [1, 2, 0], round=0, mode="rank")

    assert t_pick.active == t_rank.active
    assert len(t_pick.edges) == 2 and len(t_rank.edges) == 3

    pick_pairs = {(e.winner, e.loser) for e in t_pick.edges}
    rank_pairs = {(e.winner, e.loser) for e in t_rank.edges}
    assert pick_pairs < rank_pairs                    # proper superset
    extra = rank_pairs - pick_pairs
    assert len(extra) == 1
    (w, l), = extra
    assert w not in {e.winner for e in t_pick.edges}  # the extra edge is loser-vs-loser


def test_emit_round_rank_supports_a_tied_position():
    from branch_tree import emit_round

    t, p, a, b, c = build_round()
    order = emit_round(t, [a, b, c], None, lambda cands: [0, [1, 2]],
                       round=0, mode="rank")
    assert order == [0, 1, 2]
    assert [(e.winner, e.loser) for e in t.edges] == [(a, b), (a, c)]


@pytest.mark.parametrize("bad", [[0, 1], [0, 1, 1], [0, 1, 3], [0, 1, 2, 2]])
def test_emit_round_rank_rejects_a_non_permutation(bad):
    """A malformed ordering must raise, not silently drop a candidate."""
    from branch_tree import emit_round

    t, p, a, b, c = build_round()
    with pytest.raises(ValueError):
        emit_round(t, [a, b, c], None, lambda cands: bad, round=0, mode="rank")
