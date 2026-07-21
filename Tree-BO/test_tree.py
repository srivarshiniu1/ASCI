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