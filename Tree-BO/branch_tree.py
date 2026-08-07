""" Tree structure, immutable comparison-edge log, active pointer, d_topo.

Pure bookkeeping. No torch, no GP.  Two hard invariants are enforced:

  (I1) Nodes are append-only. A node's (id, x, parent, depth, branch_point) are
       fixed at creation and never mutated or deleted.
  (I2) The comparison-edge log is append-only. An edge (winner, loser, round) is
       a permanent fact about one comparison and is never deleted or relabeled.

A "rejection" is therefore an *edge*, not a node label. Backtracking to a
rejected node and exploring from it is fully consistent with its old losing edge
the edge stays in the log, and its weight is recomputed , not erased.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Node:
    """A design stored at a tree node. Immutable (frozen) by invariant I1.

    Attributes
    ----------
    id:
        Stable integer identifier, assigned at creation, never reused.
    x:
        Normalized design location in [0,1]^d, stored as a plain tuple of floats

    parent:
        Parent node id, or ``None`` for the root.
    depth:
        Root has depth 0; each child is parent.depth + 1.
    Branch-point membership is not stored here: it is a property of the tree's
    current shape, so ``Tree.is_branch_point`` and ``Tree.branch_point_of``
    compute it on demand. ``d_topo`` does not use it — it measures an edge
    against the active path, not between branch points (see ``Tree.d_topo``).
    """

    id: int
    x: tuple[float, ...]
    parent: Optional[int]
    depth: int


@dataclass(frozen=True)
class Edge:
    """A single preference comparison: ``winner`` was chosen over ``loser``.

    Immutable by invariant I2. ``round`` records when the comparison happened.
    The edge is independent of tree position: it remains true regardless of
    which node is later made active. Both winner and loser are node ids.
    """

    winner: int
    loser: int
    round: int
    #: True for a comparison between two *rejected* designs — the ``c ≻ b`` of a
    #: rank-three round. Such an edge reports a preference the designer
    #: expressed, but not a decision the search acted on: its winner was not
    #: selected and never becomes active, so neither endpoint can ever reach the
    #: active path on its own.
    #:
    #: Recorded rather than inferred. "Neither endpoint on the path" is also
    #: true of a decision edge from an abandoned branch, and those two must be
    #: told apart — see ``is_lineage_edge``. Defaults False, so every edge built
    #: by ``record_selection`` or ``add_edge`` is a decision edge and every
    #: pre-existing result is unaffected.
    informational: bool = False


# --------------------------------------------------------------------------- #
# Tree
# --------------------------------------------------------------------------- #

class Tree:
    """Append-only tree of designs plus an append-only comparison-edge log.

    The Tree owns:
      * ``_nodes``   : id -> Node              (append-only)
      * ``_children``: id -> list[child id]    (append-only; derived)
      * ``_edges``   : list[Edge]              (append-only)
      * ``_active``  : id of the current active node (the branch frontier B)



    """

    def __init__(self) -> None:
        self._nodes: dict[int, Node] = {}
        self._children: dict[int, list[int]] = {}
        self._edges: list[Edge] = []
        self._active: Optional[int] = None
        self._next_id: int = 0

    # ----------------------------- construction ---------------------------- #

    def add_node(self, x: tuple[float, ...], parent: Optional[int]) -> int:
        """Append a new node with design ``x`` under ``parent``. Returns its id.

        ``parent=None`` is only allowed for the very first (root) node. Raises if
        the parent is unknown or if a second root is attempted. Never mutates an
        existing node (invariant I1).
        """
        if parent is None:
            if self._nodes:
                raise ValueError("root already exists; parent=None not allowed")
            depth = 0
        else:
            if parent not in self._nodes:
                raise KeyError(f"unknown parent id {parent}")
            depth = self._nodes[parent].depth + 1

        nid = self._next_id
        self._next_id += 1
        node = Node(id=nid, x=tuple(float(v) for v in x), parent=parent, depth=depth)
        self._nodes[nid] = node
        self._children[nid] = []
        if parent is not None:
            self._children[parent].append(nid)
        if self._active is None:
            self._active = nid
        return nid

    def add_edge(self, winner: int, loser: int, round: int,
                 informational: bool = False) -> Edge:
        """Append a comparison edge ``winner ≻ loser`` (invariant I2).

        ``informational`` marks a comparison between two rejected designs; see
        ``Edge``. Defaults False — a plain decision edge.
        """
        if winner not in self._nodes:
            raise KeyError(f"unknown winner id {winner}")
        if loser not in self._nodes:
            raise KeyError(f"unknown loser id {loser}")
        if winner == loser:
            raise ValueError("winner and loser must differ")
        edge = Edge(winner=winner, loser=loser, round=round,
                    informational=informational)
        self._edges.append(edge)
        return edge

    def record_selection(self, selected: int, siblings: list[int], round: int) -> list[Edge]:
        """Convenience: record that ``selected`` beat each of its ``siblings``.

        Emits one edge ``selected ≻ s`` per sibling.
        """
        return [self.add_edge(selected, s, round) for s in siblings]

    def record_ranking(
        self, ordered: list[int | list[int]], round: int
    ) -> list[Edge]:
        """Record a full ordering, best first. Emits one edge per ordered pair.

        ``ordered`` is a list of rank positions. A position is either a single
        node id, or a list of ids **tied** at that position. For ``[a, b, c]``
        the emitted edges are ``a≻b``, ``a≻c``, ``b≻c`` — in that order.

        Edge order is deterministic and is part of the contract
        --------------------------------------------------------
        Weight vectors are positionally aligned with ``tree.edges`` (see
        ``weights.edge_features``) and both the sweeps and several tests index
        into them, so the emission order is fixed here rather than left to
        iteration accident: outer loop over the better position, inner loop over
        the worse one, members of a tied position in the order given.

        Ties emit nothing
        -----------------
        A tied position records that the designer declined to separate those
        designs, which is not the same as either ordering, so no edge is emitted
        within a tie group. Rank-only elicitation has no magnitudes, so there is
        no gap term available to down-weight a reluctant 2nd-vs-3rd call instead;
        omitting the edge is the only honest encoding. Callers that care about
        how often this happens should log the tie rate from the ordering they
        passed — the tree deliberately keeps no such counter, because a
        statistic about the *elicitation* is not a fact about the comparison log
        (invariant I2).

        Raises on a duplicate id anywhere in ``ordered``, or on fewer than two
        ids in total. A single all-tied position is legal and emits no edges.
        """
        groups: list[list[int]] = [
            list(pos) if isinstance(pos, (list, tuple)) else [pos]
            for pos in ordered
        ]

        flat = [nid for g in groups for nid in g]
        if len(flat) < 2:
            raise ValueError(
                f"record_ranking needs at least 2 ids, got {len(flat)}"
            )
        if len(set(flat)) != len(flat):
            raise ValueError(f"duplicate node id in ranking {ordered!r}")
        # Validate membership up front. ``add_edge`` would catch an unknown id
        # too, but only on reaching it — leaving the earlier pairs of the same
        # ranking permanently in the log, since I2 makes them unremovable. A
        # ranking is one elicitation act and lands whole or not at all.
        for nid in flat:
            if nid not in self._nodes:
                raise KeyError(f"unknown node id {nid}")

        edges: list[Edge] = []
        for i, better in enumerate(groups):
            # Only the top-ranked position holds designs the search acts on.
            # Everything below it won a comparison without being selected, so
            # those edges are informational — see ``Edge.informational``.
            informational = i > 0
            for worse in groups[i + 1:]:
                for w in better:
                    for l in worse:
                        edges.append(
                            self.add_edge(w, l, round, informational=informational)
                        )
        return edges

    # ------------------------------- access -------------------------------- #

    @property
    def active(self) -> int:
        if self._active is None:
            raise RuntimeError("tree is empty; no active node")
        return self._active

    def set_active(self, node_id: int) -> None:
        """Move the active pointer (the branch frontier B). Pointer-only.

        """
        if node_id not in self._nodes:
            raise KeyError(f"unknown node id {node_id}")
        self._active = node_id

    def node(self, node_id: int) -> Node:
        return self._nodes[node_id]

    def children(self, node_id: int) -> list[int]:
        return list(self._children[node_id])

    @property
    def nodes(self) -> dict[int, Node]:
        # Shallow copy of the mapping; Node objects are frozen so this is safe.
        return dict(self._nodes)

    @property
    def edges(self) -> list[Edge]:
        # Copy of the list; Edge objects are frozen. Callers cannot mutate the log.
        return list(self._edges)

    def __len__(self) -> int:
        return len(self._nodes)

    # --------------------------- tree topology ----------------------------- #

    def ancestors(self, node_id: int) -> list[int]:
        """Path of ids from ``node_id`` up to and including the root."""
        out = []
        cur: Optional[int] = node_id
        while cur is not None:
            out.append(cur)
            cur = self._nodes[cur].parent
        return out

    def is_branch_point(self, node_id: int) -> bool:
        """A node is a branch point iff it is the root, or at least two of its
        children are themselves *explored* — each having at least one child.

        """
        node = self._nodes[node_id]
        if node.parent is None:
            return True
        explored = sum(1 for c in self._children[node_id] if self._children[c])
        return explored >= 2

    def branch_point_of(self, node_id: int) -> int:
        """Nearest branch point at or above ``node_id`` (walking toward root).

        For a node on a non-branching chain this returns the fork the chain
        descends from (or the root). For a branch point itself it returns itself.
        """
        for anc in self.ancestors(node_id):
            if self.is_branch_point(anc):
                return anc
        # Unreachable: the root is always a branch point.
        raise RuntimeError("no branch point found (root should always qualify)")

    def lca(self, a: int, b: int) -> int:
        """Lowest common ancestor of nodes ``a`` and ``b``."""
        anc_a = set(self.ancestors(a))
        for anc in self.ancestors(b):
            if anc in anc_a:
                return anc
        raise RuntimeError("no common ancestor (disconnected tree?)")

    def topo_distance_nodes(self, a: int, b: int) -> int:
        """Number of tree edges on the path between nodes ``a`` and ``b``.

        ``= depth(a) + depth(b) - 2*depth(lca(a,b))``. Symmetric; zero iff a==b.
        """
        l = self.lca(a, b)
        dl = self._nodes[l].depth
        return (self._nodes[a].depth - dl) + (self._nodes[b].depth - dl)

    def path_nodes(self, a: int, b: int) -> list[int]:
        """Node ids on the unique tree path from ``a`` to ``b``, both inclusive.

        Ordered from ``a`` up to the LCA and back down to ``b``.
        """
        anc_a = self.ancestors(a)          # a .. root
        seen_a = set(anc_a)
        up_b: list[int] = []
        cur: Optional[int] = b
        while cur is not None and cur not in seen_a:
            up_b.append(cur)
            cur = self._nodes[cur].parent
        lca = cur                          # first ancestor of b that is also above a
        path: list[int] = []
        for n in anc_a:
            path.append(n)
            if n == lca:
                break
        path.extend(reversed(up_b))
        return path

    # ------------------------ d_topo for the method ------------------------ #

    def _structural_forks_between(self, upper: int, lower: int) -> int:
        """Forks strictly between ancestor ``upper`` and descendant ``lower``.

        A *structural* fork is a node with two or more children, which is a
        weaker condition than ``is_branch_point`` (two children that are each
        themselves explored). ``d_topo`` counts structural forks deliberately:
        ``is_branch_point`` only recognises a fork one round after it is made,
        so counting with it lets a weight drift purely because a sibling branch
        grew a grandchild somewhere else in the tree. The number of times you
        must choose among siblings to walk from the active path down to an edge
        is a fact about the tree's shape *now*, and that is what this counts.
        """
        n = 0
        cur = self._nodes[lower].parent
        while cur is not None and cur != upper:
            if len(self._children[cur]) >= 2:
                n += 1
            cur = self._nodes[cur].parent
        return n

    def d_topo(self, edge: Edge, active: Optional[int] = None) -> int:
        """Number of forks separating ``edge`` from the active path root->B.

        Zero **iff** ``is_lineage_edge`` — by construction, not by coincidence:
        the lineage case is answered by the predicate itself and short-circuits
        here, so the metric and the predicate cannot disagree. Everything below
        applies to foreign edges only, and every foreign edge scores >= 1.

        A foreign edge is anchored at ``lca(winner, loser)``, the node its two
        designs diverge from. That anchor hangs off the active path at the
        junction ``lca(anchor, active)``. Leaving the path at that junction is
        the first fork crossed — hence the ``1 +`` — and each further structural
        fork strictly between the junction and the anchor adds one more.

        Consequences:
          * Pure chain: every edge has an endpoint on the root->active path, so
            every edge is lineage and d_topo = 0 throughout. The topological
            factor is 1 and the weighting is spatial-only.
          * A branch abandoned at a backtrack: its edges are foreign from the
            moment the pointer moves, and score 1 immediately — the round after
            a backtrack included, before the resumed node has accumulated the
            two explored children ``is_branch_point`` would want. This is the
            metric defect the previous branch-point-to-branch-point definition
            had, where such edges read 0 for a whole round.
          * Two siblings compared off the active path — ``S ≻ T`` with the
            pointer on their sibling ``R`` — anchor at their shared parent,
            which is *on* the path. They are still one fork away: the anchor
            being on the path does not put the comparison on it.

        Integer count only; turning it into a weight is Phase 3 (weights.py).
        """
        active = self.active if active is None else active
        if self.is_lineage_edge(edge, active):
            return 0
        anchor = self.lca(edge.winner, edge.loser)
        junction = self.lca(anchor, active)
        return 1 + self._structural_forks_between(junction, anchor)

    def is_lineage_edge(self, edge: Edge, active: Optional[int] = None) -> bool:
        """True iff the comparison belongs to the branch the run is standing on.

        Satisfied two ways: either **endpoint** lies on the path root->active,
        **or** the edge's anchor ``lca(winner, loser)`` does. This is the "own
        history" predicate — the comparison is a decision taken on the way here,
        rather than news from a branch the run abandoned.

        Why the anchor counts
        ---------------------
        A rank-three round elicits three comparisons at one node ``P``: two with
        the chosen design as winner, and one between the two rejected designs
        (``c ≻ b`` for the ranking ``[a, c, b]``). All three are the same
        judgment, made at the same node, in the same breath. But neither
        endpoint of ``c ≻ b`` is ever on the active path — the run descends
        through ``a`` — so an endpoint-only test classes it foreign from the
        moment it is created, and the spatial term then charges it for a
        distance that grows every round as the run walks away from ``c`` and
        ``b``. Measured on an unbranched chain: the median foreign weight decays
        0.71 -> 0.23 (r4) -> 0.03 (r11) -> 0.000 by r26, with 23 of 28 edges
        silenced. That is a preference within the current branch being deleted
        by a mechanism built to discount *stale* evidence.

        The anchor is what the two cases actually share. ``lca(c, b) = P``, the
        node the round was generated at, and ``P`` is on the active path exactly
        while the run is still inside the subtree that round belongs to. Leave
        that subtree and the anchor leaves the path with it, so the edge becomes
        foreign at the moment it genuinely is.

        This restores anchor membership, which an earlier revision removed. Its
        objection was ``S ≻ T`` with the pointer on their sibling ``R`` — two
        designs the run never stood on, counted as own history. Under pick-one
        elicitation that edge cannot exist: every edge's winner is the round's
        chosen design, so a loser-vs-loser pair is never recorded. The case the
        objection was about is precisely the case rank-three makes real, and
        for it the anchor reading is the correct one.

        Why the loser side counts
        -------------------------
        After backtracking to a rejected node ``R``, the edge ``S ≻ R`` that
        rejected it has its *loser* on the path — ``R`` is the frontier itself.
        That edge is the run's own record of why it left, and the prior it
        encodes ("we are climbing out of a point already known to be deficient")
        is exactly what the resumed branch needs at full strength. A
        winner-only test would call it foreign and discount it.
        """
        active = self.active if active is None else active
        on_path = set(self.ancestors(active))
        if edge.winner in on_path or edge.loser in on_path:
            return True
        if not edge.informational:
            return False
        return self.lca(edge.winner, edge.loser) in on_path


# --------------------------------------------------------------------------- #
# One round of elicitation
# --------------------------------------------------------------------------- #

def emit_round(
    tree: Tree,
    node_ids: list[int],
    candidates,
    oracle,
    round: int,
    *,
    mode: str = "pick",
    advance: bool = True,
) -> list[int]:
    """Elicit one round, record the resulting edges, optionally advance the pointer.

    Returns the ordering as indices into ``node_ids``, best first. In ``"pick"``
    mode the ordering is ``[winner]`` followed by the losers in their original
    order.

    ``candidates`` is opaque here — it is handed to ``oracle`` unchanged and
    never inspected, which is what keeps this module free of torch.

    Why the loser order is part of the contract
    -------------------------------------------
    ``record_selection`` emits one edge per loser in the order given, and weight
    vectors are positionally aligned with ``tree.edges`` throughout ``weights.py``
    and ``fit_weights.py``. Emitting the losers in any order other than their
    original candidate index order therefore permutes the edge log and silently
    shifts that alignment — the run still completes, and every number in it is
    different. Hence ``order[1:]`` is built by filtering ``range(n)``, not by
    iterating a set or a dict.

    ``advance=False`` records the comparison without moving the frontier, for
    callers that decide where to go from something other than this round's
    winner.

    Modes
    -----
    ``"pick"``
        ``oracle`` returns the winner's index. Two edges for three candidates.
    ``"rank"``
        ``oracle`` returns the full ordering as indices, best first — see
        ``baseline.make_probit_ranking_oracle``. Three edges for three
        candidates, via ``record_ranking``. An element may itself be a list of
        indices tied at that position, in which case no edge is emitted within
        the group; the returned ordering is flattened either way, so
        ``order[0]`` is the winner in both modes.
    """
    if mode not in ("pick", "rank"):
        raise ValueError(f"unsupported elicitation mode {mode!r}")

    n = len(node_ids)
    groups: list[list[int]] = []
    if mode == "pick":
        choice = oracle(candidates)
        order = [choice] + [i for i in range(n) if i != choice]
    else:
        raw = oracle(candidates)
        groups = [
            list(pos) if isinstance(pos, (list, tuple)) else [pos] for pos in raw
        ]
        order = [i for g in groups for i in g]

    # Checked in both modes. A malformed ordering does not raise on its own —
    # it silently drops or double-counts a candidate, and the run completes with
    # an edge log that no longer matches the designs that were shown.
    if sorted(order) != list(range(n)):
        raise ValueError(
            f"oracle returned {order!r}, not a permutation of range({n})"
        )

    winner_id = node_ids[order[0]]
    if mode == "pick":
        loser_ids = [node_ids[i] for i in order[1:]]
        tree.record_selection(winner_id, loser_ids, round=round)
    else:
        tree.record_ranking(
            [[node_ids[i] for i in g] for g in groups], round=round
        )
    if advance:
        tree.set_active(winner_id)
    return order
