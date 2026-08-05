"""Computing weights must not write to anything the caller owns.

``rho_hat`` used to call ``kernel.to(dtype=torch.float64)``. ``nn.Module.to`` is
in-place, so that re-typed the caller's kernel as a side effect of reading it.
It mattered because of what the loops hold: a ``weight_kernel`` carried across
rounds, and — before the deepcopy — the live acquisition model's own
``covar_module``. A function that silently re-types the object the next
acquisition step will compute with is not a function you can reason about from
its call site.

The dtype conversion was itself covering for a second defect:
``_make_covar_module`` passed ``dtype=torch.float64`` to kernels that ignore the
keyword, so it returned float32 parameters. Both are fixed here — the factory
returns real float64, and ``rho_hat`` asserts rather than converts.

These tests assert the *absence* of an effect, which is worth being explicit
about: they compare deep snapshots taken before and after, not just return
values, because a mutation that changes nothing observable today is exactly the
kind that changes something six months from now.
"""

import copy
import warnings

import numpy as np
import pytest
import torch

import baseline
from branch_tree import Tree
from kernel_stubs import ConstantRhoKernel
from weighted_gp import prior_bootstrap_kernel
from weights import ExpProductWeight, rho_hat


# --------------------------------------------------------------------------- #
# Snapshot helpers
# --------------------------------------------------------------------------- #

def module_fingerprint(module) -> dict:
    """Everything about a torch module that a mutation could disturb.

    Values *and* dtypes *and* object identity. Values alone would miss a
    float32->float64 widening that happens to round-trip; identity alone would
    miss an in-place edit. ``id`` is included so a test can distinguish "did not
    change it" from "swapped it for an equal copy".
    """
    return {
        "id": id(module),
        "params": {n: p.detach().clone() for n, p in module.named_parameters()},
        "param_dtypes": {n: p.dtype for n, p in module.named_parameters()},
        "buffers": {n: b.detach().clone() for n, b in module.named_buffers()},
        "buffer_dtypes": {n: b.dtype for n, b in module.named_buffers()},
    }


def assert_fingerprints_identical(before: dict, after: dict, what: str) -> None:
    assert before["id"] == after["id"], f"{what}: object identity changed"
    assert before["param_dtypes"] == after["param_dtypes"], f"{what}: param dtype changed"
    assert before["buffer_dtypes"] == after["buffer_dtypes"], f"{what}: buffer dtype changed"
    assert set(before["params"]) == set(after["params"]), f"{what}: parameter set changed"
    for name, tensor in before["params"].items():
        assert torch.equal(tensor, after["params"][name]), f"{what}: {name} changed"
    for name, tensor in before["buffers"].items():
        assert torch.equal(tensor, after["buffers"][name]), f"{what}: buffer {name} changed"


def simple_tree():
    t = Tree()
    root = t.add_node((0.50,), None)
    b = t.add_node((0.51,), root)
    s = t.add_node((0.20,), root)
    other = t.add_node((0.80,), root)
    edges = [t.add_edge(s, other, round=0), t.add_edge(b, s, round=1)]
    t.set_active(b)
    return t, edges, t.node(b).x


# --------------------------------------------------------------------------- #
# 1. rho_hat does not mutate
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("dim", [1, 2, 3])
def test_rho_hat_does_not_mutate(dim):
    """State dict, dtypes and identity, before and after — byte-identical."""
    t = Tree()
    root = t.add_node(tuple([0.5] * dim), None)
    b = t.add_node(tuple([0.51] * dim), root)
    s = t.add_node(tuple([0.2] * dim), root)
    o = t.add_node(tuple([0.8] * dim), root)
    edges = [t.add_edge(s, o, round=0)]
    t.set_active(b)

    kernel = prior_bootstrap_kernel(dim)
    before = module_fingerprint(kernel)
    out = rho_hat(edges, t.node(b).x, t, kernel)
    after = module_fingerprint(kernel)

    assert np.all((out > 0.0) & (out <= 1.0)), "fixture must exercise a real ρ̂"
    assert_fingerprints_identical(before, after, "prior_bootstrap_kernel")


def test_rho_hat_does_not_mutate_a_fitted_models_covar_module():
    """The case that mattered: the kernel handed in is the live model's own.

    Before the loops deepcopied, ``weight_kernel`` *was* ``model.covar_module``,
    so a mutation here would land on the module the next acquisition step
    computes with. The deepcopy closed that path; this closes the other end.
    """
    from weighted_gp import fit_weighted_pairwise_gp

    dp = torch.tensor([[0.1], [0.4], [0.6], [0.9]], dtype=torch.float64)
    cmp_ = torch.tensor([[0, 1], [2, 3], [0, 3]], dtype=torch.long)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit_weighted_pairwise_gp(
            dp, cmp_, torch.ones(3, dtype=torch.float64), run_seed=0, round_idx=0
        )
    assert model is not None

    t, edges, x_B = simple_tree()
    before = module_fingerprint(model.covar_module)
    rho_hat(edges, x_B, t, model)          # passed as a *model*, not a kernel
    assert_fingerprints_identical(before, module_fingerprint(model.covar_module),
                                  "fitted covar_module")


def test_rho_hat_refuses_a_float32_kernel_rather_than_converting_it():
    """The assertion that replaced the in-place ``.to``.

    Converting would be the caller's business, not ours, and doing it silently
    is how the old code re-typed a module it did not own. The message says where
    to get a float64 kernel, because the caller cannot fix this at the call site.
    """
    t, edges, x_B = simple_tree()
    k32 = prior_bootstrap_kernel(1)
    k32.to(torch.float32)                  # our own object; we may wreck it

    with pytest.raises(ValueError, match="must be float64"):
        rho_hat(edges, x_B, t, k32)
    assert k32.raw_outputscale.dtype is torch.float32, "must not have converted it"


def test_rho_hat_converts_its_inputs_not_the_kernel():
    """Designs stored as float32 must still work, by widening *them*."""
    t, edges, x_B = simple_tree()
    kernel = prior_bootstrap_kernel(1)
    before = module_fingerprint(kernel)

    out = rho_hat(edges, np.array(x_B, dtype=np.float32), t, kernel)
    assert out.dtype == np.float64
    assert_fingerprints_identical(before, module_fingerprint(kernel), "kernel")


# --------------------------------------------------------------------------- #
# 2. The whole call is pure, over a real run
# --------------------------------------------------------------------------- #

def test_weights_never_mutate_inputs():
    """Property test over a full run: deep-snapshot every argument, assert unchanged.

    Covers the tree and the edge log as well as the kernel — ``d_topo`` reads
    ``tree.active`` and walks parent pointers, and invariants I1/I2 say neither
    the nodes nor the log may be touched by anything downstream of them.
    """
    from experiments.sfr_sweep import QUICK, W_EXEMPT, _run_one

    violations = []
    original = ExpProductWeight.__call__

    def checked(self, edges, x_B, tree, model):
        kernel = getattr(model, "covar_module", model)
        before = {
            "kernel": module_fingerprint(kernel),
            "x_B": copy.deepcopy(tuple(x_B)),
            "edges": copy.deepcopy([(e.winner, e.loser, e.round) for e in edges]),
            "nodes": copy.deepcopy(
                {i: (n.x, n.parent, n.depth) for i, n in tree.nodes.items()}
            ),
            "active": tree.active,
            "log": copy.deepcopy([(e.winner, e.loser, e.round) for e in tree.edges]),
        }
        out = original(self, edges, x_B, tree, model)
        after = {
            "kernel": module_fingerprint(kernel),
            "x_B": tuple(x_B),
            "edges": [(e.winner, e.loser, e.round) for e in edges],
            "nodes": {i: (n.x, n.parent, n.depth) for i, n in tree.nodes.items()},
            "active": tree.active,
            "log": [(e.winner, e.loser, e.round) for e in tree.edges],
        }
        try:
            assert_fingerprints_identical(before["kernel"], after["kernel"], "kernel")
        except AssertionError as exc:
            violations.append(str(exc))
        for key in ("x_B", "edges", "nodes", "active", "log"):
            if before[key] != after[key]:
                violations.append(f"{key} mutated by the weight call")
        return out

    ExpProductWeight.__call__ = checked
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _run_one(flip=0.0, seed=0, arm=("weighted-EI", 2.0, W_EXEMPT),
                     beta=1.0, gamma=1.0, cfg=QUICK)
    finally:
        ExpProductWeight.__call__ = original

    assert not violations, "\n".join(violations)


# --------------------------------------------------------------------------- #
# 3. The factory really returns float64
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("dim", [1, 2, 5])
@pytest.mark.parametrize(
    "factory", [baseline._make_covar_module, prior_bootstrap_kernel],
    ids=["_make_covar_module", "prior_bootstrap_kernel"],
)
def test_covar_module_is_float64(factory, dim):
    """Asserted on the *raw* parameters, not the transformed values.

    The transform runs in the dtype of whatever it is handed, so a float32 raw
    parameter read through a float64 constraint prints as a plausible float64
    number. Raw is the only place the dtype is actually observable — which is
    why ``dtype=torch.float64`` being silently dropped by the kernel
    constructors went unnoticed for as long as it did.
    """
    k = factory(dim)
    raw = dict(k.named_parameters())
    assert raw, "a kernel with no parameters proves nothing"
    for name, param in raw.items():
        assert param.dtype is torch.float64, f"{name} is {param.dtype}"
    for name, buf in k.named_buffers():
        assert buf.dtype is torch.float64, f"buffer {name} is {buf.dtype}"


def test_prior_bootstrap_hyperparameters_are_exact():
    """Interval(0.05, 2.0) stores float32 bounds however it is constructed, and
    widening the module afterwards preserves the rounding rather than undoing
    it. Without the explicit restoration the lengthscale is 1.025000000372529.
    """
    k = prior_bootstrap_kernel(2)
    assert k.base_kernel.lengthscale.detach().flatten().tolist() == [1.025, 1.025]
    assert float(k.outputscale.detach()) == 5.05


# --------------------------------------------------------------------------- #
# 4. The loops hold a snapshot, not a handle
# --------------------------------------------------------------------------- #

def test_weight_kernel_is_not_aliased():
    """After every rebind, the held kernel must not be the model's own object.

    Checked by identity at the weight call: the kernel the weights receive on
    round r is the one rebound at the end of round r-1, so if the rebind
    aliased, this is where it would show.
    """
    from experiments.sfr_sweep import QUICK, W_EXEMPT, _run_one

    seen, aliased = [], []
    original = ExpProductWeight.__call__

    def checked(self, edges, x_B, tree, model):
        seen.append(id(getattr(model, "covar_module", model)))
        return original(self, edges, x_B, tree, model)

    import sfr.dynamic_loop as dl
    real_fit = dl.fit_weighted_pairwise_gp

    def fit_and_check(*args, **kwargs):
        fitted = real_fit(*args, **kwargs)
        if fitted is not None:
            aliased.append(fitted.covar_module)
        return fitted

    ExpProductWeight.__call__ = checked
    dl.fit_weighted_pairwise_gp = fit_and_check
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _run_one(flip=0.0, seed=0, arm=("weighted-EI", 2.0, W_EXEMPT),
                     beta=1.0, gamma=1.0, cfg=QUICK)
    finally:
        ExpProductWeight.__call__ = original
        dl.fit_weighted_pairwise_gp = real_fit

    fitted_ids = {id(m) for m in aliased}
    assert len(seen) > 1 and fitted_ids, "run must have fitted and weighted"
    overlap = fitted_ids & set(seen)
    assert not overlap, (
        f"the weights received {len(overlap)} kernel(s) still owned by a fitted "
        "model — the rebind aliased instead of snapshotting"
    )


def test_the_snapshot_is_equal_in_value_to_what_it_snapshotted():
    """A deepcopy that changed the numbers would be worse than the alias."""
    from weighted_gp import fit_weighted_pairwise_gp

    dp = torch.tensor([[0.1], [0.4], [0.6], [0.9]], dtype=torch.float64)
    cmp_ = torch.tensor([[0, 1], [2, 3], [0, 3]], dtype=torch.long)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit_weighted_pairwise_gp(
            dp, cmp_, torch.ones(3, dtype=torch.float64), run_seed=0, round_idx=0
        )
    snapshot = copy.deepcopy(model.covar_module)

    assert id(snapshot) != id(model.covar_module)
    t, edges, x_B = simple_tree()
    np.testing.assert_array_equal(
        rho_hat(edges, x_B, t, snapshot), rho_hat(edges, x_B, t, model.covar_module)
    )


def test_the_snapshot_survives_a_later_fit_changing_the_model():
    """What the snapshot is *for*: round t-1's belief, frozen.

    Mutating the model after the rebind must leave the held kernel alone. With
    an alias this test fails; with the deepcopy the lag is a real lag.
    """
    k = prior_bootstrap_kernel(1)
    snapshot = copy.deepcopy(k)
    k.base_kernel.raw_lengthscale.data.fill_(1.234)

    assert float(snapshot.base_kernel.raw_lengthscale.detach()) == 0.0
    assert float(k.base_kernel.raw_lengthscale.detach()) == pytest.approx(1.234)
