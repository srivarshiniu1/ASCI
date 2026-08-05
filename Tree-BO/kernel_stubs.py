"""Kernel stubs for tests that need ρ̂ pinned to an exact value.

Not a test module — imported by ``test_weights.py`` and ``test_weight_limits.py``.

``rho_hat`` requires a real model or kernel; there is deliberately no
``model=None`` path, because ρ̂ = 0 is exactly what ``spatial_mode="off"``
produces and a run must never be able to enter that arm by omission. Tests that
used to lean on the old fallback therefore have to say what correlation they
mean, which is the point: ``ConstantRhoKernel(0.0)`` is a test asserting
behaviour at zero correlation, where a dropped argument was a test asserting
nothing in particular.
"""

import torch


class _Dense:
    """Stands in for a LinearOperator: ``rho_hat`` only calls ``to_dense``."""

    def __init__(self, t: torch.Tensor) -> None:
        self._t = t

    def to_dense(self) -> torch.Tensor:
        return self._t


class ConstantRhoKernel:
    """Kernel stub with correlation ``rho`` between any two distinct points.

    Self-covariance is 1 and cross-covariance is ``rho``, so ``rho_hat``'s
    normalisation returns ``rho`` unchanged. Pinning ρ̂ this way is what lets the
    limits be swept as a coordinate: a real Matérn kernel can only approach 0
    and 1, and the whole question here is what happens *at* them.
    """

    #: ``rho_hat`` reads this to decide what dtype to build its inputs in, and
    #: refuses anything but float64. A stub has no parameters to read it off.
    dtype = torch.float64

    def __init__(self, rho: float) -> None:
        self.rho = float(rho)

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> _Dense:
        n, m = a.shape[0], b.shape[0]
        out = torch.full((n, m), self.rho, dtype=torch.float64)
        if a.shape == b.shape and bool(torch.equal(a, b)):
            eye = torch.eye(n, dtype=torch.float64)
            out = out * (1.0 - eye) + eye
        return _Dense(out)
