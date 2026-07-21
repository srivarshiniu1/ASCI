import torch
from bench.forrester import dense_grid, forrester, X_GLOBAL, X_LOCAL, F_GLOBAL, F_LOCAL


def test_global_max_on_grid():
    X, u = dense_grid(512)
    x_best = X[u.argmax()].item()
    assert abs(x_best - X_GLOBAL) < 0.01, f"grid argmax {x_best:.4f} not within 0.01 of X_GLOBAL {X_GLOBAL}"


def test_f_global_is_grid_maximum():
    _, u = dense_grid(512)
    # F_GLOBAL (exact) must be at least as good as any grid point
    assert F_GLOBAL >= u.max().item() - 1e-3


def test_local_max_is_local():
    # utility at X_LOCAL must exceed both neighbours (dx=0.02)
    dx = 0.02
    xs = torch.tensor([X_LOCAL - dx, X_LOCAL, X_LOCAL + dx], dtype=torch.float64)
    u = forrester(xs)
    assert u[1] > u[0] and u[1] > u[2], (
        f"X_LOCAL={X_LOCAL} not a local max: u={u.tolist()}"
    )


def test_shapes():
    # (n,) input
    u1 = forrester(torch.linspace(0, 1, 10, dtype=torch.float64))
    assert u1.shape == (10,)
    # (n, 1) input — matches candidates shape from baseline.py
    u2 = forrester(torch.linspace(0, 1, 10, dtype=torch.float64).unsqueeze(1))
    assert u2.shape == (10,)
    assert torch.allclose(u1, u2)
