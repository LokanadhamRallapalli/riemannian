"""Woodbury natural gradient must equal the exact dense solve."""
import torch
from riemannian.optim import woodbury_natgrad, dense_natgrad

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

def test_matches_dense():
    maxerr = 0.0
    for (n, d, B) in [(50, 3, 8), (120, 10, 16), (30, 5, 4), (200, 2, 32)]:
        m = B * d
        J = torch.randn(m, n)                       # stacked rows (B*d, n)
        # per-example identity metric -> M = I over the stacked space, L = I
        K = J.clone()
        d_vec = torch.rand(n) + 0.1
        g = torch.randn(n)
        wb = woodbury_natgrad(g, K, d_vec)
        # dense G = K^T K + D  (identity output metric)
        G = K.T @ K + torch.diag(d_vec)
        dense = torch.linalg.solve(G, g)
        err = (wb - dense).abs().max().item()
        maxerr = max(maxerr, err)
        print(f"n={n:4d} d={d:2d} B={B:3d}  max|woodbury-dense|={err:.2e}")
    assert maxerr < 1e-8, f"Woodbury mismatch {maxerr}"
    print("PASS: Woodbury == dense natural gradient (max err %.2e)" % maxerr)

if __name__ == "__main__":
    test_matches_dense()
