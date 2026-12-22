"""Direction 3: the Woodbury efficiency claim, measured.

The paper argues naive metric inversion is O(n^3) per layer while the Woodbury
form is O(n*d^2 + d^3), a win when d << n -- but reports no timings. We measure
the cost of one natural-gradient solve as the parameter count n grows, with the
output dimension d fixed, for both methods.
"""
import time, torch, numpy as np
from riemannian.optim import woodbury_natgrad

torch.set_default_dtype(torch.float64)


def dense_solve(g, K, d_vec):
    G = K.T @ K + torch.diag(d_vec)          # O(n^2 d) to form, O(n^3) to solve
    return torch.linalg.solve(G, g)


def bench(n, d=10, B=32, reps=5):
    m = B * d
    K = torch.randn(m, n); g = torch.randn(n); d_vec = torch.rand(n) + 0.1
    # correctness
    err = (woodbury_natgrad(g, K, d_vec) - dense_solve(g, K, d_vec)).abs().max().item()

    def timed(fn):
        fn(g, K, d_vec)
        t0 = time.perf_counter()
        for _ in range(reps):
            fn(g, K, d_vec)
        return 1e3 * (time.perf_counter() - t0) / reps

    return timed(woodbury_natgrad), timed(dense_solve), err


if __name__ == "__main__":
    print("output dim d=10, batch B=32 (so m=B*d=320 inner system)")
    print(f"{'n (params)':>12}{'Woodbury ms':>14}{'naive ms':>12}{'speedup':>10}{'max err':>12}")
    rows = {}
    for n in [128, 256, 512, 1024, 2048, 4096, 8192]:
        w, dns, err = bench(n)
        rows[n] = dict(woodbury_ms=w, naive_ms=dns, speedup=dns / w)
        print(f"{n:>12}{w:>14.2f}{dns:>12.2f}{dns/w:>9.1f}x{err:>12.1e}")
    import json
    json.dump(rows, open("experiments/results_scaling.json", "w"), indent=2)
    print("saved experiments/results_scaling.json")
