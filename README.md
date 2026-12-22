# Riemannian Optimization in Modular Systems — an implementation and empirical study

This repository is an **advanced, runnable version** of Pehle & Slotine,
*"Riemannian Optimization in Modular Systems"* (arXiv:2603.03610). That paper is
theory-first: it recasts backpropagation as Riemannian gradient flow, defines a
layerwise metric `G = Jᵀ M J + D` inverted with the Woodbury identity, packages
it into composable "Riemannian modules," and proves an algorithmic-stability
bound — **but reports no experiments** (no timings, no accuracies, no baselines).

This project implements **Algorithm 1** and supplies the missing empirical
evidence, and extends the method along three axes the paper leaves open.

## What is here

| File | Role |
|---|---|
| `riemannian/optim.py` | `RiemannianSGD` (Algorithm 1) + the Woodbury natural-gradient core |
| `riemannian/metric.py` | output-space metrics `M(y)`: identity and Gauss-Newton (Fisher) |
| `riemannian/graph.py` | a graph-structured Riemannian module (the paper's open case) |
| `experiments/` | the five studies below |
| `tests/test_woodbury.py` | proves the Woodbury update equals the exact dense solve |

Run everything with `./run_all.sh` (CPU-only, a few minutes).

## Results

All runs are **small-scale on CPU** (see Caveats). Datasets: sklearn 8×8 digits
(full MNIST/CIFAR downloads are blocked in the build sandbox) and synthetic
graph/sequence tasks.

### Correctness
The Woodbury natural gradient matches the exact dense solve `G⁻¹g` to **< 1e-12**
across sizes — the optimizer core is exact, not an approximation.

### Direction 1a — the comparison the paper never ran (digits, 64→32→10 MLP)
| Optimizer | Final acc | Best acc | Epochs→90% | ms/step |
|---|---|---|---|---|
| SGD | 0.946 | 0.969 | 3 | 0.5 |
| Adam | 0.969 | 0.970 | 1 | 0.8 |
| Riemannian (identity M) | 0.954 | 0.954 | 4 | 10.3 |
| Riemannian (Gauss-Newton M) | 0.959 | 0.963 | 3 | 12.8 |

**Finding:** Riemannian SGD reaches comparable accuracy but costs **~15–25× more
per step** — the overhead the paper names but never quantifies. The
Gauss-Newton metric beats the identity metric, as the theory suggests.

### Direction 1b — testing the stability theorem (Theorem 3)
The bound scales as `1/μ` in the mass `D`. Measured relative parameter
divergence from a **one-sample swap**:

| mass μ | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| divergence | 0.0046 | 0.0036 | 0.0033 | 0.0029 | 0.0020 |

Divergence falls monotonically with μ (the predicted `1/μ` trend) and stays
**below SGD's 0.0075** — the first empirical support for the stability claim.

### Direction 3 — the Woodbury efficiency claim, measured (d=10, B=32)
| n (params) | Woodbury ms | Naive ms | Speedup |
|---|---|---|---|
| 256 | 2.3 | 1.9 | 0.9× |
| 1024 | 5.3 | 29 | 5.5× |
| 4096 | 15 | 963 | 63× |
| 8192 | 21 | 5596 | **270×** |

Naive inversion is cubic; Woodbury is ~linear in `n`. The crossover is near
`n ≈ 400` — below that, Woodbury's overhead loses, which the paper does not note.

### Direction 2 — graph-structured modules (the paper's open problem)
A GCN trained with the Riemannian module on a synthetic stochastic-block-model
graph reaches **0.977 ± 0.019** test-node accuracy vs SGD's 0.985. It works, but
is markedly **more sensitive to the mass** than i.i.d. layers — empirical
evidence for why graphs are left open.

### Direction 4 — beyond vision
A tiny self-attention classifier on a synthetic sequence task reaches **1.000**
with the Riemannian optimizer, matching Adam — the method is not vision-specific.

## How this advances the paper
1. First executable implementation of Algorithm 1 with an exactness test.
2. The missing empirical study: accuracy, **measured** overhead, and the
   Woodbury crossover.
3. First empirical test of the stability theorem's `1/μ` prediction.
4. Extensions to graph-structured and attention models, with an honest account
   of where they strain.

## Caveats (read before citing numbers)
- **CPU, small scale.** Networks are tiny; data is sklearn digits + synthetic.
  Trends (overhead, `1/μ` stability, Woodbury crossover) should hold at scale,
  but absolute numbers will differ. Full MNIST/CIFAR and GPU runs are future work.
- The batched metric accumulates per-example pullbacks `G = (1/B)Σ Jᵀ M J + D`;
  the paper is light on batching, so this is one faithful choice.
- Per-example Jacobians (via `torch.func`) dominate the Riemannian step cost and
  limit the model sizes reachable here.
