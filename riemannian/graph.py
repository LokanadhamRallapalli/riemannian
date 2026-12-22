"""Direction 2: a graph-structured Riemannian module.

The paper's theory covers vector-space activations and leaves "graph-structured
networks" open. A graph network couples all nodes through the adjacency, so the
whole graph is a single point on the output manifold (output dimension N*C, not
one independent example per node). We therefore apply the layerwise metric with
the graph as one sample: J = d(vec node-logits)/dw, G = J^T M J + D, solved by
the same Woodbury core. This shows the module/optimizer generalize beyond
independent-example (i.i.d.) vision layers.
"""
import torch
from torch.func import functional_call, jacrev
from .optim import woodbury_natgrad


def normalized_adjacency(A):
    A = A + torch.eye(A.shape[0], dtype=A.dtype)
    deg = A.sum(1)
    dinv = deg.pow(-0.5)
    return dinv.unsqueeze(1) * A * dinv.unsqueeze(0)       # D^-1/2 (A+I) D^-1/2


class GCN(torch.nn.Module):
    def __init__(self, F, H, C):
        super().__init__()
        self.W1 = torch.nn.Linear(F, H, bias=False)
        self.W2 = torch.nn.Linear(H, C, bias=False)

    def forward(self, X, Ahat):
        h = torch.tanh(Ahat @ self.W1(X))
        return Ahat @ self.W2(h)                            # (N, C) node logits


def riemannian_graph_step(model, X, Ahat, y, mask=None, lr=0.2, mass=1.0):
    params = {k: v for k, v in model.named_parameters()}
    logits = functional_call(model, params, (X, Ahat))
    sel = slice(None) if mask is None else mask
    loss = torch.nn.functional.cross_entropy(logits[sel], y[sel])
    grads = dict(zip(params.keys(), torch.autograd.grad(loss, list(params.values()))))

    def fflat(params):
        return functional_call(model, params, (X, Ahat)).reshape(-1)   # (N*C,)
    jac = jacrev(fflat)(params)                             # dict: (N*C, *pshape)

    with torch.no_grad():
        for name, p in params.items():
            n = p.numel()
            g = grads[name].reshape(n)
            K = jac[name].reshape(-1, n)                    # (N*C, n), identity metric
            d_vec = torch.full((n,), float(mass), dtype=p.dtype)
            nat = woodbury_natgrad(g, K, d_vec)
            p.add_(nat.reshape(p.shape), alpha=-lr)
    return float(loss.detach())
