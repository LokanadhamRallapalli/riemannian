"""Riemannian SGD with layerwise metrics (Algorithm 1 of Pehle & Slotine).

The layerwise metric is G^(a) = J^(a)^T M J^(a) + D^(a), where J^(a) = dy/dw^(a)
is the Jacobian of the network output w.r.t. layer a's parameters, M is the
output-space metric (M = L^T L), and D is a diagonal "mass" matrix. The natural
gradient G^{-1} g is computed with the Woodbury identity so that only an
(n_o x n_o)-per-example system is solved instead of inverting the full
(n_param x n_param) metric.

This realization accumulates the metric over the batch:
    G = (1/B) sum_b J_b^T M_b J_b + D
and preconditions the mean-loss gradient, which keeps the mass D interpretable
across batch sizes.
"""
import torch
from torch.func import functional_call, jacrev, vmap

from .metric import identity_metric


def woodbury_natgrad(g, K, d_vec):
    """Return G^{-1} g for G = D + K^T K, D = diag(d_vec), via Woodbury.

    g:     (n,)          flattened parameter gradient
    K:     (m, n)        m = B*n_o stacked rows of L_b J_b
    d_vec: (n,)          diagonal of the mass matrix D (positive)
    """
    dinv = 1.0 / d_vec                      # (n,)
    A = g * dinv                            # D^{-1} g
    m = K.shape[0]
    S = torch.eye(m, dtype=g.dtype) + (K * dinv) @ K.T   # (m, m)
    v = torch.linalg.solve(S, K @ A)        # (m,)
    return A - dinv * (K.T @ v)             # (n,)


def dense_natgrad(g, J, M, d_vec):
    """Reference: G^{-1} g with G = J^T M J + diag(d_vec) built densely."""
    G = J.T @ M @ J + torch.diag(d_vec)
    return torch.linalg.solve(G, g)


class RiemannianSGD:
    """One Riemannian natural-gradient step over all parameters of `model`.

    Not a drop-in torch.optim.Optimizer: computing J^(a) needs the model and the
    batch, so `step` takes them. API: opt.step(X, y).
    """

    def __init__(self, model, lr=0.1, mass=1.0, metric_fn=identity_metric,
                 loss_fn=None, damping=0.0):
        self.model = model
        self.lr = lr
        self.mass = mass                      # scalar mass -> D = mass * I
        self.metric_fn = metric_fn
        self.loss_fn = loss_fn or torch.nn.functional.cross_entropy
        self.damping = damping
        self.params = {k: v for k, v in model.named_parameters()}

    def _fmodel_single(self, params, x):
        return functional_call(self.model, params, (x.unsqueeze(0),)).squeeze(0)

    @torch.no_grad()
    def _flatten(self, t):
        return t.reshape(-1)

    def step(self, X, y):
        params = self.params
        B = X.shape[0]

        # --- standard forward + loss gradient (mean loss) ---
        for p in params.values():
            if p.grad is not None:
                p.grad = None
        logits = functional_call(self.model, params, (X,))           # (B, d)
        loss = self.loss_fn(logits, y)
        grads = torch.autograd.grad(loss, list(params.values()))
        grads = {k: g for k, g in zip(params.keys(), grads)}

        # --- output metric Cholesky, averaged over batch (1/sqrt(B)) ---
        with torch.no_grad():
            L = self.metric_fn(logits) / (B ** 0.5)                  # (B, d, d)

        # --- per-example output Jacobians dy_b/dw for every param ---
        jac = vmap(jacrev(self._fmodel_single, argnums=0),
                   in_dims=(None, 0))(params, X)                     # dict: (B, d, *pshape)

        # --- per-parameter Woodbury natural-gradient update ---
        with torch.no_grad():
            for name, p in params.items():
                n = p.numel()
                g = grads[name].reshape(n)                           # (n,)
                Jb = jac[name].reshape(B, -1, n)                     # (B, d, n)
                d = Jb.shape[1]
                K = torch.bmm(L, Jb).reshape(B * d, n)               # (B*d, n)
                d_vec = torch.full((n,), float(self.mass) + self.damping,
                                   dtype=p.dtype)
                nat = woodbury_natgrad(g, K, d_vec)                  # (n,)
                p.add_(nat.reshape(p.shape), alpha=-self.lr)
        return float(loss.detach())
