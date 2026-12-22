"""Output-space metrics M(y) for the layerwise Riemannian metric G = J^T M J + D.

The paper leaves M(y) as a modeling choice and explores identity and
Gauss-Newton (Fisher) options. We return a per-example Cholesky factor L such
that M = L^T L, which is all Algorithm 1 needs (it forms K = L J)."""
import torch


def identity_metric(logits: torch.Tensor) -> torch.Tensor:
    """M = I. Returns L of shape (B, d, d) with L = I."""
    B, d = logits.shape
    return torch.eye(d, device=logits.device, dtype=logits.dtype).expand(B, d, d).clone()


def gauss_newton_metric_ce(logits: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Gauss-Newton / Fisher metric for softmax cross-entropy.

    The output Hessian of CE w.r.t. logits is M = diag(p) - p p^T (positive
    semidefinite). We add eps*I for a stable Cholesky and return L, M = L^T L.
    Shape (B, d, d)."""
    p = torch.softmax(logits, dim=-1)              # (B, d)
    B, d = p.shape
    M = torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)   # (B, d, d)
    M = M + eps * torch.eye(d, device=p.device, dtype=p.dtype)
    return torch.linalg.cholesky(M)                # lower L, M = L L^T
