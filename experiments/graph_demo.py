"""Direction 2: train a GCN on a synthetic stochastic-block-model graph with the
Riemannian module, compared to SGD. Synthetic data -> no network needed."""
import torch, numpy as np
from riemannian.graph import GCN, normalized_adjacency, riemannian_graph_step


def sbm(N=90, C=3, p_in=0.18, p_out=0.02, F=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(N) % C
    P = torch.where(y.unsqueeze(0) == y.unsqueeze(1), p_in, p_out)
    A = (torch.rand(N, N, generator=g) < P).float()
    A = torch.triu(A, 1); A = A + A.T
    X = torch.zeros(N, F)
    X[torch.arange(N), y % F] = 1.0
    X = X + 0.3 * torch.randn(N, F, generator=g)
    mask = torch.rand(N, generator=g) < 0.6                 # train mask
    return X, normalized_adjacency(A), y, mask


def acc(model, X, Ahat, y, mask):
    with torch.no_grad():
        pred = model(X, Ahat).argmax(1)
        return (pred[~mask] == y[~mask]).float().mean().item()


def run(which, epochs=120, seed=0):
    X, Ahat, y, mask = sbm(seed=seed)
    torch.manual_seed(seed)
    model = GCN(X.shape[1], 16, int(y.max()) + 1)
    ce = torch.nn.functional.cross_entropy
    if which == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for ep in range(epochs):
        if which == "Riemannian":
            riemannian_graph_step(model, X, Ahat, y, mask=mask, lr=0.5, mass=0.1)  # loss on train nodes; metric over whole graph
        else:
            opt.zero_grad(); ce(model(X, Ahat)[mask], y[mask]).backward(); opt.step()
    return acc(model, X, Ahat, y, mask)


if __name__ == "__main__":
    print("GCN node classification on a synthetic SBM graph (test-node accuracy)")
    for which in ["SGD", "Riemannian"]:
        accs = [run(which, seed=s) for s in range(3)]
        print(f"  {which:<12} acc {np.mean(accs):.3f} +/- {np.std(accs):.3f}")
    print("Riemannian module trains a graph-structured network -> the paper's open case.")
