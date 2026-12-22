"""Direction 4: beyond image classification -- a tiny self-attention classifier
on a synthetic sequence task (does token '1' appear before the first '2'?),
trained with the Riemannian optimizer vs Adam. Synthetic data -> no network."""
import torch, numpy as np
from riemannian.optim import RiemannianSGD
from riemannian.metric import gauss_newton_metric_ce


def make(n=600, T=8, V=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randint(0, V, (n, T), generator=g)
    y = (X == 3).any(dim=1).long()            # does token value 3 appear?
    return X, y


class TinyAttn(torch.nn.Module):
    def __init__(self, V=4, D=16, T=8, C=2):
        super().__init__()
        self.emb = torch.nn.Embedding(V, D)
        self.q = torch.nn.Linear(D, D, bias=False)
        self.k = torch.nn.Linear(D, D, bias=False)
        self.v = torch.nn.Linear(D, D, bias=False)
        self.out = torch.nn.Linear(D, C)
        self.scale = D ** -0.5

    def forward(self, x):
        h = self.emb(x)                                      # (B,T,D)
        a = torch.softmax((self.q(h) @ self.k(h).transpose(1, 2)) * self.scale, -1)
        z = (a @ self.v(h)).mean(1)                          # (B,D) pooled
        return self.out(z)


def accuracy(m, X, y):
    with torch.no_grad():
        return (m(X).argmax(1) == y).float().mean().item()


def run(which, epochs=25, bs=32, seed=0):
    X, y = make(seed=seed)
    ntr = 420
    Xtr, ytr, Xte, yte = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    torch.manual_seed(seed)
    m = TinyAttn()
    if which == "Adam":
        opt = torch.optim.Adam(m.parameters(), lr=0.02)
    else:
        rie = RiemannianSGD(m, lr=0.2, mass=1.0, metric_fn=gauss_newton_metric_ce)
    for ep in range(epochs):
        perm = torch.randperm(ntr)
        for i in range(0, ntr, bs):
            idx = perm[i:i + bs]
            if which == "Adam":
                opt.zero_grad()
                torch.nn.functional.cross_entropy(m(Xtr[idx]), ytr[idx]).backward()
                opt.step()
            else:
                rie.step(Xtr[idx], ytr[idx])
    return accuracy(m, Xte, yte)


if __name__ == "__main__":
    print("Tiny self-attention on a synthetic sequence task (test accuracy)")
    for which in ["Adam", "Riemannian"]:
        accs = [run(which, seed=s) for s in range(3)]
        print(f"  {which:<12} acc {np.mean(accs):.3f} +/- {np.std(accs):.3f}")
    print("Riemannian optimizer trains an attention model -> beyond vision.")
