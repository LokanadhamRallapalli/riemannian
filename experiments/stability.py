"""Direction 1: testing the stability claim (Theorem 3).

Algorithmic stability bounds how much the trained parameters move when one
training sample is swapped. The paper's bound scales as 1/mu in the mass D
(mu = min eigenvalue of D). Prediction: the parameter divergence from a
one-sample swap should DECREASE as the mass grows. We train matched pairs
(identical init, batch order, and data except one swapped sample) and measure
the final relative parameter distance.
"""
import torch, numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from riemannian.optim import RiemannianSGD


def get():
    d = load_digits()
    X = torch.tensor(d.data / 16.0, dtype=torch.float32); y = torch.tensor(d.target)
    return train_test_split(X, y, test_size=0.3, random_state=0)


def net(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.Tanh(),
                               torch.nn.Linear(32, 10))


def flat(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def train_pair(mass, epochs=5, bs=32, swap_idx=0, seed=1):
    Xtr, Xte, ytr, yte = get()
    # dataset B: replace one sample with another (a one-sample perturbation)
    XtrB, ytrB = Xtr.clone(), ytr.clone()
    j = (swap_idx + len(Xtr) // 2) % len(Xtr)
    XtrB[swap_idx], ytrB[swap_idx] = Xtr[j].clone(), ytr[j].clone()

    order = [torch.randperm(len(Xtr)) for _ in range(epochs)]  # shared batch order
    outs = []
    for Xd, yd in [(Xtr, ytr), (XtrB, ytrB)]:
        m = net(seed)                                           # identical init
        opt = RiemannianSGD(m, lr=0.2, mass=mass)
        for ep in range(epochs):
            for i in range(0, len(Xd), bs):
                idx = order[ep][i:i + bs]
                opt.step(Xd[idx], yd[idx])
        outs.append(flat(m))
    rel = (outs[0] - outs[1]).norm().item() / outs[0].norm().item()
    return rel


def sgd_pair(epochs=5, bs=32, swap_idx=0, seed=1, lr=0.5):
    Xtr, Xte, ytr, yte = get()
    XtrB, ytrB = Xtr.clone(), ytr.clone()
    j = (swap_idx + len(Xtr) // 2) % len(Xtr)
    XtrB[swap_idx], ytrB[swap_idx] = Xtr[j].clone(), ytr[j].clone()
    order = [torch.randperm(len(Xtr)) for _ in range(epochs)]
    ce = torch.nn.functional.cross_entropy
    outs = []
    for Xd, yd in [(Xtr, ytr), (XtrB, ytrB)]:
        m = net(seed); opt = torch.optim.SGD(m.parameters(), lr=lr)
        for ep in range(epochs):
            for i in range(0, len(Xd), bs):
                idx = order[ep][i:i + bs]
                opt.zero_grad(); ce(m(Xd[idx]), yd[idx]).backward(); opt.step()
        outs.append(flat(m))
    return (outs[0] - outs[1]).norm().item() / outs[0].norm().item()


if __name__ == "__main__":
    print("Riemannian: relative parameter divergence from a one-sample swap vs mass")
    print(f"{'mass (mu)':>10}{'rel. divergence':>18}")
    res = {}
    for mass in [0.5, 1.0, 2.0, 4.0, 8.0]:
        vals = [train_pair(mass, swap_idx=s) for s in (0, 7, 23)]
        r = float(np.mean(vals)); res[mass] = r
        print(f"{mass:>10.1f}{r:>18.4f}")
    s = sgd_pair()
    print(f"\nSGD baseline (no mass knob): rel. divergence = {s:.4f}")
    import json
    json.dump({"riemannian_vs_mass": res, "sgd": s},
              open("experiments/results_stability.json", "w"), indent=2)
    print("saved experiments/results_stability.json")
