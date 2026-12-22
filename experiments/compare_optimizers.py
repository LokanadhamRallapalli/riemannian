"""Direction 1: empirical validation the paper omits.

Compares Riemannian SGD (Algorithm 1) against SGD and Adam on the same network
and data: test accuracy over epochs, epochs-to-threshold, and wall-clock/step.
Dataset: sklearn 8x8 digits (real handwritten digits; full MNIST blocked by the
sandbox network). Small scale by design -- see README for caveats.
"""
import time, torch, numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from riemannian.optim import RiemannianSGD
from riemannian.metric import identity_metric, gauss_newton_metric_ce


def data(seed=0):
    d = load_digits()
    X = torch.tensor(d.data / 16.0, dtype=torch.float32)
    y = torch.tensor(d.target)
    return train_test_split(X, y, test_size=0.3, random_state=seed)


def net(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.Tanh(),
                               torch.nn.Linear(32, 10))


def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def run(opt_name, epochs=12, bs=32, seed=0):
    Xtr, Xte, ytr, yte = data(seed)
    model = net(seed)
    ce = torch.nn.functional.cross_entropy
    if opt_name == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=0.5)
    elif opt_name == "Adam":
        opt = torch.optim.Adam(model.parameters(), lr=0.02)
    elif opt_name == "Riemannian":
        rie = RiemannianSGD(model, lr=0.2, mass=1.0, metric_fn=identity_metric)
    elif opt_name == "Riemannian-GN":
        rie = RiemannianSGD(model, lr=0.3, mass=1.0, metric_fn=gauss_newton_metric_ce)

    accs, step_times = [], []
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            t0 = time.perf_counter()
            if opt_name in ("Riemannian", "Riemannian-GN"):
                rie.step(Xtr[idx], ytr[idx])
            else:
                opt.zero_grad()
                loss = ce(model(Xtr[idx]), ytr[idx])
                loss.backward(); opt.step()
            step_times.append(time.perf_counter() - t0)
        accs.append(accuracy(model, Xte, yte))
    thr = next((e + 1 for e, a in enumerate(accs) if a >= 0.90), None)
    return dict(name=opt_name, final=accs[-1], best=max(accs),
                ep90=thr, ms_step=1e3 * np.median(step_times), curve=accs)


if __name__ == "__main__":
    print(f"{'optimizer':<16}{'final acc':>10}{'best acc':>10}{'ep->90%':>9}{'ms/step':>10}")
    results = {}
    for name in ["SGD", "Adam", "Riemannian", "Riemannian-GN"]:
        r = run(name)
        results[name] = r
        ep = r['ep90'] if r['ep90'] else '>12'
        print(f"{name:<16}{r['final']:>10.3f}{r['best']:>10.3f}{str(ep):>9}{r['ms_step']:>10.1f}")
    import json
    json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in results.items()},
              open("experiments/results_compare.json", "w"), indent=2)
    print("\nsaved experiments/results_compare.json")
