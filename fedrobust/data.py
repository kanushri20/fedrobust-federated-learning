"""Synthetic classification data + non-IID partitioning (label/quantity/feature/concept/mixed)."""
import numpy as np, torch

def make_dataset(n, C, dim, rng):
    means = rng.randn(C, dim) * 1.6
    y = rng.randint(0, C, n)
    return (means[y] + rng.randn(n, dim)).astype(np.float32), y.astype(np.int64)

def partition(y, N, mode, alpha, rng, min_size=15):
    """Return list of index arrays, one per client."""
    C = int(y.max()) + 1
    if mode in ("iid", "feature", "concept"):
        return [np.asarray(p) for p in np.array_split(rng.permutation(len(y)), N)]
    if mode == "quantity":
        for _ in range(200):
            p = rng.dirichlet([alpha] * N)
            sizes = (p * len(y)).astype(int)
            if sizes.min() >= min_size: break
        else: sizes = np.maximum(sizes, min_size)
        cuts = np.cumsum(sizes)[:-1]; cuts = cuts[cuts < len(y)]
        return list(np.array_split(rng.permutation(len(y)), cuts)) if len(cuts) == N - 1 else \
               [np.asarray(p) for p in np.array_split(rng.permutation(len(y)), N)]
    # label skew: per-class Dirichlet allocation (Hsu et al. 2019)
    for _ in range(200):
        parts = [[] for _ in range(N)]
        for c in range(C):
            idx = rng.permutation(np.where(y == c)[0])
            cuts = (np.cumsum(rng.dirichlet([alpha] * N)) * len(idx)).astype(int)[:-1]
            for i, s in enumerate(np.split(idx, cuts)): parts[i] += s.tolist()
        if min(len(p) for p in parts) >= min_size: break
    else:  # fallback: top up tiny clients from the largest one
        for p in parts:
            while len(p) < min_size: p.append(max(parts, key=len).pop())
    return [np.asarray(p) for p in parts]

def build_clients(cfg, rng):
    d = cfg["data"]; C, N, mode = d["n_classes"], d["n_clients"], d["partition"]
    X, y = make_dataset(d["n_samples"], C, d["dim"], rng)
    nt = int(len(y) * d["test_frac"])
    Xte, yte, Xtr, ytr = X[:nt], y[:nt], X[nt:], y[nt:]
    parts = partition(ytr, N, mode, d["alpha"], rng)
    concept = set(rng.choice(N, int(d["concept_frac"] * N), replace=False)) if mode in ("concept", "mixed") else set()
    noisy = set(rng.choice(N, int(d["noisy_frac"] * N), replace=False)) if d["noisy_frac"] > 0 else set()
    clients = []
    for i, idx in enumerate(parts):
        xi, yi = Xtr[idx].copy(), ytr[idx].copy()
        if mode in ("feature", "mixed"):
            xi = xi * rng.uniform(0.7, 1.3) + rng.randn(d["dim"]).astype(np.float32) * d["feature_shift"]
        if i in concept:
            a, b = rng.choice(C, 2, replace=False); ma, mb = yi == a, yi == b; yi[ma], yi[mb] = b, a
        nv = max(5, int(0.2 * len(yi))); perm = rng.permutation(len(yi))
        v, t = perm[:nv], perm[nv:]
        yt = yi[t].copy()
        if i in noisy:
            flip = rng.rand(len(yt)) < d["noise_rate"]; yt[flip] = rng.randint(0, C, flip.sum())
        clients.append(dict(x=torch.from_numpy(xi[t]), y=torch.from_numpy(yt),
                            xv=torch.from_numpy(xi[v]), yv=torch.from_numpy(yi[v]),
                            counts=np.bincount(yi[t], minlength=C)))
    test = (torch.from_numpy(Xte), torch.from_numpy(yte))
    return clients, test
