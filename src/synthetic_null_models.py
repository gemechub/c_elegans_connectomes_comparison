import os

"""Two generative nulls for Fig 4.

RANDOM-ADDITION: keep the 89 male-specific neurons and all their internal wiring and their
  exact degree/weight profile, but permute WHICH shared neurons they attach to. Asks: do the
  added neurons target a specific set of shared partners, or would any set do?

RANDOM-REWIRING: apply degree-preserving double-edge swaps to the hermaphrodite shared core,
  matched to the number of edges that actually differ between SH and RO. Asks: does rewiring
  of this magnitude, done at random, reproduce the observed reorganization?
"""
import numpy as np, pandas as pd, networkx as nx, community as louvain
from synthetic_metrics import selfc, OUT

SH = pd.read_csv(os.path.join(OUT, "SH.csv"), index_col=0)
RO = pd.read_csv(os.path.join(OUT, "RO.csv"), index_col=0)
SHc = pd.read_csv(os.path.join(OUT, "SH_chem.csv"), index_col=0)
ROc = pd.read_csv(os.path.join(OUT, "RO_chem.csv"), index_col=0)
AO = pd.read_csv(os.path.join(OUT, "AO_free.csv"), index_col=0)
AOc = pd.read_csv(os.path.join(OUT, "AO_free_chem.csv"), index_col=0)
shared = list(SH.index)
ns = len(shared)
mspec = [n for n in AO.index if n not in set(shared)]


def part(M, names, nrun=10, seed0=0):
    G = nx.from_pandas_adjacency(pd.DataFrame(M, index=names, columns=names))
    n = len(names)
    C = np.zeros((n, n))
    for s in range(nrun):
        p = louvain.best_partition(G, weight="weight", random_state=seed0 + s)
        l = np.array([p[x] for x in names])
        C += l[:, None] == l[None, :]
    C /= nrun
    p = louvain.best_partition(nx.from_numpy_array(C), weight="weight", random_state=42)
    return np.array([p[i] for i in range(n)])


def stats_of(Acomb, Achem, names, binary=False):
    M = Acomb.astype(float)
    M = M + M.T
    np.fill_diagonal(M, 0)
    if binary:
        M = (M > 0).astype(float)
    lab = part(M, names)
    Ac = (Achem > 0).astype(float) if binary else Achem.astype(float)
    Mu = np.maximum(Acomb, Acomb.T)
    np.fill_diagonal(Mu, 0)
    k = Mu.sum(1)
    s = np.zeros(len(k))
    for c in np.unique(lab):
        ks = Mu[:, lab == c].sum(1)
        s += np.divide(ks, k, out=np.zeros_like(ks), where=k > 0) ** 2
    P_ = 1 - s
    idx = [i for i, n in enumerate(names) if n in set(shared)]
    return dict(
        k=len(set(lab)),
        selfc=selfc(Ac, lab),
        meanP_shared=float(P_[idx].mean()),
        rho=float(np.abs(np.linalg.eigvals(Ac)).max()),
    )


def rand_addition(rng):
    perm = rng.permutation(ns)
    m = {shared[i]: shared[perm[i]] for i in range(ns)}
    order = [m[n] for n in shared] + mspec
    # restore the hermaphrodite core unpermuted; only the ms<->shared blocks move
    B = AO.copy()
    B.loc[shared, mspec] = AO.loc[order[:ns], mspec].values
    B.loc[mspec, shared] = AO.loc[mspec, order[:ns]].values
    Bc = AOc.copy()
    Bc.loc[shared, mspec] = AOc.loc[order[:ns], mspec].values
    Bc.loc[mspec, shared] = AOc.loc[mspec, order[:ns]].values
    return B, Bc


def n_diff():
    a = SHc.values > 0
    b = ROc.values > 0
    return int((a ^ b).sum() // 2)


def rand_rewire(rng, nsw):
    G = nx.from_pandas_adjacency((SHc > 0).astype(int), create_using=nx.DiGraph)
    try:
        nx.directed_edge_swap(
            G, nswap=nsw, max_tries=nsw * 40, seed=int(rng.randint(2**31))
        )
    except Exception:
        pass
    B = nx.to_pandas_adjacency(G, nodelist=shared)
    w = SHc.values[SHc.values > 0]
    ww = rng.permutation(w)[: int(B.values.sum())]
    v = B.to_numpy(copy=True)
    v[v > 0] = ww[: int((v > 0).sum())]
    # The original rewiring null uses chemical weights for the partition and spectral analysis.
    rewired = pd.DataFrame(v, index=shared, columns=shared)
    return rewired, rewired
