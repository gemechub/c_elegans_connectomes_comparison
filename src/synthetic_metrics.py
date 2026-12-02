import os
from paths import WORK
import numpy as np, pandas as pd, networkx as nx, community as louvain

OUT = os.path.join(WORK, "fig4")


def undirected(A):
    M = A.astype(float)
    M = M + M.T
    np.fill_diagonal(M, 0)
    return M


def consensus(M, names, nrun=60, seed0=0):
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


def selfc(A, lab, nm=15):
    comms = sorted(set(lab))
    wA, VA = np.linalg.eig(A)
    i = np.argsort(np.abs(wA))[::-1]
    mag = np.abs(wA[i])
    VA = VA[:, i]
    wT, VT = np.linalg.eig(A.T)
    j = np.argsort(np.abs(wT))[::-1]
    VT = VT[:, j]
    num = den = 0.0
    for m in range(min(nm, len(mag))):
        p = np.abs(VA[:, m]) ** 2
        p /= p.sum()
        q = np.abs(VT[:, m]) ** 2
        q /= q.sum()
        dm = np.array([p[lab == c].sum() for c in comms])
        am = np.array([q[lab == c].sum() for c in comms])
        num += mag[m] ** 2 * float(dm @ am)
        den += mag[m] ** 2
    return num / den
