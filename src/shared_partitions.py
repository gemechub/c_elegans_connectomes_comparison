import os
from paths import WORK

"""Fig 2: does specialization come from appending neurons or reorganizing the shared network?
Four conditions: full herm, shared-only herm, shared-only male, full male."""
import numpy as np, pandas as pd, networkx as nx, community as louvain
from connectomes import P, load

OUT = os.path.join(WORK, "fig2")
os.makedirs(OUT, exist_ok=True)
ISO = ["ADAR", "BAGR", "CA01", "URYDL"]


def net(cond):
    if cond == "FH":
        n = list(load("herm").index)
        A = pd.read_csv(
            os.path.join(P, "full_cook_herm_combined.csv"), index_col=0
        ).loc[n, n]
    elif cond == "FM":
        n = list(load("male").index)
        A = pd.read_csv(
            os.path.join(P, "full_cook_male_combined.csv"), index_col=0
        ).loc[n, n]
    else:
        sex = "herm" if cond == "SH" else "male"
        names = sorted(set(load("herm").index) & set(load("male").index))
        A = pd.read_csv(
            os.path.join(P, f"full_cook_{sex}_combined.csv"), index_col=0
        ).loc[names, names]
    return A


def consensus(cond, nrun=100):
    f = os.path.join(OUT, "%s.npy" % cond)
    if os.path.exists(f):
        return
    A = net(cond)
    names = list(A.index)
    M = A.values.astype(float)
    M = M + M.T
    np.fill_diagonal(M, 0)
    G = nx.from_pandas_adjacency(pd.DataFrame(M, index=names, columns=names))
    n = len(names)
    C = np.zeros((n, n))
    for s in range(nrun):
        p = louvain.best_partition(G, weight="weight", random_state=s)
        lab = np.array([p[x] for x in names])
        C += lab[:, None] == lab[None, :]
    C /= nrun
    p = louvain.best_partition(nx.from_numpy_array(C), weight="weight", random_state=42)
    np.save(f, np.array([p[i] for i in range(n)]))
    print("consensus", cond, "k=%d" % len(set(p.values())), flush=True)


if __name__ == "__main__":
    for c in ["SH", "SM", "FH", "FM"]:
        consensus(c)
