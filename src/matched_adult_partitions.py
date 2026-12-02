import os
from paths import WORK

"""Consensus partitions for the matched adult comparison in Table S8."""
import numpy as np, pandas as pd, networkx as nx, community as louvain
from connectomes import P

OUT = os.path.join(WORK, "ladder")
os.makedirs(OUT, exist_ok=True)
NET = {"W7": "witvliet7", "W8": "witvliet8", "CH": "cook_herm", "CM": "cook_male"}


def comb(k):
    return pd.read_csv(
        os.path.join(P, "shared_all__%s_combined.csv" % NET[k]), index_col=0
    )


def chem(k):
    return pd.read_csv(os.path.join(P, "shared_all__%s_chem.csv" % NET[k]), index_col=0)


def undirected(df):
    A = df.values.astype(float)
    A = A + A.T
    np.fill_diagonal(A, 0)
    return A


def consensus(k, nrun=100):
    f = os.path.join(OUT, "%s.npy" % k)
    if os.path.exists(f):
        return np.load(f)
    df = comb(k)
    names = list(df.index)
    A = undirected(df)
    n = len(names)
    C = np.zeros((n, n))
    for s in range(nrun):
        G = nx.from_pandas_adjacency(pd.DataFrame(A, index=names, columns=names))
        p = louvain.best_partition(G, weight="weight", random_state=s)
        lab = np.array([p[x] for x in names])
        C += lab[:, None] == lab[None, :]
    C /= nrun
    G = nx.from_numpy_array(C)
    p = louvain.best_partition(G, weight="weight", random_state=42)
    lab = np.array([p[i] for i in range(n)])
    np.save(f, lab)
    return lab


if __name__ == "__main__":
    for k in NET:
        consensus(k)
        print("consensus done", k, flush=True)
