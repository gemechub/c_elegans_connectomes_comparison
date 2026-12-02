from paths import WORK
import os, numpy as np, pandas as pd, networkx as nx, igraph as ig, leidenalg, community as louvain
from connectomes import P
from sklearn.metrics import (
    normalized_mutual_info_score as NMI,
)


def ld(n):
    return pd.read_csv(os.path.join(P, n), index_col=0)


NET = {
    "W7": ld("shared_all__witvliet7_combined.csv"),
    "W8": ld("shared_all__witvliet8_combined.csv"),
    "CH": ld("shared_all__cook_herm_combined.csv"),
    "CM": ld("shared_all__cook_male_combined.csv"),
}


def sym(df):
    A = df.values.astype(float)
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0)
    return pd.DataFrame(A, index=df.index, columns=df.columns)


def louv(df, seed=42):
    G = nx.from_pandas_adjacency(sym(df))
    return louvain.best_partition(G, weight="weight", random_state=seed)


def leid(df, seed=42):
    A = sym(df)
    G = ig.Graph.Weighted_Adjacency(
        A.values.tolist(), mode="undirected", attr="weight", loops=False
    )
    p = leidenalg.find_partition(
        G,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        seed=seed,
        resolution_parameter=1.0,
    )
    return {A.index[i]: p.membership[i] for i in range(len(A))}


def info(df, seed=42):
    A = sym(df)
    G = ig.Graph.Weighted_Adjacency(
        A.values.tolist(), mode="undirected", attr="weight", loops=False
    )
    import random

    ig.set_random_number_generator(random.Random(seed))
    p = G.community_infomap(edge_weights="weight")
    return {A.index[i]: p.membership[i] for i in range(len(A))}


ALGO = {"Louvain": louv, "Leiden": leid, "Infomap": info}
# Compare independently seeded partitions across 25 runs.
def consensus_nmi(a, b, fn, nseed=25):
    v = []
    for s in range(nseed):
        ma = fn(NET[a], seed=s)
        mb = fn(NET[b], seed=s)
        sh = [n for n in NET[a].index if n in mb]
        v.append(NMI([ma[n] for n in sh], [mb[n] for n in sh]))
    return np.mean(v), np.std(v)


rows = []
for lab, a, b in [
    ("I  individual  W7-W8", "W7", "W8"),
    ("II methodological W7-CH", "W7", "CH"),
    ("II methodological W8-CH", "W8", "CH"),
    ("III sex  CH-CM", "CH", "CM"),
]:
    r = {"comparison": lab}
    for an, fn in ALGO.items():
        m, s = consensus_nmi(a, b, fn)
        r[an] = "%.3f±%.3f" % (m, s)
        r[an + "_mean"] = m
    r["mean3"] = np.mean([r[k + "_mean"] for k in ALGO])
    rows.append(r)
df = pd.DataFrame(rows)
cols = ["comparison"] + list(ALGO) + ["mean3"]
print(df[cols].to_string(index=False))
df.to_csv(os.path.join(WORK, "table_s9_recomputed.csv"), index=False)
