import os
from paths import WORK, DATA

"""Fig 1f: PCA of global graph descriptors across all available connectomes.
Ten networks: 8 Witvliet (L1->adult) + Cook hermaphrodite + Cook male, on the 161-neuron
matched set so that node identity is held constant and only wiring differs."""
import numpy as np, pandas as pd, networkx as nx, community as louvain
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from connectomes import P

COMMON = list(
    pd.read_csv(os.path.join(DATA, "witvliet_1_chemical.csv"), index_col=0).index
)


def cook(which):
    return pd.read_csv(os.path.join(P, "full_cook_%s_chem.csv" % which), index_col=0)


def wit(i):
    return pd.read_csv(os.path.join(DATA, "witvliet_%d_chemical.csv" % i), index_col=0)


# common node set across ALL ten networks
ch, cm = cook("herm"), cook("male")
nodes = [n for n in COMMON if n in ch.index and n in cm.index]
print("nodes common to all ten networks:", len(nodes))
NETS = {}
for i in range(1, 9):
    NETS["W%d" % i] = wit(i).reindex(index=nodes, columns=nodes).fillna(0)
NETS["CookH"] = ch.loc[nodes, nodes]
NETS["CookM"] = cm.loc[nodes, nodes]


def desc(A):
    W = A.values.astype(float)
    np.fill_diagonal(W, 0)
    B = (W > 0).astype(float)
    G = nx.from_numpy_array(B, create_using=nx.DiGraph)
    Gu = nx.from_numpy_array(np.maximum(B, B.T))
    n = len(W)
    dens = B.sum() / (n * (n - 1))
    nz = W[W > 0]
    d = dict(
        density=dens,
        mean_w=nz.mean(),
        cv_w=nz.std() / nz.mean(),
        gini=float(np.abs(np.subtract.outer(nz, nz)).mean() / (2 * nz.mean())),
        reciprocity=nx.reciprocity(G) or 0.0,
        transitivity=nx.transitivity(Gu),
        clustering=nx.average_clustering(Gu),
        assortativity=nx.degree_assortativity_coefficient(Gu),
        efficiency=nx.global_efficiency(Gu),
        in_out_corr=float(np.corrcoef(W.sum(0), W.sum(1))[0, 1]),
    )
    p = louvain.best_partition(Gu, random_state=42)
    d["modularity"] = louvain.modularity(p, Gu)
    d["k"] = len(set(p.values()))
    ev = np.abs(np.linalg.eigvals(W / max(nz.mean(), 1e-9)))
    ev = np.sort(ev)[::-1]
    d["spec_gap"] = 1 - ev[1] / ev[0]
    d["eff_dim"] = (np.sum(ev**2) ** 2) / np.sum(ev**4)
    return d


rows = {k: desc(v) for k, v in NETS.items()}
D = pd.DataFrame(rows).T
D.to_csv(os.path.join(WORK, "ordination_descriptors.csv"))
pd.set_option("display.width", 220)
print(D.to_string(float_format=lambda x: "%.3f" % x))
DC = D.drop(columns=["density", "mean_w"])  # density-controlled view
for tag, X in [("all descriptors", D), ("density-controlled", DC)]:
    Z = StandardScaler().fit_transform(X.values)
    pc = PCA(n_components=3).fit(Z)
    Y = pc.transform(Z)
    print()
    print("=== PCA, %s ===" % tag)
    print("  explained variance: %s" % np.round(pc.explained_variance_ratio_, 3))
    out = pd.DataFrame(Y[:, :2], index=X.index, columns=["PC1", "PC2"])
    out["group"] = ["larva"] * 6 + ["adult H"] * 2 + ["adult H", "male"]
    print(out.to_string(float_format=lambda x: "%+.2f" % x))
    load = pd.Series(pc.components_[0], index=X.columns).sort_values(
        key=abs, ascending=False
    )
    print(
        "  PC1 top loadings: %s"
        % ", ".join("%s %+.2f" % (k, v) for k, v in load.head(5).items())
    )
