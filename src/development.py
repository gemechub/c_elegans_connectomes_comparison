import os
from paths import WORK, DATA

"""Fig 1a-b: weight x variability, and individuality across the Witvliet series."""
import numpy as np, pandas as pd, networkx as nx, community as louvain
from scipy import stats


def load(i):
    return pd.read_csv(os.path.join(DATA, "witvliet_%d_chemical.csv" % i), index_col=0)


A7, A8 = load(7).values, load(8).values
both = (A7 > 0) | (A8 > 0)
w = np.stack([A7[both], A8[both]])
mean = w.mean(0)
diff = np.abs(w[0] - w[1])
rel = diff / np.where(mean > 0, mean, 1)
print(
    "=== Fig 1a: adult pair (Witvliet 7 vs 8), %d connections present in either ==="
    % both.sum()
)
r_ = stats.rankdata(mean, method="ordinal")
q = pd.cut(r_, 4, labels=["Q1 weakest", "Q2", "Q3", "Q4 strongest"])
t = pd.DataFrame({"mean": mean, "rel": rel, "shared": (w[0] > 0) & (w[1] > 0), "q": q})
print(
    t.groupby("q", observed=True)
    .agg(
        n=("mean", "size"),
        mean_w=("mean", "mean"),
        conserved=("shared", "mean"),
        rel_diff=("rel", "mean"),
    )
    .to_string(float_format=lambda x: "%.3f" % x)
)
print(
    "  overall Jaccard %.3f ; Spearman(weight, relative difference) rho=%.3f p=%.1e"
    % (t.shared.mean(), *stats.spearmanr(t["mean"], t["rel"]))
)
print()
print("=== individuality across the series: measures vs maturation ===")


def metrics(A, names):
    G = nx.from_pandas_adjacency(
        pd.DataFrame(np.maximum(A, A.T), index=names, columns=names)
    )
    p = louvain.best_partition(G, weight="weight", random_state=42)
    lab = np.array([p[n] for n in names])
    Au = np.maximum(A, A.T)
    np.fill_diagonal(Au, 0)
    k = Au.sum(1)
    s = np.zeros(len(k))
    for c in np.unique(lab):
        ks = Au[:, lab == c].sum(1)
        s += np.divide(ks, k, out=np.zeros_like(ks), where=k > 0) ** 2
    P = 1 - s
    comms = sorted(set(lab))
    wA, VA = np.linalg.eig(A)
    i = np.argsort(np.abs(wA))[::-1]
    mag = np.abs(wA[i])
    VA = VA[:, i]
    wT, VT = np.linalg.eig(A.T)
    j = np.argsort(np.abs(wT))[::-1]
    VT = VT[:, j]
    num = den = 0.0
    for m in range(15):
        pp = np.abs(VA[:, m]) ** 2
        pp /= pp.sum()
        qq = np.abs(VT[:, m]) ** 2
        qq /= qq.sum()
        dm = np.array([pp[lab == c].sum() for c in comms])
        am = np.array([qq[lab == c].sum() for c in comms])
        num += mag[m] ** 2 * float(dm @ am)
        den += mag[m] ** 2
    return dict(
        k=len(comms),
        meanP=P.mean(),
        Q=louvain.modularity(p, G, weight="weight"),
        selfc=num / den,
        rho=mag[0],
    )


rows = []
for i in range(1, 9):
    A = load(i)
    nm = list(A.index)
    M = metrics(A.values.astype(float), nm)
    M.update(ds=i, edges=int((A.values > 0).sum()), weight=A.values.sum())
    rows.append(M)
d = pd.DataFrame(rows)[["ds", "edges", "weight", "k", "meanP", "Q", "rho", "selfc"]]
d.to_csv(os.path.join(WORK, "developmental_series.csv"), index=False)
print(d.to_string(index=False, float_format=lambda x: "%.3f" % x))
print()
print("residual spread after regressing on total weight (maturation proxy):")
for m in ["meanP", "Q", "selfc"]:
    sl, ic, r, p, se = stats.linregress(d.weight, d[m])
    res = d[m] - (sl * d.weight + ic)
    print(
        "  %-7s vs maturation r=%+.2f p=%.3f | residual SD %.3f | W7 %+.3f  W8 %+.3f  |diff| %.3f"
        % (m, r, p, res.std(), res.iloc[6], res.iloc[7], abs(res.iloc[6] - res.iloc[7]))
    )
