"""Added-subgraph nulls with 500 realizations by default.

A0  real Add-Only (observed)
A1  internal wiring of the 89 added neurons randomised, degree-preserving; attachments kept
A2  internal wiring of the 89 added neurons removed entirely
A3  89 'ordinary' neurons: in/out degrees and weights resampled from the shared-neuron
    distribution, attached at random, total added weight matched
"""
import sys, os, json
import numpy as np, pandas as pd, networkx as nx
from synthetic_metrics import OUT

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
AO = pd.read_csv(os.path.join(OUT, "AO_free_chem.csv"), index_col=0)
SH = pd.read_csv(os.path.join(OUT, "SH_chem.csv"), index_col=0)
shared = list(SH.index)
mspec = [n for n in AO.index if n not in set(shared)]
names = list(AO.index)
pos = {n: i for i, n in enumerate(names)}
ns, nm = len(shared), len(mspec)


def rho(A):
    return float(np.abs(np.linalg.eigvals(A)).max())


A0 = AO.values.astype(float)
r0 = rho(A0)
A2 = AO.copy()
A2.loc[mspec, mspec] = 0.0
r2 = rho(A2.values.astype(float))
f = os.path.join(OUT, "addnulls3.json")
d = {"A0": r0, "A2": r2, "A1": [], "A3": []}
sub = AO.loc[mspec, mspec].values.astype(float)
Sv = SH.values.astype(float)
out_deg = (Sv > 0).sum(1)
in_deg = (Sv > 0).sum(0)
wts = Sv[Sv > 0]
tot_added = A0.sum() - Sv.sum()
sh_idx = [pos[x] for x in shared]
while len(d["A1"]) < N or len(d["A3"]) < N:
    rng = np.random.RandomState(700000 + len(d["A1"]) * 7 + len(d["A3"]))
    if len(d["A1"]) < N:
        G = nx.from_pandas_adjacency(
            pd.DataFrame((sub > 0).astype(int), index=mspec, columns=mspec),
            create_using=nx.DiGraph,
        )
        E = G.number_of_edges()
        try:
            nx.directed_edge_swap(
                G, nswap=E * 2, max_tries=E * 40, seed=int(rng.randint(2**31))
            )
        except Exception:
            pass
        B = nx.to_pandas_adjacency(G, nodelist=mspec).values
        ww = rng.permutation(sub[sub > 0])
        Bv = np.zeros_like(sub)
        idx = np.argwhere(B > 0)
        for k, (i, j) in enumerate(idx):
            Bv[i, j] = ww[k % len(ww)]
        T = AO.copy()
        T.loc[mspec, mspec] = Bv
        d["A1"].append(rho(T.values.astype(float)))
    if len(d["A3"]) < N:
        T = np.zeros_like(A0)
        T[np.ix_(sh_idx, sh_idx)] = Sv
        od = rng.choice(out_deg, nm)
        idg = rng.choice(in_deg, nm)
        for k, n_ in enumerate(mspec):
            i = pos[n_]
            tg = rng.choice(len(names), min(od[k], len(names)), replace=False)
            T[i, tg] = rng.choice(wts, len(tg))
            sr = rng.choice(len(names), min(idg[k], len(names)), replace=False)
            T[sr, i] = rng.choice(wts, len(sr))
        np.fill_diagonal(T, 0)
        T[np.ix_(sh_idx, sh_idx)] = Sv
        add = T.sum() - Sv.sum()
        if add > 0:
            msk = np.ones_like(T, bool)
            msk[np.ix_(sh_idx, sh_idx)] = False
            T[msk] *= tot_added / add
        d["A3"].append(rho(T))
    if len(d["A1"]) % 25 == 0:
        print(f"Added-subgraph nulls: {len(d['A1'])}/{N}", flush=True)
json.dump(d, open(f, "w"))
a1 = np.array(d["A1"])
a3 = np.array(d["A3"])
print("A0 %.2f  A2 %.2f" % (r0, r2))
print(
    "A1 %.2f +/- %.2f  z=%+.1f  n=%d"
    % (a1.mean(), a1.std(), (r0 - a1.mean()) / a1.std(), len(a1))
)
print(
    "A3 %.2f +/- %.2f  z=%+.1f  n=%d"
    % (a3.mean(), a3.std(), (r0 - a3.mean()) / a3.std(), len(a3))
)
