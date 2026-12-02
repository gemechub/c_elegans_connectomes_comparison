import os
from paths import WORK
import numpy as np, pandas as pd
from matched_adult_partitions import comb, chem, undirected, NET, OUT


def pz(Au, lab):
    k = Au.sum(1)
    s = np.zeros(len(k))
    for c in np.unique(lab):
        ks = Au[:, lab == c].sum(1)
        s += np.divide(ks, k, out=np.zeros_like(ks), where=k > 0) ** 2
    Pc = 1 - s
    z = np.zeros(len(k))
    for c in np.unique(lab):
        m = lab == c
        kin = Au[np.ix_(m, m)].sum(1)
        mu, sd = kin.mean(), kin.std()
        z[m] = (kin - mu) / sd if sd > 0 else 0
    return Pc, z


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
        w = mag[m] ** 2
        num += w * float(dm @ am)
        den += w
    return num / den


def null_selfc(A, lab, nm=15, nperm=2000, seed=3):
    comms = sorted(set(lab))
    rng = np.random.RandomState(seed)
    wA, VA = np.linalg.eig(A)
    i = np.argsort(np.abs(wA))[::-1]
    mag = np.abs(wA[i])
    VA = VA[:, i]
    wT, VT = np.linalg.eig(A.T)
    j = np.argsort(np.abs(wT))[::-1]
    VT = VT[:, j]
    Pm = [np.abs(VA[:, m]) ** 2 / np.sum(np.abs(VA[:, m]) ** 2) for m in range(nm)]
    Qm = [np.abs(VT[:, m]) ** 2 / np.sum(np.abs(VT[:, m]) ** 2) for m in range(nm)]
    W = mag[:nm] ** 2

    def f(l):
        num = 0.0
        for m in range(nm):
            dm = np.array([Pm[m][l == c].sum() for c in comms])
            am = np.array([Qm[m][l == c].sum() for c in comms])
            num += W[m] * float(dm @ am)
        return num / W.sum()

    obs = f(lab)
    nl = np.array([f(rng.permutation(lab)) for _ in range(nperm)])
    return obs, nl.mean(), nl.std(), (obs - nl.mean()) / nl.std()


rows = []
for k in NET:
    lab = np.load(os.path.join(OUT, "%s.npy" % k))
    Au = undirected(comb(k))
    Pc, z = pz(Au, lab)
    hub = z > 2.5
    prov = int(((Pc <= 0.30) & hub).sum())
    conn = int(((Pc > 0.30) & (Pc <= 0.75) & hub).sum())
    hr = prov / (prov + conn) if prov + conn else 0.0
    A = chem(k).values.astype(float)  # autapses retained (see lib0.load)
    sc, mu, sd, zz = null_selfc(A, lab)
    rows.append(
        dict(
            net=k,
            k=len(set(lab)),
            meanP=Pc.mean(),
            prov=prov,
            conn=conn,
            hub_ratio=hr,
            self_contained=sc,
            null_mean=mu,
            null_z=zz,
        )
    )
d = pd.DataFrame(rows)
d.to_csv(os.path.join(WORK, "table_s8.csv"), index=False)
pd.set_option("display.width", 220)
print(d.to_string(index=False, float_format=lambda x: "%.3f" % x))
print()
