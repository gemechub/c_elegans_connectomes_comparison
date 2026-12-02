from paths import ROOT, RESULTS
import numpy as np, pandas as pd, json, os

BASE = ROOT
P = os.path.join(BASE, "data", "processed")
R = RESULTS
ISO = ["ADAR", "BAGR", "CA01", "URYDL"]


def load(sex):
    f = "full_cook_herm_chem.csv" if sex == "herm" else "full_cook_male_chem.csv"
    d = pd.read_csv(os.path.join(P, f), index_col=0)
    if sex == "male":
        keep = [n for n in d.index if n not in ISO]
        d = d.loc[keep, keep]
    # Keep chemical self-connections in the directed analysis.
    return d


def memb(sex):
    j = json.load(open(os.path.join(R, "phase1_full", f"phase1_consensus_{sex}.json")))
    return j["membership"]


def variants(A):
    """A: ndarray weights. Return dict of weight-transform variants."""
    out = {}
    out["raw"] = A.copy()
    B = (A > 0).astype(float)
    out["binary"] = B
    # rank-normalised: replace nonzero weights by their rank/ n, scaled so mean nonzero =1
    from scipy.stats import rankdata

    nz = A[A > 0]
    order = rankdata(nz, method="average")  # average ranks: deterministic under ties
    Rk = np.zeros_like(A)
    Rk[A > 0] = order / len(nz)
    Rk[A > 0] = Rk[A > 0] / Rk[A > 0].mean()
    out["rank"] = Rk
    out["log1p"] = np.log1p(A)
    # global weight normalisation: divide by mean nonzero weight (pure scale removal)
    out["meanscaled"] = A / nz.mean()
    return out


def spectrum(A):
    w, V = np.linalg.eig(A)
    idx = np.argsort(np.abs(w))[::-1]
    return w[idx], V[:, idx]


def allocation_by_community(A, lab, nm=15):
    w, V = spectrum(A)
    mag = np.abs(w)
    tot = {c: 0.0 for c in np.unique(lab)}
    for m in range(nm):
        v = np.abs(V[:, m]) ** 2
        s = v.sum()
        for c in tot:
            tot[c] += mag[m] ** 2 * v[lab == c].sum() / s
    T = sum(tot.values())
    return {c: tot[c] / T for c in tot}
