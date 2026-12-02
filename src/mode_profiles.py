import os
from paths import WORK

"""Per-mode drive/activity dissociation.
For each dynamical mode, the right eigenvector of A describes drive and its left
eigenvector describes co-activity. If the driving module and the active module are
the same, the mode is self-contained (dedicated). If they differ, the mode carries activity
from one module to another (staged)."""
import numpy as np, pandas as pd
from connectomes import load, memb

from figures.labels import HN, MN


def mass(v, lab, comms):
    p = np.abs(v) ** 2
    p = p / p.sum()
    return np.array([p[lab == c].sum() for c in comms])


def analyse(sex, NM, transform="raw", nm=15):
    d = load(sex)
    names = np.array(d.index)
    A = d.values.astype(float)
    if transform != "raw":
        from connectomes import variants

        A = variants(A)[transform]
    lab = np.array([memb(sex)[n] for n in names])
    comms = sorted(set(lab))
    # right eigenvectors of A^T  = co-activity ; right eigenvectors of A = drive
    wA, VA = np.linalg.eig(A)
    iA = np.argsort(np.abs(wA))[::-1]
    wA, VA = wA[iA], VA[:, iA]
    wT, VT = np.linalg.eig(A.T)
    iT = np.argsort(np.abs(wT))[::-1]
    wT, VT = wT[iT], VT[:, iT]
    rows = []
    num = 0.0
    den = 0.0
    for m in range(nm):
        dm = mass(VA[:, m], lab, comms)  # drive profile
        am = mass(VT[:, m], lab, comms)  # activity profile
        overlap = float(
            np.sqrt(dm * am).sum()
        )  # Bhattacharyya coefficient, 1 = identical
        w = float(np.abs(wA[m]) ** 2)
        num += w * overlap
        den += w
        rows.append(
            dict(
                sex=sex,
                transform=transform,
                mode=m + 1,
                ratio=float(np.abs(wA[m]) / np.abs(wA[0])),
                drive=NM[comms[int(dm.argmax())]],
                driveshare=float(dm.max()),
                active=NM[comms[int(am.argmax())]],
                activeshare=float(am.max()),
                overlap=overlap,
                same=NM[comms[int(dm.argmax())]] == NM[comms[int(am.argmax())]],
            )
        )
    return pd.DataFrame(rows), num / den


res = []
summ = []
for sex, NM in [("herm", HN), ("male", MN)]:
    for tr in ["raw", "binary", "rank", "log1p"]:
        df, ali = analyse(sex, NM, tr)
        res.append(df)
        summ.append(
            dict(
                sex=sex, transform=tr, alignment=ali, frac_same=float(df["same"].mean())
            )
        )
R = pd.concat(res)
R.to_csv(os.path.join(WORK, "dissociation_modes.csv"), index=False)
S = pd.DataFrame(summ)
S.to_csv(os.path.join(WORK, "dissociation_summary.csv"), index=False)
pd.set_option("display.width", 200)
print(
    "=== weighted drive/activity alignment (1 = every mode drives and activates the same module) ==="
)
print(S.to_string(index=False, float_format=lambda x: "%.3f" % x))
print()
print("=== per-mode detail (raw weights) ===")
print(
    R.loc[R["transform"] == "raw"]
    .drop(columns=["transform"])
    .to_string(index=False, float_format=lambda x: "%.3f" % x)
)
