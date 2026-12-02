"""How the two developmental changes combine (Table 3 and Supplementary Tables S6–S7).

For the hermaphrodite shared subnetwork (SH), Rewire-Only (RO), Add-Only (AO, male weights) and
the complete male (FM): (i) the drive-to-expression transfer matrix with the HERMAPHRODITE's
community labels held fixed (the 89 added neurons as one extra block), and (ii) the crosstab of
each network's own consensus partition against the hermaphrodite's labels.
Writes the transfer summaries and community crosstabs as CSV.
"""
import os
from paths import WORK
import numpy as np, pandas as pd
from connectomes import memb

F4 = os.path.join(WORK, "fig4")
mh = memb("herm")
mm = memb("male")
LAB = pd.read_csv(os.path.join(WORK, "community_labels.csv"))
HN = {int(r.community): r["short"] for _, r in LAB[LAB.network == "herm"].iterrows()}
ORDER = [2, 1, 0, 3, 4]
NETS = [
    ("SH", "SH_chem.csv", "SH.csv", "lab_SH_weighted.npy"),
    ("RO", "RO_chem.csv", "RO.csv", "lab_RO_weighted.npy"),
    ("AO", "AO_free_chem.csv", "AO_free.csv", "lab_AO_free_weighted.npy"),
    ("FM", "FM_chem.csv", "FM.csv", "lab_FM_weighted.npy"),
]


def transfer(A, lab, comms, nm=15):
    wA, VA = np.linalg.eig(A)
    i = np.argsort(np.abs(wA))[::-1]
    mag = np.abs(wA[i])
    VA = VA[:, i]
    wT, VT = np.linalg.eig(A.T)
    j = np.argsort(np.abs(wT))[::-1]
    VT = VT[:, j]
    T = np.zeros((len(comms), len(comms)))
    for m in range(nm):
        p = np.abs(VA[:, m]) ** 2
        p /= p.sum()
        q = np.abs(VT[:, m]) ** 2
        q /= q.sum()
        dm = np.array([p[lab == c].sum() for c in comms])
        am = np.array([q[lab == c].sum() for c in comms])
        T += mag[m] ** 2 * np.outer(dm, am)
    return 100 * T / T.sum()


rows = []
summary = {}
for name, chem, comb, labf in NETS:
    d = pd.read_csv(os.path.join(F4, chem), index_col=0)
    names = list(d.index)
    A = d.values.astype(float)
    hl = np.array([HN[mh[n]] if n in mh else "Added" for n in names])
    comms = [HN[c] for c in ORDER] + (["Added"] if "Added" in hl else [])
    T = pd.DataFrame(transfer(A, hl, comms), index=comms, columns=comms)
    T.to_csv(os.path.join(WORK, "combine_transfer_%s.csv" % name))
    own = np.load(os.path.join(F4, labf))
    ct = pd.crosstab(
        pd.Series(hl, name="hermaphrodite label"), pd.Series(own, name="own community")
    )
    ct.to_csv(os.path.join(WORK, "combine_crosstab_%s.csv" % name))
    summary[name] = dict(
        chemo_to_headnav=T.loc[HN[2], HN[1]],
        headnav_self=T.loc[HN[1], HN[1]],
        loco_self=T.loc[HN[3], HN[3]],
        added_self=T.loc["Added", "Added"] if "Added" in comms else np.nan,
        added_to_loco=T.loc["Added", HN[3]] if "Added" in comms else np.nan,
        added_to_postloco=T.loc["Added", HN[0]] if "Added" in comms else np.nan,
        selfc_hermlabels=np.trace(T.values),
        n_own=len(set(own)),
    )
    print(
        "==",
        name,
        "self-contained with hermaphrodite labels %.1f%%" % np.trace(T.values),
    )
    print(T.round(1).to_string())
    print(ct.to_string())
    print()
S = pd.DataFrame(summary).T
S.to_csv(os.path.join(WORK, "combine_transfer.csv"))
