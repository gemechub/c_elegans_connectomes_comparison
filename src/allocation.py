import os
from paths import WORK

"""Dynamical allocation under the drive and co-activity conventions."""
import numpy as np, pandas as pd
from connectomes import allocation_by_community, load, memb, spectrum, variants

from figures.labels import HN, MN


rows = []
modes = []
for sex, NM in [("herm", HN), ("male", MN)]:
    d = load(sex)
    names = np.array(d.index)
    A = d.values.astype(float)
    lab = np.array([memb(sex)[n] for n in names])
    for conv, base in [("drive (A)", A), ("co-activity (A^T)", A.T)]:
        for wname in ["raw", "binary", "rank", "log1p"]:
            Av = variants(base)[wname] if wname != "raw" else base
            p = allocation_by_community(Av, lab)
            arr = np.array(list(p.values()))
            q = arr[arr > 0]
            H = -(q * np.log(q)).sum()
            conc = 1 - H / np.log(len(np.unique(lab)))
            top = max(p, key=p.get)
            rows.append(
                dict(
                    sex=sex,
                    convention=conv,
                    weights=wname,
                    top_module=NM[top],
                    top_share=p[top],
                    top2=np.sort(arr)[::-1][:2].sum(),
                    concentration=conc,
                )
            )
        # mode identity, raw weights
        w, V = spectrum(base)
        mag = np.abs(w)
        for m in range(5):
            v = np.abs(V[:, m]) ** 2
            v /= v.sum()
            cs = {c: v[lab == c].sum() for c in np.unique(lab)}
            t = max(cs, key=cs.get)
            modes.append(
                dict(
                    sex=sex,
                    convention=conv,
                    mode=m + 1,
                    ratio=mag[m] / mag[0],
                    community=NM[t],
                    mass=cs[t],
                )
            )
a = pd.DataFrame(rows)
a.to_csv(os.path.join(WORK, "dynamical_allocation.csv"), index=False)
b = pd.DataFrame(modes)
b.to_csv(os.path.join(WORK, "dominant_mode_allocation.csv"), index=False)
pd.set_option("display.width", 210)
print("=== dynamical allocation, both conventions ===")
print(a.to_string(index=False, float_format=lambda x: "%.3f" % x))
print()
piv = a.pivot_table(
    index=["convention", "weights"], columns="sex", values="concentration"
)
print("concentration index, male minus hermaphrodite:")
print((piv["male"] - piv["herm"]).round(3).to_string())
print()
print("=== top-5 mode identity, both conventions (raw weights) ===")
print(b.to_string(index=False, float_format=lambda x: "%.3f" % x))
