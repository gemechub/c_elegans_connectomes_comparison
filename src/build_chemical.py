import os
from paths import WORK

"""Chemical-only (directed) counterparts of the Fig 4 conditions.
Community detection uses the combined matrices; spectral quantities require these."""
import numpy as np, pandas as pd
from connectomes import P, load

OUT = os.path.join(WORK, "fig4")
FHc = pd.read_csv(os.path.join(P, "full_cook_herm_chem.csv"), index_col=0)
FMc = pd.read_csv(os.path.join(P, "full_cook_male_chem.csv"), index_col=0)
FHc = FHc.loc[list(load("herm").index), list(load("herm").index)]
FMc = FMc.loc[list(load("male").index), list(load("male").index)]
shared = [n for n in FHc.index if n in FMc.index]
mspec = [n for n in FMc.index if n not in set(shared)]
SHc = FHc.loc[shared, shared].copy()
ROc = FMc.loc[shared, shared].copy()


def add_only(conv):
    nodes = shared + mspec
    A = pd.DataFrame(0.0, index=nodes, columns=nodes)
    A.loc[shared, shared] = SHc.values
    A.loc[mspec, mspec] = FMc.loc[mspec, mspec].values
    A.loc[shared, mspec] = FMc.loc[shared, mspec].values
    A.loc[mspec, shared] = FMc.loc[mspec, shared].values
    if conv == "fixed":
        tgt = SHc.values.sum(1)
        cur = A.loc[shared, :].values.sum(1)
        f = np.divide(tgt, cur, out=np.ones_like(tgt), where=cur > 0)
        A.loc[shared, :] = A.loc[shared, :].values * f[:, None]
    return A


FHc.to_csv(os.path.join(OUT, "FH_chem.csv"))
SHc.to_csv(os.path.join(OUT, "SH_chem.csv"))
ROc.to_csv(os.path.join(OUT, "RO_chem.csv"))
FMc.to_csv(os.path.join(OUT, "FM_chem.csv"))
for c in ["free", "fixed"]:
    add_only(c).to_csv(os.path.join(OUT, "AO_%s_chem.csv" % c))
for k in ["FH", "SH", "RO", "AO_free", "AO_fixed", "FM"]:
    A = pd.read_csv(os.path.join(OUT, "%s_chem.csv" % k), index_col=0)
    print(
        "  %-9s n=%3d edges %5d weight %8.0f  rho %7.2f"
        % (
            k,
            len(A),
            (A.values > 0).sum(),
            A.values.sum(),
            np.abs(np.linalg.eigvals(A.values.astype(float))).max(),
        )
    )
