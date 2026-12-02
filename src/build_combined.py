import os
from paths import WORK

"""Fig 4a: synthetic intermediates between the hermaphrodite and male connectomes.

  FH   full hermaphrodite (280)
  SH   shared-only hermaphrodite (269)           <- common starting point
  RO   Rewire-Only  = shared-only MALE (269)     : male partner choice, zero added neurons
  AO   Add-Only     = SH core + 89 male-specific neurons wired as in the male
  FM   full male (358)

Three weight conventions for AO:
  free    male weights copied verbatim (total capacity grows)
  fixed   each shared neuron's out-strength renormalised back to its hermaphrodite value
  binary  all matrices binarised (no weight convention at all)
"""
import numpy as np, pandas as pd
from connectomes import P, load

OUT = os.path.join(WORK, "fig4")
os.makedirs(OUT, exist_ok=True)
ISO = ["ADAR", "BAGR", "CA01", "URYDL"]
FH = pd.read_csv(os.path.join(P, "full_cook_herm_combined.csv"), index_col=0)
FM = pd.read_csv(os.path.join(P, "full_cook_male_combined.csv"), index_col=0)
FH = FH.loc[list(load("herm").index), list(load("herm").index)]
FM = FM.loc[list(load("male").index), list(load("male").index)]
shared = [n for n in FH.index if n in FM.index]
mspec = [n for n in FM.index if n not in set(shared)]
print("shared %d   male-specific %d" % (len(shared), len(mspec)))
SH = FH.loc[shared, shared].copy()
RO = FM.loc[shared, shared].copy()


def add_only(conv="free"):
    nodes = shared + mspec
    A = pd.DataFrame(0.0, index=nodes, columns=nodes)
    A.loc[shared, shared] = SH.values  # hermaphrodite core, unchanged
    A.loc[mspec, mspec] = FM.loc[mspec, mspec].values  # male-specific internal wiring
    A.loc[shared, mspec] = FM.loc[shared, mspec].values  # shared -> male-specific
    A.loc[mspec, shared] = FM.loc[mspec, shared].values  # male-specific -> shared
    if conv == "fixed":
        # restore each shared neuron's hermaphrodite out-strength
        tgt = SH.values.sum(1)
        cur = A.loc[shared, :].values.sum(1)
        f = np.divide(tgt, cur, out=np.ones_like(tgt), where=cur > 0)
        A.loc[shared, :] = A.loc[shared, :].values * f[:, None]
    return A


for conv in ["free", "fixed"]:
    add_only(conv).to_csv(os.path.join(OUT, "AO_%s.csv" % conv))
SH.to_csv(os.path.join(OUT, "SH.csv"))
RO.to_csv(os.path.join(OUT, "RO.csv"))
FH.to_csv(os.path.join(OUT, "FH.csv"))
FM.to_csv(os.path.join(OUT, "FM.csv"))
for k in ["FH", "SH", "RO", "AO_free", "AO_fixed", "FM"]:
    A = pd.read_csv(os.path.join(OUT, "%s.csv" % k), index_col=0)
    print(
        "  %-9s n=%3d  edges %5d  weight %8.0f"
        % (k, len(A), (A.values > 0).sum(), A.values.sum())
    )
