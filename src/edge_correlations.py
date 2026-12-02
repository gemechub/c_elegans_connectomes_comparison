"""Fig. 1e: Spearman correlation of edge weights between reconstructions, over the union of
connections present in either member of a pair (absent connections count as weight 0), on the
161 neurons common to all ten reconstructions. Writes outputs/edge_weight_correlations.csv."""
import os
from paths import WORK, DATA
import numpy as np, pandas as pd
from scipy.stats import spearmanr

W = {
    i: pd.read_csv(os.path.join(DATA, "witvliet_%d_chemical.csv" % i), index_col=0)
    for i in range(1, 9)
}
CH = pd.read_csv(os.path.join(DATA, "full_cook_herm_chem.csv"), index_col=0)
CM = pd.read_csv(os.path.join(DATA, "full_cook_male_chem.csv"), index_col=0)
names = [n for n in W[7].index if n in CH.index and n in CM.index]
M = {"W%d" % i: W[i].loc[names, names].values.astype(float) for i in W}
M["CookH"] = CH.loc[names, names].values.astype(float)
M["CookM"] = CM.loc[names, names].values.astype(float)
keys = list(M)
R = pd.DataFrame(np.eye(len(keys)), index=keys, columns=keys)
for i, a in enumerate(keys):
    for b in keys[i + 1 :]:
        mask = (M[a] > 0) | (M[b] > 0)
        R.loc[a, b] = R.loc[b, a] = spearmanr(M[a][mask], M[b][mask]).correlation
R.to_csv(os.path.join(WORK, "edge_weight_correlations.csv"))
print("neurons", len(names))
print("individual (W7-W8)            %.3f" % R.loc["W7", "W8"])
print("pipeline (W7,W8 vs CookH)     %.3f" % R.loc[["W7", "W8"], "CookH"].mean())
print("sex (CookH-CookM)             %.3f" % R.loc["CookH", "CookM"])
print(
    "larvae (W1-6) vs adults (W7, W8, CookH)  %.3f"
    % R.loc[["W%d" % i for i in range(1, 7)], ["W7", "W8", "CookH"]].values.mean()
)
