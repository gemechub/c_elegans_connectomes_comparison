"""Community display labels, read from outputs/community_labels.csv (written by
src/label_communities.py). Figure scripts import HN/MN from here instead of hard-coding."""
import os
from paths import WORK
import pandas as pd

_L = pd.read_csv(os.path.join(WORK, "community_labels.csv"))


def labels(sex, wrap=False):
    d = _L[_L.network == sex]
    out = {}
    for _, r in d.iterrows():
        s = r["short"]
        if wrap and " " in s and len(s) > 11:
            s = s.replace(" ", "\n", 1)
        out[int(r.community)] = s
    return out


HN = labels("herm")
MN = labels("male")
# block order used in Figs. 2 and 3: head modules, then locomotion, then sex-specific, then small
ORDER_H = [2, 1, 0, 3, 4]
ORDER_M = [0, 3, 1, 4, 5, 2]
