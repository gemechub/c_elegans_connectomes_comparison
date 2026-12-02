import os
from paths import WORK
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import normalized_mutual_info_score as nmi

FIG = os.path.join(WORK, "panels")
OUT = os.path.join(WORK, "fig4")
HERM, MALE = "#0072B2", "#D55E00"
RO, AO = "#7d5ba6", "#3d8a5f"
INK, MUTED, GRID = "#1a1a1a", "#5b6672", "#d8dcda"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.labelcolor": INK,
        "figure.dpi": 300,
    }
)


def clean(a):
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
    a.tick_params(labelsize=6.5)


SH = pd.read_csv(os.path.join(OUT, "SH.csv"), index_col=0)
shared = list(SH.index)
L = {}
for k in ["SH", "RO", "AO_free", "FM"]:
    lab = np.load(os.path.join(OUT, "lab_%s_weighted.npy" % k))
    names = list(pd.read_csv(os.path.join(OUT, k + ".csv"), index_col=0).index)
    idx = [names.index(n) for n in shared]
    L[k] = np.asarray(lab)[idx]


def comem(a, b):
    A = a[:, None] == a[None, :]
    B = b[:, None] == b[None, :]
    iu = np.triu_indices(len(a), 1)
    return float((A[iu] == B[iu]).mean())


routes = [
    ("Rewire-\nOnly", "RO", RO),
    ("Add-\nOnly", "AO_free", AO),
    ("complete\nmale", "FM", MALE),
]
fig, ax = plt.subplots(2, 1, figsize=(2.6, 4.0))
fig.subplots_adjust(hspace=0.62)
a = ax[0]
vals = [100 * (1 - comem(L["SH"], L[k])) for _, k, _ in routes]
a.bar(range(3), vals, color=[c for _, _, c in routes], width=0.6)
for i, v in enumerate(vals):
    a.text(i, v + 0.6, "%.1f%%" % v, ha="center", fontsize=6.5)
a.set_xticks(range(3))
a.set_xticklabels([r[0] for r in routes], fontsize=6)
a.set_ylabel("% of shared-neuron pairs that\nchange co-membership")
a.set_ylim(0, max(vals) * 1.22)
a.set_title(
    "d   Co-membership changed", loc="left", pad=9, fontsize=7.5, fontweight="bold"
)
clean(a)
b = ax[1]
nv = [nmi(L["SH"], L[k]) for _, k, _ in routes]
b.bar(range(3), nv, color=[c for _, _, c in routes], width=0.6)
for i, v in enumerate(nv):
    b.text(i, v + 0.012, "%.2f" % v, ha="center", fontsize=6.5)
b.set_xticks(range(3))
b.set_xticklabels([r[0] for r in routes], fontsize=6)
b.set_ylabel("Partition similarity to the\nhermaphrodite (NMI)")
b.set_ylim(0, 1)
b.set_title(
    "e   Partition similarity (NMI)", loc="left", pad=9, fontsize=7.5, fontweight="bold"
)
clean(b)

fig.savefig(os.path.join(FIG, "p_de.png"), bbox_inches="tight", facecolor="white")
print("changed %:", [round(v, 2) for v in vals])
print("NMI:", [round(v, 3) for v in nv])
