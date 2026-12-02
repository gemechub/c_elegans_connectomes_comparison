import os
from paths import WORK, DATA, FIGDIR
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FIG = FIGDIR
H, M = "#0072B2", "#D55E00"
IND, METH = "#7ba3b8", "#9a6a1f"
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
        "axes.titlesize": 8,
    }
)


def clean(a):
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
    a.tick_params(labelsize=6.5)


from labels import HN

fig = plt.figure(figsize=(7.6, 5.0))
gs = fig.add_gridspec(2, 3, hspace=0.70, wspace=0.62)

# ---- a: weight x variability ----
ax = fig.add_subplot(gs[0, 0])
d7 = pd.read_csv(os.path.join(DATA, "witvliet_7_chemical.csv"), index_col=0).values
d8 = pd.read_csv(os.path.join(DATA, "witvliet_8_chemical.csv"), index_col=0).values
both = (d7 > 0) | (d8 > 0)
w = np.stack([d7[both], d8[both]])
mn = w.mean(0)
rel = np.abs(w[0] - w[1]) / mn
jit = np.random.RandomState(0).normal(0, 0.03, len(mn))
ax.scatter(mn * np.exp(jit), rel, s=2.5, color=H, alpha=0.25, lw=0)
q = pd.cut(stats.rankdata(mn, method="ordinal"), 4, labels=False)
mx = [mn[q == i].mean() for i in range(4)]
my = [rel[q == i].mean() for i in range(4)]
ax.plot(mx, my, "o-", color=INK, ms=3.5, lw=1.2, zorder=5)
ax.set_xscale("log")
ax.set_xlabel("Mean synaptic weight")
ax.set_ylabel("Relative difference")
ax.set_title(
    "a   Variability by connection strength",
    loc="left",
    pad=9,
    fontsize=7,
    fontweight="bold",
)
ax.text(
    0.97,
    0.93,
    r"$\rho$ = -0.72",
    transform=ax.transAxes,
    ha="right",
    fontsize=6.5,
    color=INK,
)
clean(ax)

# ---- b: conservation by quartile ----
ax = fig.add_subplot(gs[0, 1])
cons = [(((w[0] > 0) & (w[1] > 0))[q == i]).mean() for i in range(4)]
ax.bar(
    range(4), [100 * c for c in cons], color=[GRID, "#a9c0cc", "#4e87a3", H], width=0.62
)
for i, c in enumerate(cons):
    ax.text(i, 100 * c + 2.5, "%.1f" % (100 * c), ha="center", fontsize=6, color=INK)
ax.set_xticks(range(4))
ax.set_xticklabels(["Q1\nweakest", "Q2", "Q3", "Q4\nstrongest"], fontsize=6)
ax.set_ylabel("% of connections conserved")
ax.set_ylim(0, 112)
ax.set_title(
    "b   Conservation, two adults", loc="left", pad=9, fontsize=7, fontweight="bold"
)
clean(ax)

# ---- c: motif z-profiles ----
ax = fig.add_subplot(gs[0, 2])
TT = [
    "003",
    "012",
    "102",
    "021D",
    "021U",
    "021C",
    "111D",
    "111U",
    "030T",
    "030C",
    "201",
    "120D",
    "120U",
    "120C",
    "210",
    "300",
]
CONN = [t for t in TT if t not in ("003", "012", "102")]
IDX = [TT.index(t) for t in CONN]
for k, c, l in [("FULL_H", H, "hermaphrodite"), ("FULL_M", M, "male")]:
    o = np.load(os.path.join(WORK, "nulls", "%s_obs.npy" % k))
    Rd = np.load(os.path.join(WORK, "nulls", "%s.npy" % k))[:300]
    z = (o - Rd.mean(0)) / Rd.std(0)
    ax.plot(range(13), z[IDX], "o-", color=c, ms=3, lw=1.1, label=l)
ax.axhline(0, color=GRID, lw=0.6)
ax.set_xticks(range(13))
ax.set_xticklabels(CONN, rotation=90, fontsize=5)
ax.set_ylabel("Triad z-score vs null")
ax.set_xlabel("Triad type (Fig. S2)", fontsize=6.5)
ax.legend(frameon=False, fontsize=6, loc="upper left")
ax.set_title(
    "c   Local motif profile", loc="left", pad=9, fontsize=7, fontweight="bold"
)
clean(ax)

# ---- d: synaptic weight ratio by community ----
ax = fig.add_subplot(gs[1, 0])
order = [2, 1, 0, 3, 4]
lbl = [HN[c] for c in order]
from connectomes import load, memb

_h = load("herm")
_m = load("male")
_mh = memb("herm")
_sh = [n for n in _h.index if n in _m.index]
_H = _h.loc[_sh, _sh].values
_M = _m.loc[_sh, _sh].values
_lab = np.array([_mh[n] for n in _sh])


def _ratio(c):
    i = _lab == c
    return (_M[i, :].sum() + _M[:, i].sum()) / (_H[i, :].sum() + _H[:, i].sum())


ratio = [_ratio(c) for c in order]
overall = _M.sum() / _H.sum()
ax.axhline(1.0, color=GRID, lw=0.8, ls=(0, (3, 2)))
ax.bar(range(5), ratio, color=MUTED, width=0.6)
ax.set_xticks(range(5))
ax.set_xticklabels(lbl, fontsize=5.5, rotation=45, ha="right")
ax.set_ylim(0, 1.3)
ax.set_ylabel("Male / herm. synaptic weight", fontsize=6.5)
ax.text(
    0.03,
    0.92,
    "all shared neurons: %.2f" % overall,
    transform=ax.transAxes,
    fontsize=6.5,
    color=INK,
)
ax.set_title(
    "d   Weight ratio by community", loc="left", pad=9, fontsize=7, fontweight="bold"
)
clean(ax)

# ---- e: edge-weight correlation at the three levels ----
ax = fig.add_subplot(gs[1, 1])
R = pd.read_csv(os.path.join(WORK, "edge_weight_correlations.csv"), index_col=0)
vals = [
    R.loc["W7", "W8"],
    np.mean([R.loc["W7", "CookH"], R.loc["W8", "CookH"]]),
    R.loc["CookH", "CookM"],
]
ax.bar(range(3), vals, color=[IND, METH, M], width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.015, "%.3f" % v, ha="center", fontsize=6.5, color=INK)
ax.set_xticks(range(3))
ax.set_xticklabels(
    ["between\nindividuals", "between\npipelines", "between\nsexes"], fontsize=6
)
ax.set_ylabel(r"Edge-weight Spearman $\rho$")
ax.set_ylim(0, 0.63)
ax.set_title(
    "e   Edge-weight correlation", loc="left", pad=9, fontsize=7, fontweight="bold"
)
clean(ax)

# ---- f: descriptor ordination ----
ax = fig.add_subplot(gs[1, 2])
D = pd.read_csv(os.path.join(WORK, "ordination_descriptors.csv"), index_col=0)
Y = PCA(3).fit(StandardScaler().fit_transform(D.values))
Z = Y.transform(StandardScaler().fit_transform(D.values))
lab = list(D.index)
for i, n in enumerate(lab):
    if n == "CookM":
        ax.scatter(Z[i, 0], Z[i, 1], s=42, color=M, marker="D", zorder=5, lw=0)
    elif n == "CookH":
        ax.scatter(Z[i, 0], Z[i, 1], s=42, color=H, marker="s", zorder=5, lw=0)
    else:
        ax.scatter(Z[i, 0], Z[i, 1], s=20, facecolor="none", edgecolor=H, lw=0.9)
o = [i for i, n in enumerate(lab) if n.startswith("W")]
ax.plot(Z[o, 0], Z[o, 1], color=H, lw=0.5, alpha=0.4, zorder=1)
ax.annotate(
    "Cook male",
    (Z[lab.index("CookM"), 0], Z[lab.index("CookM"), 1]),
    (Z[lab.index("CookM"), 0] + 0.6, Z[lab.index("CookM"), 1] - 0.2),
    fontsize=6,
    color=M,
)
ax.annotate(
    "Witvliet L1",
    (Z[0, 0], Z[0, 1]),
    (Z[0, 0] - 0.9, Z[0, 1] - 1.5),
    fontsize=6,
    color=MUTED,
)
ax.annotate(
    "Witvliet\nadults",
    (Z[lab.index("W8"), 0], Z[lab.index("W8"), 1]),
    (Z[lab.index("W8"), 0] + 0.4, Z[lab.index("W8"), 1] + 1.0),
    fontsize=6,
    color=MUTED,
)
ax.annotate(
    "Cook herm.",
    (Z[lab.index("CookH"), 0], Z[lab.index("CookH"), 1]),
    (Z[lab.index("CookH"), 0] - 1.2, Z[lab.index("CookH"), 1] - 1.3),
    fontsize=6,
    color=H,
)
ax.set_xlabel("PC1  (58.8%)")
ax.set_ylabel("PC2  (24.3%)")
ax.set_xlim(Z[:, 0].min() - 1.2, Z[:, 0].max() + 1.6)
ax.set_ylim(Z[:, 1].min() - 1.6, Z[:, 1].max() + 1.2)
ax.set_title(
    "f   Descriptor space, 10 reconstructions",
    loc="left",
    pad=9,
    fontsize=7,
    fontweight="bold",
)
clean(ax)

fig.savefig(os.path.join(FIG, "figure_1.png"), bbox_inches="tight", facecolor="white")
print("wrote figure_1.png")
