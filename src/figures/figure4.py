import os, json
from paths import WORK, DATA, FIGDIR
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = FIGDIR
OUT = os.path.join(WORK, "fig4")
H, M = "#0072B2", "#D55E00"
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


obs = json.load(open(OUT + "/observed_c.json"))
NR = json.load(open(OUT + "/null_rewire_s0.json"))
NA = json.load(open(OUT + "/null_addition_s0.json"))
AD = json.load(open(OUT + "/addnulls3.json"))
S = pd.read_csv(OUT + "/fig4_selfc.csv")


def g(c, w):
    return S[(S.cond == c) & (S.weights == w)].selfc.iloc[0]


fig = plt.figure(figsize=(7.4, 6.4))
gs = fig.add_gridspec(2, 3, hspace=0.66, wspace=0.46)

# b
ax = fig.add_subplot(gs[0, 1])
for w, ls in [("weighted", "-"), ("binary", "--")]:
    ax.plot(
        [0, 1, 2],
        [g("SH", w), g("RO", w), g("FM", w)],
        ls,
        color=RO,
        marker="o",
        ms=4,
        lw=1.2,
    )
    ax.plot(
        [0, 1, 2],
        [g("SH", w), g("AO_free", w), g("FM", w)],
        ls,
        color=AO,
        marker="s",
        ms=4,
        lw=1.2,
    )
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["shared\nherm.", "single\nroute", "full\nmale"], fontsize=6)
ax.set_ylabel("Self-contained share")
from matplotlib.lines import Line2D

ax.legend(
    handles=[
        Line2D([], [], color=RO, marker="o", ms=3, lw=1.2, label="Rewire-Only"),
        Line2D([], [], color=AO, marker="s", ms=3, lw=1.2, label="Add-Only"),
        Line2D([], [], color=MUTED, lw=1.2, label="weighted"),
        Line2D([], [], color=MUTED, lw=1.2, ls="--", label="binarised"),
    ],
    frameon=False,
    fontsize=5.6,
    loc="upper left",
)
ax.set_title(
    "b   Self-contained share by route",
    loc="left",
    pad=9,
    fontsize=7.5,
    fontweight="bold",
)
clean(ax)

# c  rewiring null, n=500
ax = fig.add_subplot(gs[0, 2])
mets = [
    (
        "selfc",
        "self-contained",
        obs["RO|weighted"]["selfc"],
        obs["SH|weighted"]["selfc"],
    ),
    (
        "meanP_shared",
        "participation",
        obs["RO|weighted"]["meanP_shared"],
        obs["SH|weighted"]["meanP_shared"],
    ),
]
rng = np.random.RandomState(1)
for i, (k, lab, ob, start) in enumerate(mets):
    v = np.array([x["weighted"][k] for x in NR])
    ax.scatter(
        np.full(len(v), i) + rng.normal(0, 0.055, len(v)), v, s=1.4, color=GRID, lw=0
    )
    ax.plot([i - 0.2, i + 0.2], [v.mean(), v.mean()], color=MUTED, lw=1)
    ax.scatter([i], [ob], s=45, color=M, marker="D", zorder=5, lw=0)
    ax.scatter([i], [start], s=30, color=H, marker="o", zorder=5, lw=0)
    ax.annotate(
        "z=%+.1f" % ((ob - v.mean()) / v.std()),
        (i, ob),
        (i + 0.12, ob),
        fontsize=6.3,
        color=M,
    )
ax.set_xticks([0, 1])
ax.set_xticklabels(["self-\ncontained", "partici-\npation"], fontsize=6)
ax.set_xlim(-0.4, 1.6)
ax.set_ylabel("Value")
ax.legend(
    handles=[
        Line2D([], [], color=H, marker="o", ms=4, lw=0, label="hermaphrodite shared"),
        Line2D([], [], color=M, marker="D", ms=4, lw=0, label="Rewire-Only"),
        Line2D(
            [], [], color=GRID, marker=".", ms=4, lw=0, label="random rewiring (500)"
        ),
    ],
    frameon=False,
    fontsize=5.4,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.22),
    ncol=1,
)
ax.set_title(
    "c   Observed vs random rewiring",
    loc="left",
    pad=9,
    fontsize=7.5,
    fontweight="bold",
)
clean(ax)

# d  addition targeting null, n=500
ax = fig.add_subplot(gs[1, 0])
v = np.array([x["weighted"]["rho"] for x in NA])
ax.hist(v, bins=32, color=GRID, edgecolor="white", lw=0.3)
o = obs["AO_free|weighted"]["rho"]
ax.axvline(o, color=M, lw=1.6)
ax.annotate(
    "real targets\nz = %+.1f" % ((o - v.mean()) / v.std()),
    (o, ax.get_ylim()[1] * 0.55),
    (o + 2.6, ax.get_ylim()[1] * 0.82),
    fontsize=6.3,
    color=M,
    arrowprops=dict(arrowstyle="->", color=M, lw=0.6),
)
ax.set_xlabel("Spectral radius")
ax.set_ylabel("Random-target realisations")
ax.set_title(
    "d   Addition targeting null", loc="left", pad=9, fontsize=7.5, fontweight="bold"
)
clean(ax)

# e  z side by side, n=500
ax = fig.add_subplot(gs[1, 1])


def z(nl, key, okey):
    v = np.array([x["weighted"][key] for x in nl])
    return (obs[okey + "|weighted"][key] - v.mean()) / v.std()


labs = ["self-\ncontained", "partici-\npation", "spectral\nradius"]
rz = [z(NR, "selfc", "RO"), z(NR, "meanP_shared", "RO"), z(NR, "rho", "RO")]
az = [
    z(NA, "selfc", "AO_free"),
    z(NA, "meanP_shared", "AO_free"),
    z(NA, "rho", "AO_free"),
]
x = np.arange(3)
wd = 0.34
ax.bar(x - wd / 2, rz, width=wd, color=RO, label="rewiring")
ax.bar(x + wd / 2, az, width=wd, color=AO, label="addition (targeting)")
ax.axhline(0, color=MUTED, lw=0.7)
ax.set_xticks(x)
ax.set_xticklabels(labs, fontsize=6)
ax.set_ylabel("z vs matched null (n = 500)")
ax.legend(frameon=False, fontsize=5.8, loc="lower left")
ax.set_title(
    "e   z vs matched nulls", loc="left", pad=9, fontsize=7.5, fontweight="bold"
)
clean(ax)

# a  capacity
ax = fig.add_subplot(gs[0, 0])


def ws(f):
    A = pd.read_csv(f, index_col=0).values.astype(float)
    return A.sum(), (A > 0).sum()


wt = []
ed = []
for f in [
    OUT + "/SH_chem.csv",
    OUT + "/RO_chem.csv",
    OUT + "/AO_free_chem.csv",
    os.path.join(DATA, "full_cook_male_chem.csv"),
]:
    a, b = ws(f)
    wt.append(a)
    ed.append(b)
nm = ["shared\nherm.", "rewire-\nonly", "add-\nonly", "full\nmale"]
ax.bar(
    np.arange(4) - 0.19,
    np.array(wt) / 1000,
    width=0.36,
    color=MUTED,
    label="synaptic weight",
)
ax.bar(
    np.arange(4) + 0.19,
    np.array(ed) / 1000,
    width=0.36,
    color=GRID,
    label="connections",
)
ax.set_xticks(range(4))
ax.set_xticklabels(nm, fontsize=6)
ax.legend(frameon=False, fontsize=6)
ax.set_ylabel("Count (thousands)")
ax.set_ylim(0, 47)
ax.set_title(
    "a   Weight and connections", loc="left", pad=9, fontsize=7.5, fontweight="bold"
)
clean(ax)
print("weights", wt, "edges", ed)

# f  what the added subgraph needs
ax = fig.add_subplot(gs[1, 2])
a1 = np.array(AD["A1"])
a3 = np.array(AD["A3"])
base = obs["SH|weighted"]["rho"]
lbl = [
    "herm. shared",
    "89 ordinary neurons",
    "internal wiring removed",
    "real Add-Only",
    "internal wiring randomised",
]
val = [base, a3.mean(), AD["A2"], AD["A0"], a1.mean()]
err = [0, a3.std(), 0, 0, a1.std()]
col = [H, GRID, AO, M, "#e8a33d"]
ax.bar(range(5), val, yerr=err, color=col, capsize=2, width=0.66, error_kw=dict(lw=0.7))
ax.set_xticks(range(5))
ax.set_xticklabels(lbl, fontsize=5.6, rotation=38, ha="right", rotation_mode="anchor")
ax.axhline(base, color=H, ls=":", lw=0.8)
ax.set_ylabel("Spectral radius")
ax.set_ylim(0, 215)
for i, (v_, e_) in enumerate(zip(val, err)):
    ax.text(i, v_ + e_ + 5, "%.0f" % v_, ha="center", fontsize=5.8)
ax.annotate(
    "z = %+.1f" % ((AD["A0"] - a3.mean()) / a3.std()),
    (1, a3.mean() + a3.std() + 22),
    fontsize=6,
    color=M,
    ha="center",
)
ax.set_title(
    "f   Added-subgraph nulls", loc="left", pad=9, fontsize=7.5, fontweight="bold"
)
clean(ax)

fig.savefig(os.path.join(FIG, "figure_4.png"), bbox_inches="tight", facecolor="white")
print("wrote figure_4.png")
