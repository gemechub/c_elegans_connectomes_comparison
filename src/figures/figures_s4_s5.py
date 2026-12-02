import os
from paths import WORK, FIGDIR
import json, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(WORK, "fig4")
obs = json.load(open(OUT + "/observed_c.json"))
NR = json.load(open(OUT + "/null_rewire_s0.json"))
NA = json.load(open(OUT + "/null_addition_s0.json"))
AD = json.load(open(OUT + "/addnulls3.json"))
C = {"null": "#b9c4d4", "obs": "#c0392b", "base": "#2c3e50", "alt": "#27ae60"}
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
    }
)

fig, ax = plt.subplots(2, 3, figsize=(9.2, 5.2))
specs = [
    ("selfc", "Self-contained share"),
    ("meanP_shared", "Mean participation (shared)"),
    ("rho", "Spectral radius"),
]
for j, (m, lab) in enumerate(specs):
    a = ax[0, j]
    v = np.array([r["weighted"][m] for r in NR])
    a.hist(v, bins=28, color=C["null"], edgecolor="none")
    a.axvline(obs["SH|weighted"][m], color=C["base"], lw=1.6, ls="--")
    a.axvline(obs["RO|weighted"][m], color=C["obs"], lw=2.0)
    z = (obs["RO|weighted"][m] - v.mean()) / v.std()
    a.set_title("%s\nz = %+.1f" % (lab, z), fontsize=8)
    a.set_yticks([])
    if j == 0:
        a.set_ylabel("Random rewiring\n(500 realisations)", fontsize=8)
for j, (m, lab) in enumerate(specs):
    a = ax[1, j]
    v = np.array([r["weighted"][m] for r in NA])
    a.hist(v, bins=28, color=C["null"], edgecolor="none")
    a.axvline(obs["AO_free|weighted"][m], color=C["obs"], lw=2.0)
    z = (obs["AO_free|weighted"][m] - v.mean()) / v.std()
    a.set_title("z = %+.1f" % z, fontsize=8)
    a.set_yticks([])
    if j == 0:
        a.set_ylabel("Permuted addition targets\n(500 realisations)", fontsize=8)
    a.set_xlabel(lab, fontsize=8)
import matplotlib.lines as mlines

fig.legend(
    handles=[
        mlines.Line2D(
            [], [], color=C["base"], ls="--", label="hermaphrodite shared network"
        ),
        mlines.Line2D([], [], color=C["obs"], label="observed (male / Add-Only)"),
    ],
    loc="lower center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, -0.02),
)
fig.tight_layout(rect=[0, 0.05, 1, 0.95])
fig.savefig(os.path.join(FIGDIR, "figure_s4.png"), dpi=220)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.1))
a = ax[0]
a1 = np.array(AD["A1"])
a3 = np.array(AD["A3"])
a.hist(
    a3,
    bins=30,
    color="#dfe6ee",
    edgecolor="none",
    label="89 ordinary neurons,\nmatched total weight",
)
a.hist(
    a1, bins=30, color="#f6d9c7", edgecolor="none", label="internal wiring randomised"
)
a.axvline(obs["SH|weighted"]["rho"], color=C["base"], ls=":", lw=1.5)
a.axvline(AD["A2"], color=C["alt"], ls="--", lw=1.5)
a.axvline(AD["A0"], color=C["obs"], lw=2.2)
a.set_yticks([])
a.set_xlabel("Spectral radius")
a.legend(fontsize=6.5, frameon=False, loc="upper right")

a.annotate(
    "hermaphrodite\nshared (104.9)",
    xy=(104.9, 0),
    xytext=(101, a.get_ylim()[1] * 0.62),
    fontsize=6.5,
    color=C["base"],
)
a.annotate(
    "internal wiring\nremoved (115.4)",
    xy=(115.4, 0),
    xytext=(112, a.get_ylim()[1] * 0.20),
    fontsize=6.5,
    color=C["alt"],
)
a.annotate(
    "real Add-Only\n(173.2)",
    xy=(173.2, 0),
    xytext=(148, a.get_ylim()[1] * 0.42),
    fontsize=6.5,
    color=C["obs"],
    ha="right",
)
b = ax[1]
lbl = [
    "hermaphrodite\nshared",
    "89 ordinary\nneurons",
    "internal wiring\nremoved",
    "real\nAdd-Only",
    "internal wiring\nrandomised",
]
val = [obs["SH|weighted"]["rho"], a3.mean(), AD["A2"], AD["A0"], a1.mean()]
err = [0, a3.std(), 0, 0, a1.std()]
col = [C["base"], "#95a5a6", C["alt"], C["obs"], "#e67e22"]
b.bar(range(5), val, yerr=err, color=col, capsize=3, width=0.62)
b.set_xticks(range(5))
b.set_xticklabels(lbl, fontsize=6.5)
b.set_ylabel("Spectral radius")
b.axhline(obs["SH|weighted"]["rho"], color=C["base"], ls=":", lw=1)
for i, (v, e) in enumerate(zip(val, err)):
    b.text(i, v + e + 5, "%.0f" % v, ha="center", fontsize=7)
b.set_ylim(0, 215)
fig.tight_layout()
fig.savefig(os.path.join(FIGDIR, "figure_s5.png"), dpi=220)
plt.close(fig)
print("ok")
