import os
from paths import WORK, RESULTS
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(WORK, "panels")
HERM, MALE = "#0072B2", "#D55E00"
INK, MUTED, GRID = "#1a1a1a", "#5b6672", "#d8dcda"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.linewidth": 0.6,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.labelcolor": INK,
        "figure.dpi": 300,
    }
)
R = pd.read_csv(os.path.join(RESULTS, "phase1_full/phase1_roles.csv"))
H = R[R.network == "Hermaphrodite"]
M = R[R.network == "Male"]
fig, ax = plt.subplots(
    1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1.25]}
)
# (i) participation distributions
bins = np.linspace(0, 1, 26)
for d, c, l in [(H, HERM, "Hermaphrodite"), (M, MALE, "Male")]:
    ax[0].hist(d.P, bins=bins, density=True, histtype="step", lw=1.6, color=c, label=l)
for d, c in [(H, HERM), (M, MALE)]:
    ax[0].axvline(d.P.mean(), color=c, lw=0.8, ls=(0, (3, 2)))
ax[0].annotate(
    "mean 0.317",
    (0.317, 0),
    (0.44, 5.2),
    color=HERM,
    fontsize=6,
    arrowprops=dict(arrowstyle="-", color=HERM, lw=0.5, shrinkB=0),
)
ax[0].annotate(
    "mean 0.245",
    (0.245, 0),
    (0.44, 4.3),
    color=MALE,
    fontsize=6,
    arrowprops=dict(arrowstyle="-", color=MALE, lw=0.5, shrinkB=0),
)
ax[0].set_xlabel("Participation coefficient  $P$")
ax[0].set_ylabel("Density")
ax[0].set_title("f   Participation", fontsize=8, loc="left", pad=9, fontweight="bold")
ax[0].legend(
    frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(1.02, 1.02)
)
# (ii) z-P plane with role regions
for d, c, l in [(H, HERM, "Hermaphrodite"), (M, MALE, "Male")]:
    ax[1].scatter(d.P, d.z, s=7, facecolor="none", edgecolor=c, lw=0.6, label=l)
ax[1].axhline(2.5, color=MUTED, lw=0.7, ls=(0, (4, 3)))
ax[1].axvline(0.30, color=GRID, lw=0.7)
ax[1].axvline(0.75, color=GRID, lw=0.7)
ax[1].text(0.02, 6.6, "provincial\nhub", fontsize=6, color=MUTED)
ax[1].text(0.42, 6.6, "connector hub", fontsize=6, color=MUTED)
ax[1].text(0.55, 2.05, "non-hub", fontsize=6, color=MUTED)
for n, (hx, hy), (mx, my) in [
    ("RIAL", (0.50, 4.2), (0.13, 5.7)),
    ("RIAR", (0.50, 3.5), (0.13, 6.4)),
]:
    for d, c, (tx, ty) in [(H, HERM, (hx, hy)), (M, MALE, (mx, my))]:
        r = d[d.neuron == n]
        if len(r):
            ax[1].annotate(
                n,
                (r.P.iloc[0], r.z.iloc[0]),
                (tx, ty),
                fontsize=6,
                color=c,
                arrowprops=dict(arrowstyle="->", color=c, lw=0.5, shrinkA=0, shrinkB=2),
            )
ax[1].set_xlabel("Participation coefficient  $P$")
ax[1].set_ylabel("Within-module  $z$")
ax[1].set_title(
    "g   Functional cartography", fontsize=8, loc="left", pad=9, fontweight="bold"
)
for a in ax:
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
    a.tick_params(labelsize=7)

fig.tight_layout()
fig.savefig(os.path.join(FIG, "p_fgh.png"), bbox_inches="tight", facecolor="white")
print("Wrote Figure 2 panels f and g")
