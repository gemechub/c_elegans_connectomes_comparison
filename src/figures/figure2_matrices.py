import os
from paths import WORK
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from connectomes import load, memb

FIG = os.path.join(WORK, "panels")
os.makedirs(FIG, exist_ok=True)
HERM, MALE = "#0072B2", "#D55E00"  # validated CVD-safe pair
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
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "figure.dpi": 300,
    }
)
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#f7f8f7", "#c9d6dc", "#7ba3b8", "#356e8c", "#0d3548"]
)
from labels import labels, ORDER_H, ORDER_M

HN = labels("herm", wrap=True)
MN = labels("male", wrap=True)


def sorted_mat(sex, order, NM):
    d = load(sex)
    names = np.array(d.index)
    A = d.values.astype(float)
    lab = np.array([memb(sex)[n] for n in names])
    idx = np.concatenate([np.where(lab == c)[0] for c in order])
    bounds = np.cumsum([(lab == c).sum() for c in order])
    return (
        A[np.ix_(idx, idx)],
        bounds,
        [NM[c] for c in order],
        [(lab == c).sum() for c in order],
    )


fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
fig.subplots_adjust(wspace=0.55)
for ax, (sex, order, NM, col, ttl) in zip(
    axes,
    [
        ("herm", ORDER_H, HN, HERM, "a   Hermaphrodite  (280 neurons, 5 communities)"),
        ("male", ORDER_M, MN, MALE, "b   Male  (358 neurons, 6 communities)"),
    ],
):
    M, b, labs, sz = sorted_mat(sex, order, NM)
    ax.imshow(
        np.where(M > 0, M, np.nan),
        cmap=SEQ,
        norm=LogNorm(vmin=1, vmax=200),
        interpolation="nearest",
        aspect="equal",
    )
    for x in b[:-1]:
        ax.axhline(x - 0.5, color=col, lw=0.7)
        ax.axvline(x - 0.5, color=col, lw=0.7)
    cent = np.concatenate([[0], b])[:-1] + np.array(sz) / 2
    full = [labs[i].replace(chr(10), " ") + " (%d)" % sz[i] for i in range(len(labs))]
    ax.set_xticks(cent)
    ax.set_xticklabels(full, fontsize=5.5, rotation=90)
    ax.set_yticks(cent)
    ax.set_yticklabels(full, fontsize=5.5)
    ax.set_title(ttl, fontsize=8, color=INK, pad=10, loc="left", fontweight="bold")
    ax.set_xlabel("Postsynaptic", fontsize=7)
    if sex == "herm":
        ax.set_ylabel("Presynaptic", fontsize=7)
    for s in ax.spines.values():
        s.set_color(GRID)

sm = plt.cm.ScalarMappable(cmap=SEQ, norm=LogNorm(vmin=1, vmax=200))
cb = fig.colorbar(sm, ax=axes, fraction=0.022, pad=0.06)
cb.set_label("Synaptic weight", fontsize=7)
cb.ax.tick_params(labelsize=6)
fig.savefig(os.path.join(FIG, "p_ab.png"), bbox_inches="tight", facecolor="white")
print("Wrote Figure 2 panels a and b")
