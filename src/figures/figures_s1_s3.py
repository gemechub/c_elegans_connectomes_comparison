"""Supplementary Figures S1 (Witvliet developmental series), S2 (triad types) and
S3 (hierarchical flow level by functional class)."""
import os
from paths import WORK, FIGDIR
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from scipy import stats

H, M = "#0072B2", "#D55E00"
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


# ---------------- S1: Witvliet series ----------------
S = pd.read_csv(os.path.join(WORK, "developmental_series.csv"))
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
for ax, col, lab, letter in zip(
    axes,
    ["Q", "meanP", "selfc"],
    ["Modularity", "Mean participation", "Self-contained share"],
    "abc",
):
    ax.plot(S.weight, S[col], "o-", color=H, ms=4, lw=1.0)
    for _, r in S.iterrows():
        if r.ds in (7, 8):
            ax.annotate(
                "adult %d" % r.ds,
                (r.weight, r[col]),
                (4, 4),
                textcoords="offset points",
                fontsize=5.5,
                color=INK,
            )
        elif r.ds == 1:
            ax.annotate(
                "L1",
                (r.weight, r[col]),
                (4, -8),
                textcoords="offset points",
                fontsize=5.5,
                color=MUTED,
            )
    rr, p = stats.pearsonr(S.weight, S[col])
    ax.text(
        0.03,
        0.05,
        "r = %+.2f, p = %.3f" % (rr, p),
        transform=ax.transAxes,
        fontsize=6,
        color=MUTED,
    )
    ax.set_xlabel("Total synaptic weight (maturation proxy)", fontsize=6.5)
    ax.set_ylabel(lab)
    ax.set_title(
        "%s   %s" % (letter, lab), loc="left", pad=8, fontsize=7.5, fontweight="bold"
    )
    clean(ax)
fig.tight_layout(w_pad=1.6)
fig.savefig(
    os.path.join(FIGDIR, "figure_s1.png"), bbox_inches="tight", facecolor="white"
)
print("wrote figure_s1.png")

# ---------------- S2: triad types ----------------
TRIADS = [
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
fig, axes = plt.subplots(2, 8, figsize=(7.4, 2.2))
pos = {"a": (0, 1), "b": (-0.9, -0.6), "c": (0.9, -0.6)}
for ax, name in zip(axes.ravel(), TRIADS):
    G = nx.triad_graph(name)
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=55, node_color="white", edgecolors=INK, linewidths=0.8
    )
    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=6,
        width=0.9,
        edge_color=INK,
        node_size=55,
        connectionstyle="arc3,rad=0.15",
    )
    ax.set_title(
        name,
        fontsize=7,
        pad=2,
        color=INK if name not in ("003", "012", "102") else MUTED,
    )
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.3, 1.6)
    ax.axis("off")
fig.suptitle(
    "Directed triad census codes (grey: disconnected types excluded from profile correlations)",
    fontsize=7,
    y=1.02,
)
fig.savefig(
    os.path.join(FIGDIR, "figure_s2.png"), bbox_inches="tight", facecolor="white"
)
print("wrote figure_s2.png")

# ---------------- S3: flow level by class ----------------
flow = pd.read_csv(os.path.join(WORK, "flow_by_class.csv"))
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for sex, color, name in (("herm", H, "hermaphrodite"), ("male", M, "male")):
    points = flow.loc[flow["sex"] == sex]
    ax.errorbar(
        range(4),
        points["mean_flow"],
        yerr=points["sem_flow"],
        fmt="o-",
        color=color,
        ms=4,
        lw=1.1,
        capsize=2,
        label=name,
    )
ax.set_xticks(range(4))
ax.set_xticklabels(
    ["sensory", "inter-\nneuron", "motor-\nneuron", "muscle /\nend organ"], fontsize=6.5
)
ax.set_ylabel("Hierarchical flow level")
ax.legend(frameon=False, fontsize=6.5, loc="upper left")
clean(ax)
fig.savefig(
    os.path.join(FIGDIR, "figure_s3.png"), bbox_inches="tight", facecolor="white"
)
print("wrote figure_s3.png")
