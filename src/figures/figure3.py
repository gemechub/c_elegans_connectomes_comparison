import os
from paths import WORK, FIGDIR
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from connectomes import load, memb

FIG = FIGDIR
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


from labels import HN, MN, ORDER_H, ORDER_M


def transfer(sex, nm=15):
    d = load(sex)
    names = np.array(d.index)
    A = d.values.astype(float)
    lab = np.array([memb(sex)[n] for n in names])
    comms = sorted(set(lab))
    wA, VA = np.linalg.eig(A)
    i = np.argsort(np.abs(wA))[::-1]
    mag = np.abs(wA[i])
    VA = VA[:, i]
    wT, VT = np.linalg.eig(A.T)
    j = np.argsort(np.abs(wT))[::-1]
    VT = VT[:, j]
    T = np.zeros((len(comms), len(comms)))
    for m in range(nm):
        p = np.abs(VA[:, m]) ** 2
        p /= p.sum()
        q = np.abs(VT[:, m]) ** 2
        q /= q.sum()
        dm = np.array([p[lab == c].sum() for c in comms])
        am = np.array([q[lab == c].sum() for c in comms])
        T += mag[m] ** 2 * np.outer(dm, am)
    return T / T.sum(), comms


SEQ = LinearSegmentedColormap.from_list(
    "s", ["#ffffff", "#e6eef2", "#9dbccd", "#4a7f9c", "#123c52"]
)
fig = plt.figure(figsize=(7.4, 6.0))
gs = fig.add_gridspec(2, 2, hspace=0.80, wspace=0.45, height_ratios=[1.3, 1])
# ---- a,b : transfer matrices ----
for col, (sex, NM, c, ttl, order) in enumerate(
    [("herm", HN, H, "Hermaphrodite", ORDER_H), ("male", MN, M, "Male", ORDER_M)]
):
    ax = fig.add_subplot(gs[0, col])
    T, comms = transfer(sex)
    keep = [comms.index(cc) for cc in order]
    T2 = T[np.ix_(keep, keep)]
    lb = [NM[comms[i]] for i in keep]
    pd.DataFrame(100 * T2, index=lb, columns=lb).to_csv(
        os.path.join(WORK, f"transfer_{sex}.csv")
    )
    im = ax.imshow(100 * T2, cmap=SEQ, vmin=0, vmax=50)
    for i in range(len(keep)):
        for j in range(len(keep)):
            v = 100 * T2[i, j]
            if v >= 1.5:
                ax.text(
                    j,
                    i,
                    "%.0f" % v,
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if v > 25 else INK,
                )
    ax.set_xticks(range(len(keep)))
    ax.set_xticklabels(lb, rotation=45, ha="right", fontsize=5.8)
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels(lb, fontsize=5.8)
    ax.set_xlabel("Module where activity appears", fontsize=6.8)
    if col == 0:
        ax.set_ylabel("Module that drives it", fontsize=6.8)
    sc = np.trace(T) * 100
    ax.set_title(
        "%s   %s" % ("ab"[col], ttl),
        loc="left",
        fontsize=7.5,
        pad=6,
        color=INK,
        fontweight="bold",
    )
    for s in ax.spines.values():
        s.set_color(GRID)
# colourbar in its own axes: attaching it to both panels steals space from the
# left of their union and pushes a and b off the centre of their gridspec cells
fig.canvas.draw()
_p = fig.axes[1].get_position()
cax = fig.add_axes([0.912, _p.y0, 0.012, _p.height])
cb = fig.colorbar(im, cax=cax)
cb.set_label("% of dynamical power", fontsize=6.5)
cb.ax.tick_params(labelsize=6)
# ---- c: self-contained vs null ----
ax = fig.add_subplot(gs[1, 0])
_R = np.random.RandomState(7)


def selfc_null(sex, nm=15, nperm=2000, r=_R):
    d = load(sex)
    A = d.values.astype(float)
    lab = np.array([memb(sex)[n] for n in d.index])
    comms = sorted(set(lab))
    wA, VA = np.linalg.eig(A)
    i = np.argsort(np.abs(wA))[::-1]
    mag = np.abs(wA[i])
    VA = VA[:, i]
    wT, VT = np.linalg.eig(A.T)
    j = np.argsort(np.abs(wT))[::-1]
    VT = VT[:, j]
    P = [np.abs(VA[:, m]) ** 2 / np.sum(np.abs(VA[:, m]) ** 2) for m in range(nm)]
    Q = [np.abs(VT[:, m]) ** 2 / np.sum(np.abs(VT[:, m]) ** 2) for m in range(nm)]
    W = mag[:nm] ** 2

    def f(l):
        return (
            sum(
                W[m]
                * float(
                    np.array([P[m][l == c].sum() for c in comms])
                    @ np.array([Q[m][l == c].sum() for c in comms])
                )
                for m in range(nm)
            )
            / W.sum()
        )

    obs = f(lab)
    null = np.array([f(r.permutation(lab)) for _ in range(nperm)])
    return obs, null


rng = np.random.RandomState(0)
NULL = {s: selfc_null(s) for s in ["herm", "male"]}
for x, (sex, c, l) in enumerate([("herm", H, "Hermaphrodite"), ("male", M, "Male")]):
    obs, null = NULL[sex]
    mu, sd = null.mean(), null.std()
    pd.DataFrame({"permuted_share": null}).to_csv(
        os.path.join(WORK, f"label_permutation_{sex}.csv"), index=False
    )
    print(
        l,
        "self-contained %.3f null %.3f +/- %.3f z=%+.1f"
        % (obs, mu, sd, (obs - mu) / sd),
    )
    y = rng.choice(null, 600, replace=False)
    ax.scatter(
        np.full(600, x) + rng.normal(0, 0.055, 600),
        y,
        s=1.6,
        color=GRID,
        lw=0,
        zorder=1,
    )
    ax.plot([x - 0.22, x + 0.22], [mu, mu], color=MUTED, lw=1.0, zorder=2)
    ax.scatter([x], [obs], s=48, color=c, marker="D", zorder=5, lw=0)
    ax.annotate(
        "z = %+.1f" % ((obs - mu) / sd),
        (x, obs),
        (x + 0.16, obs - 0.012),
        fontsize=6.5,
        color=c,
    )
ax.set_xticks([0, 1])
ax.set_xticklabels(["Hermaphrodite", "Male"], fontsize=6.5)
ax.set_ylabel("Self-contained share")
ax.set_xlim(-0.5, 1.6)
ax.set_title(
    "c   Self-contained share vs label-permutation null",
    loc="left",
    pad=9,
    fontsize=7.5,
    fontweight="bold",
)
clean(ax)
# ---- e: concentration, both conventions ----
ax = fig.add_subplot(gs[1, 1])
B = pd.read_csv(os.path.join(WORK, "dynamical_allocation.csv"))
wts = ["raw", "binary", "rank", "log1p"]
xx = np.arange(4)
wd = 0.19
for k, (conv, hatch) in enumerate([("drive (A)", ""), ("co-activity (A^T)", "///")]):
    for s, c in [("herm", H), ("male", M)]:
        v = [
            B[
                (B.sex == s) & (B.convention == conv) & (B.weights == w)
            ].concentration.iloc[0]
            for w in wts
        ]
        off = (k * 2 + (0 if s == "herm" else 1)) * wd - 1.5 * wd
        ax.bar(xx + off, v, width=wd, color=c, hatch=hatch, edgecolor="white", lw=0.4)
ax.set_xticks(xx)
ax.set_xticklabels(wts, fontsize=6)
ax.set_ylabel("Concentration of dynamical allocation")
ax.set_title(
    "d   Concentration, drive and co-activity",
    loc="left",
    pad=9,
    fontsize=7.5,
    fontweight="bold",
)
from matplotlib.patches import Patch

ax.legend(
    handles=[
        Patch(facecolor=H, label="hermaphrodite"),
        Patch(facecolor=M, label="male"),
        Patch(facecolor="white", edgecolor=MUTED, label="drive"),
        Patch(facecolor="white", edgecolor=MUTED, hatch="///", label="co-activity"),
    ],
    frameon=False,
    fontsize=5.6,
    loc="upper right",
    ncol=2,
)
ax.set_xlabel("Weight transformation", fontsize=6.8)
clean(ax)
fig.savefig(os.path.join(FIG, "figure_3.png"), bbox_inches="tight", facecolor="white")
print("wrote figure_3.png")
