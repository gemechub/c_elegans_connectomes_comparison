import os
from paths import WORK
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.patches as mpatches
from connectomes import load, memb

FIG = os.path.join(WORK, "panels")
HERM, MALE = "#0072B2", "#D55E00"
INK, MUTED = "#1a1a1a", "#5b6672"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK})
from labels import HN, MN

ORDER_H = [2, 1, 0, 3, 4]
ORDER_M = [0, 3, 4, 5, 1, 2]
mh = memb("herm")
mm = memb("male")
shared = [n for n in load("herm").index if n in mm]
df = pd.DataFrame(
    {"n": shared, "h": [mh[n] for n in shared], "m": [mm[n] for n in shared]}
)
print("shared", len(df))
CT = pd.crosstab(df.h, df.m)
COL = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#9d755d", "#72b7b2"]
fig, ax = plt.subplots(figsize=(4.7, 3.5))
gap = 6.0
hs = [int((df.h == c).sum()) for c in ORDER_H]
ms = [int((df.m == c).sum()) for c in ORDER_M]


def tops(sizes):
    tot = sum(sizes) + gap * (len(sizes) - 1)
    y = 0
    out = []
    for s in sizes:
        out.append((y, y + s))
        y += s + gap
    return out, tot


hp, tH = tops(hs)
mp, tM = tops(ms)
off = (max(tH, tM) - tH) / 2
hp = [(a + off, b + off) for a, b in hp]
off = (max(tH, tM) - tM) / 2
mp = [(a + off, b + off) for a, b in mp]
X0, X1 = 0.0, 1.0
for i, c in enumerate(ORDER_H):
    ax.add_patch(
        mpatches.Rectangle(
            (X0 - 0.035, hp[i][0]), 0.035, hp[i][1] - hp[i][0], color=HERM, lw=0
        )
    )
    ax.text(
        X0 - 0.05,
        (hp[i][0] + hp[i][1]) / 2,
        "%s  (%d)" % (HN[c], hs[i]),
        ha="right",
        va="center",
        fontsize=6.1,
    )
for j, c in enumerate(ORDER_M):
    ax.add_patch(
        mpatches.Rectangle((X1, mp[j][0]), 0.035, mp[j][1] - mp[j][0], color=MALE, lw=0)
    )
    ax.text(
        X1 + 0.05,
        (mp[j][0] + mp[j][1]) / 2,
        "%s  (%d)" % (MN[c], ms[j]),
        ha="left",
        va="center",
        fontsize=6.1,
    )
cy = [a for a, b in hp]
cyM = [a for a, b in mp]
for i, ch in enumerate(ORDER_H):
    for j, cm in enumerate(ORDER_M):
        v = int(CT.loc[ch, cm]) if (ch in CT.index and cm in CT.columns) else 0
        if v == 0:
            continue
        y0, y1 = cy[i], cy[i] + v
        z0, z1 = cyM[j], cyM[j] + v
        cy[i] += v
        cyM[j] += v
        verts = [
            (X0, y0),
            (0.45, y0),
            (0.55, z0),
            (X1, z0),
            (X1, z1),
            (0.55, z1),
            (0.45, y1),
            (X0, y1),
            (X0, y0),
        ]
        codes = [
            Path.MOVETO,
            Path.CURVE4,
            Path.CURVE4,
            Path.CURVE4,
            Path.LINETO,
            Path.CURVE4,
            Path.CURVE4,
            Path.CURVE4,
            Path.CLOSEPOLY,
        ]
        ax.add_patch(
            mpatches.PathPatch(
                Path(verts, codes),
                facecolor=COL[i % len(COL)],
                alpha=0.55 if v >= 5 else 0.3,
                lw=0,
            )
        )
        if v >= 15:
            ax.text(
                0.5,
                (y0 + y1 + z0 + z1) / 4,
                str(v),
                ha="center",
                va="center",
                fontsize=5.6,
                color="#222",
            )
ax.set_xlim(-0.62, 1.62)
ax.set_ylim(max(tH, tM) + 2, -2)
ax.axis("off")
ax.set_title(
    "c   Community membership of the 269 shared neurons",
    loc="left",
    fontsize=8.4,
    x=0.02,
    pad=9,
    fontweight="bold",
)
ax.text(
    0.02,
    0.995,
    "hermaphrodite community",
    transform=ax.transAxes,
    fontsize=6.0,
    color=HERM,
    ha="left",
    va="bottom",
)
ax.text(
    0.98,
    0.995,
    "male community",
    transform=ax.transAxes,
    fontsize=6.0,
    color=MALE,
    ha="right",
    va="bottom",
)
fig.savefig(
    os.path.join(FIG, "p_c.png"), bbox_inches="tight", facecolor="white", dpi=300
)
CT.to_csv(os.path.join(WORK, "fig2b_flow.csv"))
print(CT.to_string())
