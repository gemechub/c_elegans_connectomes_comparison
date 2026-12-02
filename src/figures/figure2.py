from paths import WORK, FIGDIR
import os
from PIL import Image

P = os.path.join(WORK, "panels")
OUT = os.path.join(FIGDIR, "figure_2.png")
import numpy as np


def crop(im, pad=6):
    a = np.array(im.convert("L"))
    m = a < 250
    rows = np.where(m.any(1))[0]
    cols = np.where(m.any(0))[0]
    if len(rows) == 0:
        return im
    return im.crop(
        (
            max(0, cols[0] - pad),
            max(0, rows[0] - pad),
            min(im.width, cols[-1] + pad),
            min(im.height, rows[-1] + pad),
        )
    )


ab = Image.open(P + "/p_ab.png").convert("RGB")
c = Image.open(P + "/p_c.png").convert("RGB")
de = Image.open(P + "/p_de.png").convert("RGB")
fgh = Image.open(P + "/p_fgh.png").convert("RGB")
ab, c, de, fgh = [crop(x) for x in (ab, c, de, fgh)]
W = 2200


def sc(im, w):
    w = int(w)
    return im.resize((w, max(1, int(im.height * w / im.width))), Image.LANCZOS)


GAP = int(W * 0.016)
TOP = 0
ab_s = sc(ab, W)
c_w = int(W * 0.615)
de_w = int(W * 0.335)
c_s = sc(c, c_w)
de_s = sc(de, de_w)
row2_h = max(c_s.height, de_s.height)
fgh_s = sc(fgh, W)
H = TOP + ab_s.height + GAP + row2_h + GAP + fgh_s.height + GAP
canvas = Image.new("RGB", (W, H), "white")
y = TOP
canvas.paste(ab_s, (0, y))
y += ab_s.height + GAP
canvas.paste(c_s, (0, y + (row2_h - c_s.height) // 2))
canvas.paste(de_s, (W - de_s.width, y + (row2_h - de_s.height) // 2))
y += row2_h + GAP
canvas.paste(fgh_s, (0, y))
canvas.save(OUT, dpi=(300, 300))
print("wrote", canvas.size, "aspect %.2f" % (canvas.height / canvas.width))
