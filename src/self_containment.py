import numpy as np
from connectomes import load, memb, variants


def selfc(A, lab, nm=15):
    comms = sorted(set(lab))
    wA, VA = np.linalg.eig(A)
    i = np.argsort(np.abs(wA))[::-1]
    mag = np.abs(wA[i])
    VA = VA[:, i]
    wT, VT = np.linalg.eig(A.T)
    j = np.argsort(np.abs(wT))[::-1]
    VT = VT[:, j]
    num = den = 0.0
    for m in range(nm):
        p = np.abs(VA[:, m]) ** 2
        p /= p.sum()
        q = np.abs(VT[:, m]) ** 2
        q /= q.sum()
        dm = np.array([p[lab == c].sum() for c in comms])
        am = np.array([q[lab == c].sum() for c in comms])
        w = mag[m] ** 2
        num += w * float(dm @ am)
        den += w
    return num / den


S = {}
for sex in ["herm", "male"]:
    d = load(sex)
    A0 = d.values.astype(float)
    lab = np.array([memb(sex)[n] for n in d.index])
    S[sex] = (A0, lab)
print(
    "SELF-CONTAINED FRACTION (share of dynamical power whose driving module = expressing module)"
)
print()
print("%-6s %s" % ("sex", "  ".join("nm=%-2d " % k for k in [10, 15, 20, 25, 30])))
for sex in ["herm", "male"]:
    A0, lab = S[sex]
    print(
        "%-6s %s"
        % (sex, "  ".join("%.3f " % selfc(A0, lab, k) for k in [10, 15, 20, 25, 30]))
    )
print()
print(
    "%-6s %s"
    % ("sex", "  ".join("%-9s" % t for t in ["raw", "binary", "rank", "log1p"]))
)
for sex in ["herm", "male"]:
    A0, lab = S[sex]
    print(
        "%-6s %s"
        % (
            sex,
            "  ".join(
                "%.3f    " % selfc(A0 if t == "raw" else variants(A0)[t], lab, 15)
                for t in ["raw", "binary", "rank", "log1p"]
            ),
        )
    )
print()
print("label-permutation null (2000 perms, nm=15, raw):")
rng = np.random.RandomState(7)
for sex in ["herm", "male"]:
    A0, lab = S[sex]
    comms = sorted(set(lab))
    wA, VA = np.linalg.eig(A0)
    i = np.argsort(np.abs(wA))[::-1]
    mag = np.abs(wA[i])
    VA = VA[:, i]
    wT, VT = np.linalg.eig(A0.T)
    j = np.argsort(np.abs(wT))[::-1]
    VT = VT[:, j]
    P = [np.abs(VA[:, m]) ** 2 / np.sum(np.abs(VA[:, m]) ** 2) for m in range(15)]
    Q = [np.abs(VT[:, m]) ** 2 / np.sum(np.abs(VT[:, m]) ** 2) for m in range(15)]
    W = mag[:15] ** 2

    def f(l):
        num = 0.0
        for m in range(15):
            dm = np.array([P[m][l == c].sum() for c in comms])
            am = np.array([Q[m][l == c].sum() for c in comms])
            num += W[m] * float(dm @ am)
        return num / W.sum()

    obs = f(lab)
    null = np.array([f(rng.permutation(lab)) for _ in range(2000)])
    z = (obs - null.mean()) / null.std()
    p = ((np.sum(null <= obs) if obs < null.mean() else np.sum(null >= obs)) + 1) / 2001
    print(
        "  %-5s observed %.3f  null %.3f +/- %.3f  z=%+.1f  p=%.4f"
        % (sex, obs, null.mean(), null.std(), z, p)
    )
