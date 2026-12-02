"""Reproducible behavioural labels for the consensus communities.

Inputs
  data/processed/neuron_function_annotation.csv   one row per neuron class: primary
                                                   behavioural function and its source
  data/processed/full_cook_{herm,male}_combined.csv combined chemical + electrical matrices
  results/phase1_full/phase1_consensus_{sex}.json  archived consensus partitions

Rule (Methods, "Behavioural labels for communities")
  1. Every neuron is mapped to its class and the class to one primary function.
  2. For each community, each member's within-community strength (sum of its combined
     in- and out-weights to other members) is credited to its function.
  3. The community is named after the function holding the plurality of that strength,
     provided (a) the plurality reaches 50% and (b) at least one member class has a
     primary-literature source for that function (not WormAtlas or the Cook cell list alone).
  4. Otherwise it is named by its two largest functional groups.
  5. A community whose members are almost all (>= 90%) one lateral half of bilateral classes
     whose partners sit in another community is a lateral fragment and is named by side and
     anatomy (e.g. "R amphid").
  6. If two communities in one network would receive the same label, the smaller is
     qualified by the anatomical region holding the majority of its strength.

Output: outputs/community_labels.csv for Supplementary Tables S2–S4.
"""
import os, re, json
from paths import WORK, DATA, RESULTS
import numpy as np, pandas as pd

ANN = pd.read_csv(os.path.join(DATA, "neuron_function_annotation.csv")).set_index(
    "class"
)
ISO = ["ADAR", "BAGR", "CA01", "URYDL"]
SUFFIX = re.compile(r"^(\d{1,2})?(DL|DR|VL|VR|L|R|D|V)?$")
CLASSES = sorted(ANN.index, key=len, reverse=True)
PLURALITY = 0.50
FRAGMENT = 0.90
SECONDARY_ONLY = ("WormAtlas; Cook2019_SI4", "WormAtlas")
REGION = {
    "tail": "posterior",
    "head": "anterior",
    "body": "mid-body",
    "ventral cord": "ventral-cord",
}
# display abbreviations for figure axes (formatting only)
SHORT = {
    "chemosensory evaluation": "Chemosensory",
    "head navigation": "Head navigation",
    "locomotion": "Locomotion",
    "posterior locomotion": "Posterior locomotion",
    "nociception": "Nociception",
    "R amphid": "R amphid",
    "mating scanning": "Mating scanning",
    "mating execution": "Mating execution",
}


def neuron_class(n):
    for c in CLASSES:
        if n.startswith(c) and SUFFIX.match(n[len(c) :]):
            return c
    raise KeyError(n)


def side(n):
    m = re.search(r"(L|R)$", n)
    return m.group(1) if m else None


def load_combined(sex):
    f = (
        "full_cook_herm_combined.csv"
        if sex == "herm"
        else "full_cook_male_combined.csv"
    )
    d = pd.read_csv(os.path.join(DATA, f), index_col=0)
    if sex == "male":
        keep = [n for n in d.index if n not in ISO]
        d = d.loc[keep, keep]
    return d


def label_network(sex):
    W = load_combined(sex)
    memb = json.load(
        open(os.path.join(RESULTS, "phase1_full", f"phase1_consensus_{sex}.json"))
    )["membership"]
    neurons = [n for n in W.index if n in memb]
    W = W.loc[neurons, neurons].values.astype(float)
    cid = np.array([memb[n] for n in neurons])
    cls = [neuron_class(n) for n in neurons]
    rows = []
    for c in sorted(set(cid)):
        idx = np.where(cid == c)[0]
        sub = W[np.ix_(idx, idx)]
        strength = sub.sum(0) + sub.sum(1)
        members = [neurons[i] for i in idx]
        func = (
            pd.Series(strength, index=members)
            .groupby([ANN.loc[cls[i], "function"] for i in idx])
            .sum()
        )
        share = (func / func.sum()).sort_values(ascending=False)
        anat = (
            pd.Series(strength, index=members)
            .groupby([ANN.loc[cls[i], "anatomy"] for i in idx])
            .sum()
        )
        anat = (anat / anat.sum()).sort_values(ascending=False)
        # lateral-fragment test
        lateral = 0
        for i in idx:
            n = neurons[i]
            s = side(n)
            if s is None:
                continue
            partner = n[:-1] + ("R" if s == "L" else "L")
            if partner in memb and memb[partner] != c:
                lateral += 1
        frag = lateral / len(idx) >= FRAGMENT
        top = share.index[0]
        established = any(
            ANN.loc[cls[i], "function"] == top
            and ANN.loc[cls[i], "source"].strip() not in SECONDARY_ONLY
            for i in idx
        )
        if frag:
            sides = {side(neurons[i]) for i in idx} - {None}
            struct = (
                pd.Series(strength, index=members)
                .groupby([ANN.loc[cls[i], "structure"] for i in idx])
                .sum()
            )
            struct = struct.drop("", errors="ignore").sort_values(ascending=False)
            label = "%s %s" % ("/".join(sorted(sides)), struct.index[0])
            rule = "lateral fragment (%d of %d members unpaired)" % (lateral, len(idx))
        elif share.iloc[0] >= PLURALITY and established:
            label = top
            rule = "plurality %.0f%%" % (100 * share.iloc[0])
        else:
            label = "%s / %s" % (share.index[0], share.index[1])
            rule = "two largest groups (%.0f%% + %.0f%%)" % (
                100 * share.iloc[0],
                100 * share.iloc[1],
            )
        rows.append(
            dict(
                network=sex,
                community=int(c),
                n=len(idx),
                label=label,
                rule=rule,
                top_function=top,
                top_share=round(float(share.iloc[0]), 3),
                second_function=share.index[1] if len(share) > 1 else "",
                second_share=round(float(share.iloc[1]), 3)
                if len(share) > 1
                else np.nan,
                anatomy=anat.index[0],
                anatomy_share=round(float(anat.iloc[0]), 3),
                members=" ".join(members),
            )
        )
    df = pd.DataFrame(rows)
    # collision rule
    for lab, g in df.groupby("label"):
        if len(g) > 1:
            smaller = g.sort_values("n").index[:-1]
            for i in smaller:
                df.loc[i, "label"] = "%s %s" % (
                    REGION.get(df.loc[i, "anatomy"], df.loc[i, "anatomy"]),
                    lab,
                )
                df.loc[i, "rule"] += "; qualified by anatomy"
    df["short"] = df["label"].map(lambda s: SHORT.get(s, s))
    return df


if __name__ == "__main__":
    out = pd.concat([label_network("herm"), label_network("male")], ignore_index=True)
    os.makedirs(WORK, exist_ok=True)
    out.to_csv(os.path.join(WORK, "community_labels.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.drop(columns="members").to_string(index=False))
