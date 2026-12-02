"""Export reported statistics from computed results and saved null ensembles."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import normalized_mutual_info_score

from cartography import cartography
from connectomes import load, memb
from paths import DATA, WORK
from shared_partitions import net

OUTPUT = Path(WORK)
SYNTHETIC = OUTPUT / "fig4"


def adult_connection_classes():
    first, second = [
        pd.read_csv(Path(DATA) / f"witvliet_{i}_chemical.csv", index_col=0)
        for i in (7, 8)
    ]
    mask = (first.to_numpy() > 0) | (second.to_numpy() > 0)
    a, b = first.to_numpy()[mask], second.to_numpy()[mask]
    classification = pd.read_csv(Path(DATA) / "functional_class.csv").set_index(
        "neuron"
    )
    classes = (
        classification["fclass"].reindex(first.index[mask.nonzero()[0]]).to_numpy()
    )
    unique = (a == 0) | (b == 0)
    rows = []
    for subset, keep in (
        ("all", np.ones(len(a), dtype=bool)),
        ("weak", (a <= 2) & (b <= 2)),
    ):
        counts = []
        for group in ("motorneuron", "sensory", "interneuron"):
            present = keep & (classes == group)
            unique_count = int(unique[present].sum())
            counts.append([unique_count, int(present.sum()) - unique_count])
            rows.append(
                dict(
                    subset=subset,
                    cell_class=group,
                    unique=unique_count,
                    total=int(present.sum()),
                    fraction=unique[present].mean(),
                )
            )
        test = stats.chi2_contingency(counts)
        for row in rows[-3:]:
            row.update(chi_square=test.statistic, p=test.pvalue)
    pd.DataFrame(rows).to_csv(OUTPUT / "adult_connection_classes.csv", index=False)


def triad_profiles():
    keys = ("W7", "W8", "CH", "CM", "FULL_H", "FULL_M")
    types = (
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
    )
    directory = OUTPUT / "nulls"
    observed = {k: np.load(directory / f"{k}_obs.npy") for k in keys}
    rows = []
    for label, suffix in (("degree", ""), ("density", "_ER")):
        profiles = {}
        for key, obs in observed.items():
            ensemble = np.load(directory / f"{key}{suffix}.npy")[:300]
            deviation = ensemble.std(axis=0)
            z = np.divide(
                obs - ensemble.mean(axis=0),
                deviation,
                out=np.full(len(types), np.nan),
                where=deviation > 0,
            )
            profiles[key] = z
        for a, b in (
            ("W7", "W8"),
            ("W7", "CH"),
            ("W8", "CH"),
            ("CH", "CM"),
            ("FULL_H", "FULL_M"),
        ):
            za, zb = profiles[a][3:], profiles[b][3:]
            finite = np.isfinite(za) & np.isfinite(zb)
            rows.append(
                dict(
                    ensemble=label,
                    network_a=a,
                    network_b=b,
                    raw_correlation=np.corrcoef(observed[a], observed[b])[0, 1],
                    z_profile_correlation=np.corrcoef(za[finite], zb[finite])[0, 1],
                    connected_types=int(finite.sum()),
                    sparse_fraction_a=observed[a][:3].sum() / observed[a].sum(),
                    sparse_fraction_b=observed[b][:3].sum() / observed[b].sum(),
                )
            )
        pd.DataFrame.from_dict(profiles, orient="index", columns=types).to_csv(
            OUTPUT / f"triad_profiles_{label}.csv", index_label="network"
        )
    pd.DataFrame(rows).to_csv(OUTPUT / "triad_comparisons.csv", index=False)


def shared_comparisons():
    shared = sorted(set(load("herm").index) & set(load("male").index))
    labels = {}
    participation = []
    for case in ("FH", "SH", "SM", "FM"):
        raw = np.load(OUTPUT / "fig2" / f"{case}.npy")
        matrix = net(case)
        membership = pd.Series(raw, index=matrix.index)
        labels[case] = membership.loc[shared].to_numpy()
        values = pd.Series(
            cartography(matrix.to_numpy(dtype=float), raw)[0], index=matrix.index
        )
        participation.append(
            dict(
                network=case,
                n_communities=membership.nunique(),
                mean_participation_shared=values.loc[shared].mean(),
            )
        )
    pd.DataFrame(participation).to_csv(
        OUTPUT / "shared_participation_natural.csv", index=False
    )
    rows = []
    pair_index = np.triu_indices(len(shared), k=1)
    for a, b in (("FH", "SH"), ("SH", "SM"), ("FH", "FM"), ("SM", "FM")):
        same_a = labels[a][:, None] == labels[a]
        same_b = labels[b][:, None] == labels[b]
        rows.append(
            dict(
                network_a=a,
                network_b=b,
                nmi=normalized_mutual_info_score(labels[a], labels[b]),
                co_membership_preserved=(
                    same_a[pair_index] == same_b[pair_index]
                ).mean(),
            )
        )
    pd.DataFrame(rows).to_csv(OUTPUT / "shared_partition_comparisons.csv", index=False)

    herm, male = (load(sex).loc[shared, shared].to_numpy() for sex in ("herm", "male"))
    membership = memb("herm")
    groups = np.array([membership[n] for n in shared])
    rows = []
    for group in np.unique(groups):
        index = groups == group
        row = {"community": group}
        for sex, matrix in (("herm", herm), ("male", male)):
            row[f"{sex}_weight"] = matrix[index].sum() + matrix[:, index].sum()
            row[f"{sex}_edges"] = (matrix[index] > 0).sum() + (
                matrix[:, index] > 0
            ).sum()
        row["male_to_herm_weight"] = row["male_weight"] / row["herm_weight"]
        row["male_to_herm_edges"] = row["male_edges"] / row["herm_edges"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT / "shared_weight_by_community.csv", index=False)


def synthetic_tables():
    observed = json.loads((SYNTHETIC / "observed_c.json").read_text())
    rows = []
    for name, condition in (("rewire", "RO"), ("addition", "AO_free")):
        records = json.loads((SYNTHETIC / f"null_{name}_s0.json").read_text())
        for metric in ("selfc", "meanP_shared", "rho"):
            for kind in ("weighted", "binary"):
                values = np.array([record[kind][metric] for record in records])
                obs = observed[f"{condition}|{kind}"][metric]
                baseline = observed[f"SH|{kind}"][metric]
                tail = min((values >= obs).sum(), (values <= obs).sum())
                rows.append(
                    dict(
                        null=name,
                        metric=metric,
                        matrix=kind,
                        n=len(values),
                        baseline=baseline,
                        observed=obs,
                        mean=values.mean(),
                        sd=values.std(),
                        z=(obs - values.mean()) / values.std(),
                        empirical_p=min(1, (2 * tail + 1) / (len(values) + 1)),
                    )
                )
    pd.DataFrame(rows).to_csv(OUTPUT / "table_1_and_targeting.csv", index=False)

    added = json.loads((SYNTHETIC / "addnulls3.json").read_text())
    rows = [
        dict(condition="Add-Only", radius=added["A0"]),
        dict(condition="Internal wiring removed", radius=added["A2"]),
    ]
    for condition, key in (
        ("Internal wiring randomized", "A1"),
        ("Resampled neurons", "A3"),
    ):
        values = np.asarray(added[key])
        rows.append(
            dict(
                condition=condition,
                radius=values.mean(),
                sd=values.std(),
                z=(added["A0"] - values.mean()) / values.std(),
                n=len(values),
            )
        )
    pd.DataFrame(rows).to_csv(OUTPUT / "table_2.csv", index=False)


if __name__ == "__main__":
    adult_connection_classes()
    triad_profiles()
    shared_comparisons()
    synthetic_tables()
