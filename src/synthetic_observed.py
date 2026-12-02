"""Compute the observed-network metrics used in Figure 4."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from synthetic_metrics import OUT, consensus, selfc, undirected

CONDITIONS = ("FH", "SH", "RO", "AO_free", "AO_fixed", "FM")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-partitions", action="store_true")
    args = parser.parse_args()
    out = Path(OUT)
    shared = set(pd.read_csv(out / "SH.csv", index_col=0).index)
    rows = []
    observed = {}
    for condition in CONDITIONS:
        combined = pd.read_csv(out / f"{condition}.csv", index_col=0)
        names = combined.index.tolist()
        chemical = pd.read_csv(out / f"{condition}_chem.csv", index_col=0).loc[
            names, names
        ]
        combined = combined.to_numpy(dtype=float)
        chemical = chemical.to_numpy(dtype=float)
        for binary in (False, True):
            kind = "binary" if binary else "weighted"
            adjacency = undirected(combined)
            if binary:
                adjacency = (adjacency > 0).astype(float)
            eigen_matrix = (chemical > 0).astype(float) if binary else chemical
            labels = consensus(adjacency, names)
            partition_file = out / f"lab_{condition}_{kind}.npy"
            if args.recompute_partitions or not partition_file.exists():
                np.save(partition_file, labels)
            weights = np.maximum(combined, combined.T)
            np.fill_diagonal(weights, 0)
            total = weights.sum(axis=1)
            fractions = np.stack(
                [
                    np.divide(
                        weights[:, labels == c].sum(axis=1),
                        total,
                        out=np.zeros_like(total),
                        where=total > 0,
                    )
                    for c in np.unique(labels)
                ]
            )
            participation = 1 - (fractions**2).sum(axis=0)
            stats = dict(
                k=int(len(set(labels))),
                selfc=float(selfc(eigen_matrix, labels)),
                meanP_shared=float(participation[[n in shared for n in names]].mean()),
                rho=float(np.abs(np.linalg.eigvals(eigen_matrix)).max()),
            )
            observed[f"{condition}|{kind}"] = stats
            rows.append(dict(cond=condition, weights=kind, **stats))
    (out / "observed_recomputed.json").write_text(json.dumps(observed, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(out / "self_containment_recomputed.csv", index=False)
    if args.recompute_partitions:
        (out / "observed_c.json").write_text(json.dumps(observed, indent=2) + "\n")
        pd.DataFrame(rows).to_csv(out / "fig4_selfc.csv", index=False)


if __name__ == "__main__":
    main()
