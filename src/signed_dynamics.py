"""Recompute Table S5 from strict and inclusive GABAergic assignments."""

from pathlib import Path

import numpy as np
import pandas as pd

from connectomes import allocation_by_community, load, memb
from paths import DATA, WORK


def spectral_properties(matrix):
    magnitudes = np.sort(np.abs(np.linalg.eigvals(matrix)))[::-1]
    power = magnitudes**2
    return np.array(
        [
            magnitudes[0],
            magnitudes[0] - magnitudes[1],
            power.sum() ** 2 / (power**2).sum(),
        ]
    )


def main():
    reference = pd.read_csv(Path(DATA) / "neurotransmitter_assignments.csv").set_index(
        "neuron"
    )
    rows = []
    allocations = []
    for sex in ("herm", "male"):
        adjacency = load(sex)
        matrix = adjacency.to_numpy(dtype=float)
        unsigned = spectral_properties(matrix)
        membership = memb(sex)
        labels = np.array([membership[n] for n in adjacency.index])
        for assignment in ("strict", "inclusive"):
            inhibitory = reference[f"sign_{assignment}"].reindex(adjacency.index).eq(-1)
            signed = matrix.copy()
            signed[inhibitory.to_numpy()] *= -1
            change = 100 * (spectral_properties(signed) / unsigned - 1)
            for convention, adjacency_matrix in (
                ("drive", signed),
                ("co_activity", signed.T),
            ):
                distribution = np.array(
                    list(allocation_by_community(adjacency_matrix, labels).values())
                )
                positive = distribution[distribution > 0]
                concentration = 1 + (positive * np.log(positive)).sum() / np.log(
                    len(distribution)
                )
                allocations.append(
                    dict(
                        sex=sex,
                        inhibitory_set=assignment,
                        convention=convention,
                        concentration=concentration,
                    )
                )
            rows.append(
                dict(
                    sex=sex,
                    inhibitory_set=assignment,
                    n_inhibitory=inhibitory.sum(),
                    radius_change_pct=change[0],
                    absolute_gap_change_pct=change[1],
                    participation_ratio_change_pct=change[2],
                )
            )
    pd.DataFrame(rows).to_csv(Path(WORK) / "table_s5.csv", index=False)
    pd.DataFrame(allocations).to_csv(Path(WORK) / "signed_allocation.csv", index=False)


if __name__ == "__main__":
    main()
