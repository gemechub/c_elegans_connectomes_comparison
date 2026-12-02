"""Compute hierarchical flow and dominant-mode span in the effector-inclusive networks."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

from paths import DATA, WORK

CLASSES = ("sensory", "interneuron", "motorneuron", "effector")


def hierarchical_flow(adjacency):
    incoming = adjacency.sum(axis=0)
    outgoing = adjacency.sum(axis=1)
    laplacian = np.diag(incoming + outgoing) - adjacency - adjacency.T
    levels = np.linalg.lstsq(laplacian, incoming - outgoing, rcond=None)[0]
    levels -= levels.min()
    return levels / levels.max()


def main():
    flow_rows = []
    span_rows = []
    for sex in ("herm", "male"):
        matrix = pd.read_csv(Path(DATA) / f"muscleinc_{sex}_chem.csv", index_col=0)
        classes = pd.read_csv(Path(DATA) / f"muscleinc_{sex}_kind.csv", index_col=0)
        kinds = classes.loc[matrix.index, "kind"].to_numpy()
        matrix = matrix.to_numpy(dtype=float)
        level = hierarchical_flow(matrix)
        groups = [level[kinds == name] for name in CLASSES]
        test = kruskal(*groups)
        for name, group in zip(CLASSES, groups):
            flow_rows.append(
                dict(
                    sex=sex,
                    functional_class=name,
                    mean_flow=group.mean(),
                    sem_flow=group.std() / np.sqrt(len(group)),
                    n=len(group),
                    kruskal_p=test.pvalue,
                )
            )

        for convention, adjacency in (("drive", matrix), ("co_activity", matrix.T)):
            values, vectors = np.linalg.eig(adjacency)
            modes = np.argsort(np.abs(values))[::-1][:15]
            loadings = np.abs(vectors[:, modes])
            top = np.argsort(loadings, axis=0)[::-1][:5]
            effector_mass = (loadings[kinds == "effector"] ** 2).sum(axis=0)
            span_rows.append(
                dict(
                    sex=sex,
                    convention=convention,
                    mean_mode_span=level[top].std(axis=0).mean(),
                    mean_effector_mass=effector_mass.mean(),
                )
            )
    pd.DataFrame(flow_rows).to_csv(Path(WORK) / "flow_by_class.csv", index=False)
    pd.DataFrame(span_rows).to_csv(Path(WORK) / "sensorimotor_span.csv", index=False)


if __name__ == "__main__":
    main()
