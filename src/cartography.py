"""Consensus communities and functional cartography of the full Cook networks."""

import json
from pathlib import Path

import community as louvain
import networkx as nx
import numpy as np
import pandas as pd

from connectomes import load, memb
from paths import DATA, RESULTS


def consensus_membership(matrix, neurons, runs=500):
    """Rebuild the full-network partition with the original Louvain procedure."""
    weights = np.abs(matrix) + np.abs(matrix.T)
    np.fill_diagonal(weights, 0)
    graph = nx.relabel_nodes(nx.from_numpy_array(weights), dict(enumerate(neurons)))
    cooccurrence = np.zeros(matrix.shape)
    for seed in range(runs):
        partition = louvain.best_partition(graph, weight="weight", random_state=seed)
        labels = np.array([partition[n] for n in neurons])
        cooccurrence += labels[:, None] == labels[None, :]
    np.fill_diagonal(cooccurrence, 0)
    co_graph = nx.relabel_nodes(
        nx.from_numpy_array(2 * cooccurrence / runs), dict(enumerate(neurons))
    )
    return louvain.best_partition(co_graph, weight="weight", random_state=42)


def cartography(matrix, labels):
    weights = (np.abs(matrix) + np.abs(matrix.T)).astype(float)
    np.fill_diagonal(weights, 0)
    groups = np.unique(labels)
    strength = weights.sum(axis=1)
    participation = np.zeros(len(labels))
    z = np.zeros(len(labels))
    group_fraction_squared = np.zeros(len(labels))
    for group in groups:
        members = labels == group
        strength_to_group = weights[:, members].sum(axis=1)
        fraction = np.divide(
            strength_to_group, strength, out=np.zeros_like(strength), where=strength > 0
        )
        group_fraction_squared += fraction**2
        internal = strength_to_group[members]
        if internal.std() > 0:
            z[members] = (internal - internal.mean()) / internal.std()
    participation = np.where(strength > 0, 1 - group_fraction_squared, participation)
    return participation, z


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-partitions", action="store_true")
    args = parser.parse_args()
    output = Path(RESULTS) / "phase1_full"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    shared = set(load("herm").index) & set(load("male").index)
    for sex, network in (("herm", "Hermaphrodite"), ("male", "Male")):
        neurons = sorted(load(sex).index)
        matrix = pd.read_csv(Path(DATA) / f"full_cook_{sex}_combined.csv", index_col=0)
        matrix = matrix.loc[neurons, neurons].to_numpy(dtype=float)
        if args.recompute_partitions:
            membership = consensus_membership(matrix, neurons)
            (output / f"phase1_consensus_{sex}.json").write_text(
                json.dumps({"membership": membership}, indent=2) + "\n"
            )
        else:
            membership = memb(sex)
        labels = np.array([membership[n] for n in neurons])
        participation, z = cartography(matrix, labels)
        rows.append(
            pd.DataFrame(
                dict(
                    network=network,
                    neuron=neurons,
                    community=labels,
                    shared=[n in shared for n in neurons],
                    P=participation,
                    z=z,
                )
            )
        )
    roles = pd.concat(rows, ignore_index=True)
    roles.to_csv(output / "phase1_roles.csv", index=False)


if __name__ == "__main__":
    main()
