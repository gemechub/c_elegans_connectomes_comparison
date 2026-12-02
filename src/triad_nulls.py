from paths import WORK
import sys, os
import numpy as np, pandas as pd, networkx as nx
from connectomes import P, load

TT = [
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
]
CONN = [t for t in TT if t not in ("003", "012", "102")]
OUT = os.path.join(WORK, "nulls")
os.makedirs(OUT, exist_ok=True)


def loadm(n):
    return pd.read_csv(os.path.join(P, n), index_col=0)


def net(k):
    if k == "W7":
        return loadm("shared_all__witvliet7_chem.csv")
    if k == "W8":
        return loadm("shared_all__witvliet8_chem.csv")
    if k == "CH":
        return loadm("shared_all__cook_herm_chem.csv")
    if k == "CM":
        return loadm("shared_all__cook_male_chem.csv")
    if k == "FULL_H":
        return load("herm")
    if k == "FULL_M":
        return load("male")


def g(df):
    G = nx.from_pandas_adjacency((df > 0).astype(int), create_using=nx.DiGraph)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def cen(G):
    c = nx.triadic_census(G)
    return np.array([c[t] for t in TT], float)


def run(key, count):
    graph = g(net(key))
    size = graph.number_of_nodes()
    edges = graph.number_of_edges()
    np.save(os.path.join(OUT, f"{key}_obs.npy"), cen(graph))
    degree_null = []
    density_null = []
    rng = np.random.RandomState(1000)
    for replicate in range(count):
        shuffled = graph.copy()
        nx.directed_edge_swap(
            shuffled, nswap=edges, max_tries=edges * 30, seed=replicate
        )
        degree_null.append(cen(shuffled))
        random_graph = nx.gnp_random_graph(
            size,
            edges / (size * (size - 1)),
            seed=int(rng.randint(2**31)),
            directed=True,
        )
        density_null.append(cen(random_graph))
    np.save(os.path.join(OUT, f"{key}.npy"), np.array(degree_null))
    np.save(os.path.join(OUT, f"{key}_ER.npy"), np.array(density_null))
    print(f"{key}: {count} realizations for each triad null", flush=True)


if __name__ == "__main__":
    for network in ("FULL_H", "FULL_M", "W7", "W8", "CH", "CM"):
        run(network, int(sys.argv[1]) if len(sys.argv) > 1 else 300)
