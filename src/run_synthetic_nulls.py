"""Regenerate the rewiring and addition-targeting null ensembles."""

import argparse
import json
from pathlib import Path

import numpy as np

import synthetic_null_models as models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", nargs="?", type=int, default=500)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    for name in ("rewire", "addition"):
        rng = np.random.RandomState(90000)
        records = []
        for replicate in range(args.count):
            if name == "rewire":
                combined, chemical = models.rand_rewire(rng, models.n_diff())
            else:
                combined, chemical = models.rand_addition(rng)
            records.append(
                {
                    treatment: models.stats_of(
                        combined.to_numpy(),
                        chemical.to_numpy(),
                        combined.index.tolist(),
                        binary=treatment == "binary",
                    )
                    for treatment in ("weighted", "binary")
                }
            )
            if (replicate + 1) % 25 == 0:
                print(f"{name}: {replicate + 1}/{args.count}", flush=True)
        path = Path(models.OUT) / f"null_{name}_s0.json"
        path.write_text(json.dumps(records) + "\n")


if __name__ == "__main__":
    main()
