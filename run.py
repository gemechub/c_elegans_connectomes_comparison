"""Regenerate the connectome analyses, tables and figures from processed inputs."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "archive"

FIGURES = (
    "figure1",
    "figure2_matrices",
    "figure2_flow",
    "figure2_reorganization",
    "figure2_cartography",
    "figure2",
    "figure3",
    "figure4",
    "figures_s1_s3",
    "figures_s4_s5",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    parser.add_argument(
        "--recompute-nulls",
        action="store_true",
        help="Regenerate the triad and synthetic-network ensembles.",
    )
    parser.add_argument(
        "--recompute-partitions",
        action="store_true",
        help="Rebuild partitions and observed synthetic metrics.",
    )
    args = parser.parse_args()
    run_dir = args.output.resolve()
    work = run_dir / "results"

    env = os.environ.copy()
    env.update(
        CONNECTOME_RUN_DIR=str(run_dir),
        PYTHONPATH=str(ROOT / "src"),
        XDG_CACHE_HOME=str(run_dir / ".cache"),
        MPLCONFIGDIR=str(run_dir / ".matplotlib"),
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )

    def run(script, *arguments):
        print(f"Running {script}", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "src" / f"{script}.py"), *arguments],
            cwd=ROOT,
            env=env,
            check=True,
        )

    (work / "panels").mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        ARCHIVE / "full_partitions", work / "phase1_full", dirs_exist_ok=True
    )
    shutil.copytree(ARCHIVE / "synthetic_partitions", work / "fig4", dirs_exist_ok=True)
    for file in ("table_s9.csv", "matched_community_participation.csv"):
        shutil.copy2(ARCHIVE / file, work / file)

    partition_flags = ("--recompute-partitions",) if args.recompute_partitions else ()
    run("cartography", *partition_flags)
    for script in (
        "label_communities",
        "development",
        "edge_correlations",
        "ordination",
        "build_combined",
        "build_chemical",
        "shared_partitions",
        "matched_adult_partitions",
        "matched_adult_metrics",
        "algorithm_comparison",
    ):
        run(script)

    if args.recompute_nulls:
        run("triad_nulls", "300")
        run("run_synthetic_nulls", "500")
        run("added_subgraph_nulls", "500")
        if not args.recompute_partitions:
            shutil.copy2(ARCHIVE / "synthetic_nulls" / "observed_c.json", work / "fig4")
    else:
        shutil.copytree(ARCHIVE / "triad_nulls", work / "nulls", dirs_exist_ok=True)
        shutil.copytree(ARCHIVE / "synthetic_nulls", work / "fig4", dirs_exist_ok=True)

    run("synthetic_observed", *partition_flags)
    for script in (
        "fixed_group_transfers",
        "allocation",
        "mode_profiles",
        "self_containment",
        "signed_dynamics",
        "sensorimotor_flow",
        "reported_results",
    ):
        run(script)

    for script in FIGURES:
        run(f"figures/{script}")
    print(f"Figures and results written to {run_dir}")


if __name__ == "__main__":
    main()
