"""Inputs and output paths shared by the analysis scripts."""

import os
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
DATA = os.path.join(ROOT, "data", "processed")
RUN = Path(os.environ.get("CONNECTOME_RUN_DIR", Path(ROOT) / "build")).resolve()
WORK = str(RUN / "results")
RESULTS = WORK
FIGDIR = str(RUN / "figures")
