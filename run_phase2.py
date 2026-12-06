"""Phase 2 pipeline - run order (from the repo root, with the venv; Phase 1 outputs required):

    .venv\\Scripts\\python.exe run_phase2.py                 # all steps
    .venv\\Scripts\\python.exe run_phase2.py experiments     # selected steps

Steps:
  1 features     per-unit features (win10s5, win8s4, recording) -> 03_features/*.parquet,
                 00_admin/feature_dictionary.csv (leakage self-test first)
  2 feature_qa   counts, NaN, constants, HR-candidate MAE/Spearman, Phase 1 reproduction
  3 experiments  sensor-level combination search (pilot timing -> screen -> LOSO), checkpointed
                 registry 04_experiments/registry.parquet, OOF predictions, phase2_leaderboard.csv
  4 figures      05_results/figures/phase2_*.png/.svg
"""
from __future__ import annotations

import logging
import sys
import time

from src import config as C

STEPS = ["features", "feature_qa", "experiments", "figures"]
MODULES = {"features": "src.features", "feature_qa": "src.feature_qa", "experiments": "src.experiments",
           "figures": "src.figures_phase2"}


def main(argv: list[str]) -> None:
    C.LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(C.LOGS / "phase2.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    for step in argv or STEPS:
        if step not in STEPS:
            raise SystemExit(f"unknown step {step}; choose from {STEPS}")
        mod = __import__(MODULES[step], fromlist=["main"])
        t0 = time.time()
        logging.info("=== step %s ===", step)
        mod.main()
        logging.info("=== step %s done in %.1fs ===", step, time.time() - t0)


if __name__ == "__main__":
    main(sys.argv[1:])
