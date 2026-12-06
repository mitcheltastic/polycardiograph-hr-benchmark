"""Phase 3b pipeline - run order (repo root, venv; Phase 1-3a outputs required):

    .venv\\Scripts\\python.exe run_phase3b.py               # all steps
    .venv\\Scripts\\python.exe run_phase3b.py b4 b3         # selected steps

  calib        feature v3 extraction + per-model cost calibration under load + CatBoost CPU/GPU choice
  estimate     runtime estimate; applies pre-approved fallbacks (a) inner GKF3, (b) 15 trials,
               (c) outer GKF8 for block 3, in order; STOPS if still > 3 h
  b1           feature v3 vs v2 re-check (ExtraTrees, LOSO) -> keep/drop v3
  b2           gated Huber/ExtraTrees (thresholds on inner OOF), b660+acc+pcg and c660+acc+pcg
  b4           track B: 12 tuned models (Optuna, inner GroupKFold) on the fixed subset, outer LOSO
  b3           track A: fully nested headline (subset selection + Optuna inside each outer fold)
  b5           sensitivity: track-B best model on win8s4
  stats        Friedman/Nemenyi/Wilcoxon-Holm, bootstrap CIs, subject 9 re-check
  consolidate  all_runs.csv, per_subject_all.csv, headline.json, results_dictionary.md
  figures      05_results/figures/phase3b_*.png/.svg
"""
from __future__ import annotations

import logging
import sys
import time

from src import config as C

STEPS = ["calib", "estimate", "b1", "b2", "b4", "b3", "b5", "stats", "consolidate", "figures"]


def main(argv: list[str]) -> None:
    C.LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(C.LOGS / "phase3b.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    from src import phase3b
    for step in argv or STEPS:
        if step not in STEPS:
            raise SystemExit(f"unknown step {step}; choose from {STEPS}")
        t0 = time.time()
        logging.info("=== step %s ===", step)
        if step == "stats":
            from src import stats3b
            stats3b.main()
        elif step == "consolidate":
            from src import consolidate
            consolidate.main()
        elif step == "figures":
            from src import figures_phase3b
            figures_phase3b.main()
        else:
            phase3b.STEPS[step]()
        logging.info("=== step %s done in %.1fs ===", step, time.time() - t0)


if __name__ == "__main__":
    main(sys.argv[1:])
