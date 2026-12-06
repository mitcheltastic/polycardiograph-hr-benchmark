"""Phase 3a pipeline - run order (repo root, venv; Phase 1-2 outputs required):

    .venv\\Scripts\\python.exe run_phase3a.py                # all steps
    .venv\\Scripts\\python.exe run_phase3a.py b3 b4          # selected steps

  bench     N_JOBS benchmark (6/8/12) + per-model cost calibration (+ engine == Phase 2 check)
  estimate  runtime estimate for all blocks; STOPS if > 2.5 h
  b1        feature v2 (ACF highest peak >= 0.3, harmonic product spectrum); v1 vs v2; keep/drop v2
  b2        residual learning, ExtraTrees+Huber ensemble, nested stacking (PPG+ACC, PPG+ACC+PCG)
  b3        channel-level search: 63 ECG-free subsets x 3 models + 960 with-ECG x LightGBM
            (GroupKFold5 screen) -> LOSO confirm top 10 / top 5; channel marginal contributions
  b4        feature-family ablation (ExtraTrees, 15 family subsets)
  b5        win8s4 and recording-level runs for the final top-5 ECG-free configurations
  stats     Friedman / Nemenyi / Wilcoxon-Holm, bootstrap CIs, per-subject errors, subject-9 note
  figures   05_results/figures/phase3a_*.png/.svg
"""
from __future__ import annotations

import logging
import sys
import time

from src import config as C

STEPS = ["bench", "estimate", "b1", "b2", "b3", "b4", "b5", "stats", "figures"]


def main(argv: list[str]) -> None:
    C.LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(C.LOGS / "phase3a.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    from src import phase3a
    for step in argv or STEPS:
        if step not in STEPS:
            raise SystemExit(f"unknown step {step}; choose from {STEPS}")
        t0 = time.time()
        logging.info("=== step %s ===", step)
        if step == "stats":
            from src import stats
            stats.main()
        elif step == "figures":
            from src import figures_phase3a
            figures_phase3a.main()
        else:
            phase3a.STEPS[step]()
        logging.info("=== step %s done in %.1fs ===", step, time.time() - t0)


if __name__ == "__main__":
    main(sys.argv[1:])
