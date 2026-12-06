"""Phase 1 pipeline - run order (from the workspace root, with the venv):

    .venv\\Scripts\\python.exe run_phase1.py            # all steps
    .venv\\Scripts\\python.exe run_phase1.py snr qc     # selected steps

Steps (each is `src.<module>.main`, also runnable as `python -m src.<module>`):
  1 io        clean Demographics, WFDB length check, WFDB-vs-CSV channel check, hr_interval_results note
  2 rpeaks    8-23 Hz Elgendi on I/II/V3 + majority vote -> rpeaks_consensus.parquet, label_check.csv
  3 snr       paper Eq.1 median-beat SNR, 10 channels, PPG wavelength identity -> snr_validation.csv
  4 qc        quality_flags.csv + labels_recording.parquet
  5 windows   labels_win10s5.parquet, labels_win8s4.parquet
  6 splits    splits.json (LOSO + GroupKFold5, recording + window levels; overlap asserted)
  7 baselines baselines.csv (mean, status-mean, per-channel Welch / peak counting)
Inputs are only the supervisor's raw WFDB/CSV/Demographics; prior derived outputs are read
for cross-checks only (label_check.prior_hr_median, hr_interval_results explanation).
"""
from __future__ import annotations

import logging
import sys
import time

from src import config as C

STEPS = ["io", "rpeaks", "snr", "qc", "windows", "splits", "baselines"]


def main(argv: list[str]) -> None:
    C.LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(C.LOGS / "phase1.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    for d in (C.INTERIM, C.PROCESSED, C.TABLES):
        d.mkdir(parents=True, exist_ok=True)
    todo = argv or STEPS
    for step in todo:
        if step not in STEPS:
            raise SystemExit(f"unknown step {step}; choose from {STEPS}")
        mod = __import__(f"src.{step}", fromlist=["main"])
        t0 = time.time()
        logging.info("=== step %s ===", step)
        mod.main()
        logging.info("=== step %s done in %.1fs ===", step, time.time() - t0)


if __name__ == "__main__":
    main(sys.argv[1:])
