"""Phase 4 pipeline (presentation only; reads existing results, changes none):

    .venv\Scripts\python.exe run_phase4.py            # tables, dashboard, headless check, summary PDF
    .venv\Scripts\python.exe run_phase4.py dashboard  # selected steps

  tables     05_results/tables/paper_tables.xlsx + 06_reports/tables/T1..T7.{csv,md}
  dashboard  07_dashboard/index.html (self-contained, offline; plotly.js inlined)
  check      headless Chrome/Edge render of every tab, JS/console error check, 3 screenshots
  pdf        06_reports/RESULTS_SUMMARY.pdf from 06_reports/RESULTS_SUMMARY.md (+ 2 figures)
"""
from __future__ import annotations

import logging
import sys

from src import config as C

STEPS = ["tables", "dashboard", "check", "pdf"]


def main(argv: list[str]) -> None:
    C.LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(C.LOGS / "phase4.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)])
    for step in argv or STEPS:
        if step == "tables":
            from src import paper_tables
            paper_tables.main()
        elif step == "dashboard":
            from src import dashboard
            dashboard.main()
        elif step == "check":
            from src import dashboard_check
            dashboard_check.main()
        elif step == "pdf":
            from src import build_summary_pdf
            build_summary_pdf.main()
        else:
            raise SystemExit(f"unknown step {step}; choose from {STEPS}")


if __name__ == "__main__":
    main(sys.argv[1:])
