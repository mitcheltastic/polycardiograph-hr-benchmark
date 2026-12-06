# Polycardiograph HR Benchmark: heart-rate estimation from synchronous ECG, PPG, PCG and SCG (SensSmartTech)

## Aim

Benchmark heart-rate (HR, bpm) estimation from multi-sensor cardiac recordings, and find out
which **sensor combination** and **method** (signal processing vs machine learning) works best.
The data are 30-s synchronous recordings taken at rest and after treadmill running (HR 52–182 bpm).
Because the reference HR is derived from ECG R peaks, results are reported in two tracks:
**`ecg_free`** (PPG / SCG / PCG only, the scientifically interesting case) and **`with_ecg`**.
All evaluation is subject-independent (leave-one-subject-out).

## Data (not included in this repository)

- **SensSmartTech database v1.0.0**, PhysioNet. DOI: [10.13026/fy9p-n277](https://doi.org/10.13026/fy9p-n277). Licence: CC BY 4.0.
- Data descriptor: Lazović A., Atanasoski V., Tadić P., Djordjević N., Tiosavljević M., Ivanović M. D.,
  Hadžievski L., Ristić A., Vukčević V., Petrović J. *Synchronous post-exercise electrocardiogram,
  phonocardiogram, photoplethysmograms and seismocardiogram.* Scientific Data 12, 1452 (2025).
  doi:10.1038/s41597-025-05781-4
- PhysioNet: Goldberger A. et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215–e220 (2000).
- Contents: 338 recordings from 32 subjects. ECG I/II/V3/V4 (500 Hz), 4 PPG channels (carotid/brachial, 660/880 nm; 100 Hz),
  PCG (1 kHz) and z-axis SCG accelerometer (500 Hz), plus WFDB copies resampled to a common 1 kHz axis.

**How to obtain:** follow the DOI link to the PhysioNet project page and download the files (ZIP or
`wget`, as offered on that page). Unzip anywhere, check integrity against the dataset's
`SHA256SUMS.txt`, then set `SUPERVISOR_DATA_ROOT` in `.env` to the unzipped folder (the one that
contains `WFDB/`, `CSV/` and `Demographics.csv`).

## Setup (Windows, Python 3.12)

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r 00_admin\requirements.txt
copy .env.example .env      &REM then edit SUPERVISOR_DATA_ROOT (and N_JOBS)
```

`torch` is deliberately not used. All code lives in the `src` package. Run from the repo root as
scripts (`run_phase*.py`) or modules (`python -m src.<module>`). Never put `src/` itself on
`sys.path`, because `src/io.py` would shadow the stdlib `io` module.

## Run order

```bat
.venv\Scripts\python.exe run_phase1.py      &REM io, rpeaks, snr, qc, windows, splits, baselines (~1.5 min)
.venv\Scripts\python.exe run_phase2.py      &REM features, QA, combination search, figures
.venv\Scripts\python.exe run_phase3a.py     &REM bench, estimate (guard), v2 features, approaches, channel search, ablation, stats, figures
.venv\Scripts\python.exe run_phase3b.py     &REM calib, estimate (guard/fallbacks), v3, gated, tuned models, nested headline, stats, consolidation
.venv\Scripts\python.exe run_phase4.py      &REM paper tables, dashboard, headless dashboard check
```

Each step can be run on its own, e.g. `run_phase1.py snr qc`. Outputs in `02_data/`, `03_features/`,
the prediction folders and `logs/` are regenerable and git-ignored.

## Results dashboard

Open **`07_dashboard/index.html`** in any modern browser (double-click). It is one self-contained file (~6 MB): data and
plotly.js are embedded, so no internet or server is needed. Tabs: Overview, Explore all runs (filterable, sortable table
of all 1752 runs), Sensors, Models, Subjects, Agreement, Methods & glossary. Every number carries a badge:
*Unbiased (nested)*, *Optimistic (design chosen on same data)* or *Reference (with ECG)*. Regenerate it with
`run_phase4.py`. The plain-language summary is `06_reports/RESULTS_SUMMARY.md`; paper tables are in
`05_results/tables/paper_tables.xlsx`.

## Folder map

| Path | Content |
|---|---|
| `src/` | Reusable code: `config` (paths from `.env`, constants, channel identity), `io`, `dsp`, `rpeaks`, `snr`, `qc`, `windows`, `splits`, `metrics` (single source of truth), `baselines`, `features` (v1/v2), `experiments` (Phase 2), `engine` (channel-level configs, residual/ensemble/nested stacking, cost model), `phase3a`, `stats`, `fusion_v3` (quality-aware fusion), `tuning` (search spaces, nested workers), `phase3b`, `stats3b`, `consolidate` |
| `run_phase1.py` ... `run_phase4.py` | Pipelines in run order |
| `00_admin/` | `requirements.txt`, `feature_dictionary.csv` |
| `01_inspection/` | Initial repository and data inspection (report and script) |
| `02_data/` | *(ignored)* clean demographics, R peaks, quality flags, label tables, `splits.json` |
| `03_features/` | *(parquet ignored)* per-window and per-recording feature tables |
| `04_experiments/` | *(ignored)* run registry and out-of-fold predictions |
| `05_results/tables/`, `05_results/figures/` | Result tables and figures |
| `06_reports/` | Phase reports, `RESULTS_SUMMARY.md`, `tables/` (T1–T7 as CSV/Markdown) |
| `07_dashboard/` | `index.html` (self-contained interactive dashboard) and `screenshots/` |

## Phase status

| Phase | Content | Status |
|---|---|---|
| 0 | Repository inspection | ✅ `01_inspection/INSPECTION_REPORT.md` |
| 1 | Environment, loader, label reproduction, SNR / PPG identity, windows, QC, CV splits, baselines | ✅ `06_reports/PHASE1_REPORT.md` |
| 2 | Per-window features (323), sensor-level combination search (15 subsets × ctx × 17 methods, LOSO) | ✅ `06_reports/PHASE2_REPORT.md` |
| 3a | Feature v2, residual/ensemble/stacking, channel-level search (63 + 960 subsets), family ablation, statistics | ✅ `06_reports/PHASE3A_REPORT.md` |
| 3b | Feature v3, gated Huber/ET, fully nested headline (track A), 12 tuned models (track B), consolidation | ✅ `06_reports/PHASE3B_REPORT.md` |
| 4 | Interactive offline dashboard, paper tables (T1–T7), plain-language results summary | ✅ `07_dashboard/index.html`, `05_results/tables/paper_tables.xlsx`, `06_reports/RESULTS_SUMMARY.md` |

## Key Phase 1 findings

- **Label reproduced from raw ECG:** the paper's procedure (8–23 Hz band-pass, Elgendi on leads I/II/V3,
  majority vote) gives median HR with **MAE 0.19 bpm** against the official Demographics value
  (336/338 within 1 bpm).
- **PPG wavelength tags in the CSV/WFDB headers are swapped:** at each site the first column
  (header `*_880nm`) is the 660 nm (red) channel, i.e. paper PPG11/PPG21. Evidence: median-beat SNR
  (paper Eq. 1) 1st − 2nd column = +3.2 / +4.3 dB vs the paper's 660 − 880 nm = +2.9 / +4.1 dB, and the
  HR-band profiles match (r ≥ 0.99). Canonical names: `ppg_car660, ppg_car880, ppg_bra660, ppg_bra880`.
- **No-ML baselines (LOSO):** PPG brachial-660 peak counting MAE **1.66 bpm** (RMSE 7.61) per recording,
  and the SCG envelope spectrum MAE 1.69 bpm, versus 11.7 bpm for the activity-status mean.
  Errors are heavy-tailed (LoA ≈ ±15 bpm).
- WFDB and CSV agree for all 10 channels (r ≥ 0.9997). There are 16 duplicate `*(1)` WFDB files (ignored) and a
  few recordings with timestamp gaps (flagged, not dropped).

## Key Phase 2 findings (LOSO, 10-s windows)

- **Best ECG-free: PPG + SCG (ACC), ExtraTrees** reaches window MAE **1.12 bpm** / RMSE **2.95** (recording level 1.00 / 2.36).
  That is −40% MAE and −69% RMSE vs the Phase 1 no-ML bar (1.66 / 7.61). Adding PCG does not help.
- **Best with ECG:** ECG+ACC+PCG, RandomForest, MAE 0.60 / RMSE 1.50. With ECG the task is near-trivial (the label is ECG-derived).
- ExtraTrees and RandomForest win all 30 combination × context settings. The context block (B/A status, age, sex, BMI) has no measurable effect.
- The errors that remain are concentrated at rest (≤ 90 bpm, where ML shrinks toward the mean), above 150 bpm, and in one subject (9).

## Key Phase 3a findings (LOSO, 10-s windows, feature v2)

- **New best ECG-free: brachial-660 PPG + SCG (ACC) + PCG, ExtraTrees**, window MAE **0.86 bpm** [95% CI 0.62–1.20] /
  RMSE **2.31** (recording level 0.79 / 1.87). That is −23% MAE vs Phase 2, significant per subject
  (Wilcoxon-Holm p = 3 × 10⁻⁴, better in 26/32 subjects). It now also beats the no-ML reference at rest (≤ 90 bpm: 1.43 vs 1.72).
- Feature v2 (highest-peak ACF, harmonic product spectrum) fixed the ECG/PCG/SCG HR candidates but breaks PPG ACF.
- Channel marginal contributions (ECG-free): PCG −0.64, ACC −0.51, b660 −0.36 bpm; the 880 nm PPG channels slightly hurt.
- Residual learning, mean ensembling and nested stacking did not beat plain ExtraTrees. ExtraTrees configurations with
  PCG + ACC + any PPG form a statistical tie group. Subject 9's errors come from a failing PCG (SNR 1.2 dB).

## Headline result (Phase 3b, fully nested, LOSO)

- **ECG-free heart rate from PPG (carotid + brachial 660 nm) + SCG (ACC) + PCG:** window MAE **0.82 bpm**
  [95% CI 0.61–1.11], RMSE **2.17** [1.11–3.18], Bland–Altman bias +0.10 bpm (LoA −4.2 to +4.4), recording-level MAE **0.76** / RMSE 1.80.
  The channel subset and hyper-parameters were chosen *inside* each outer fold (inner GroupKFold(3), Optuna 15 trials).
- That is −27% MAE vs Phase 2 (p = 1.8 × 10⁻⁶, better in 29/32 subjects) and half the error of the best no-ML method (p = 3.9 × 10⁻⁵).
  It is statistically indistinguishable from the optimistic non-nested configurations (p ≥ 0.53).
- On the fixed subset, the gated ExtraTrees/Huber model (0.745) and tuned RandomForest/XGBoost (0.75) lead a large tie group.
  CatBoost, SVR, KNN and MLP are significantly worse.
- Dashboard-ready outputs: `05_results/tables/all_runs.csv` (1752 runs), `per_subject_all.csv`, `headline.json`
  (dictionary in `00_admin/results_dictionary.md`).
