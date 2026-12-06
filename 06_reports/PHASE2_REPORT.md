# Phase 2 Report: Git setup, per-window features, sensor-level combination search

*2026-12-06 · repo `mitchel_hr_research/` → `github.com/mitcheltastic/polycardiograph-hr-benchmark` (private)*
*Pipeline: `run_phase2.py` (features 36 s · QA < 1 s · experiments 2.85 h · figures 4 s). Seed 42.*
***Every number below comes from leave-one-subject-out (LOSO, 32 folds).** The pilot estimate (2.35 h) was under the 3 h budget, so no GroupKFold screening was used.*

## 0. Summary

| | Configuration | Window MAE | Window RMSE | R² | BA bias [95% LoA] | Recording MAE | Recording RMSE |
|---|---|---|---|---|---|---|---|
| **Best ECG-free** | PPG+ACC · ExtraTrees (no ctx) | **1.12** | **2.95** | 0.978 | +0.14 [−5.64, +5.91] | **1.00** | **2.36** |
| Best ECG-free by recording RMSE | PPG+ACC · Huber (no ctx) | 1.25 | 3.09 | 0.976 | +0.01 [−6.04, +6.06] | 0.98 | **1.88** |
| **Best with-ECG** | ECG+ACC+PCG · RandomForest (no ctx) | **0.60** | 1.50 | 0.994 | +0.17 [−2.76, +3.10] | 0.66 | 1.41 |
| Best no-ML, ECG-free | PPG · best single candidate (in-fold selected) | 1.63 | 5.76 | 0.917 | −0.37 [−11.6, +10.9] | 1.29 | 4.03 |
| Best no-ML, with-ECG | ECG+PPG+ACC+PCG · median fusion | 0.80 | 1.44 | 0.995 | −0.28 [−3.05, +2.49] | 0.61 | 1.03 |
| *Phase 1 bar* | *peaks ppg_bra660 (whole recording / 10-s window)* | *1.72* | *6.68* | | | *1.66* | *7.61* |

**Improvement of the best ECG-free model over the Phase 1 bar:**

| Level | MAE | RMSE |
|---|---|---|
| Recording | 1.66 → 1.00 (**−40%**) | 7.61 → 2.36 (**−69%**) |
| Window | 1.72 → 1.12 (**−35%**) | 6.68 → 2.95 (**−56%**) |

As planned in Phase 1, the gain is mostly in the error tail: windows with |error| > 10 bpm drop to 1.5%, and MAE above 150 bpm falls from 12.8 to 4.4 bpm vs the best no-ML reference.

Key takeaways:
1. **PPG + SCG (ACC) is the best ECG-free pair.** Adding PCG does not help (1.13) and widens the LoA (RMSE 3.47 vs 2.95).
2. **ExtraTrees and RandomForest win 30/30 configurations** (ExtraTrees 17, RF 13). Untuned CatBoost, SVR, KNN and MLP lag.
3. **Context (status, age, sex, BMI) is irrelevant:** median Δ MAE +0.004 bpm, and it helps in only 39% of model × combination pairs.
4. With ECG, the task is near-trivial (MAE ≈ 0.6). Every ECG combination lands within 0.05 bpm of the others.

## 1. Git and portability (Part A)

| Step | Result |
|---|---|
| A1 identity | `user.name` and `user.email` already set; nothing invented |
| A2 | `git init -b main` inside `mitchel_hr_research/` only (parent folder has no `.git`) |
| A3 | Supervisor paths moved to the git-ignored `.env` (`SUPERVISOR_DATA_ROOT`, sub-dirs, `N_JOBS`), loaded with python-dotenv 1.2.4 (added to requirements). `.env.example` committed. `run_phase1.py baselines` re-run: **identical** numbers (1.66 / 7.61, 1.69 / 9.43) |
| A4 | `.gitignore` as specified, plus `*.parquet` (keeps `04_experiments/registry.parquet` out); `.gitattributes` normalises line endings |
| A5 | `README.md` (title, aim, data citation + DOI 10.13026/fy9p-n277, setup, run order, folder map, phase table, findings). No LICENSE |
| A6 | 33 staged files, 0.44 MB; asserts passed (no file > 20 MB, no .pdf/.env/02_data/.venv) |
| A7 | Commit `a38a5b2` "Phase 0-1: …", pushed to `origin/main`. Cached credentials were used, so no sign-in prompt appeared |

## 2. Features (Part B): `src/features.py`, `03_features/`, `00_admin/feature_dictionary.csv`

**Units:** win10s5 (1690), win8s4 (2365), whole recordings (338). Total 4393 units × 10 channels, extracted in 36 s with joblib (12 workers, tqdm progress).

**Leakage rules, enforced in code:**
- `channel_features(seg, channel)` receives only that channel's 1-D slice for the unit. All filtering and decimation happen inside the unit with explicit **reflect padding**.
- The **perturbation self-test** runs before every extraction. It replaces all other channels, and the target channel outside the window, with noise, and asserts that the target's features are bit-identical (tested on ppg_bra660, ecg_II, acc_z).
- Workers assert that `src.rpeaks` is never imported, and the unit table handed to them is asserted to contain only `unit_id, record_id, start_sample, end_sample`.
- ECG uses a generic **QRS-energy** signal (5–20 Hz band-pass, squared, 8 Hz LP) with generic peak picking. It does not use the label pipeline.
- Window boundaries are asserted to lie on the fixed 5 s / 4 s grid or be end-aligned.

**Families** (`<channel>__<family>__<feature>`): **hr** (welch, top-3 peaks + relative power, harmonic sum, ACF, peak count), **quality** (spectral concentration, ACF height, IBI CV, skew, kurtosis, ZCR; PPG also AC amplitude and perfusion index), **stat** (RMS, SD, IQR, spectral entropy, relative band powers, Hjorth ×3), **ibi** (mean, median, SD, RMSSD, n_peaks). Context: `ctx__status_A, ctx__age, ctx__sex_M, ctx__bmi`.

| Channel | hr | quality | stat | ibi | total |
|---|---|---|---|---|---|
| ecg_I / II / V3 / V4 | 10 | 6 | 11 | 5 | 32 each |
| ppg_car660 / car880 / bra660 / bra880 | 10 | 8 | 10 | 5 | 33 each |
| acc_z | 10 | 6 | 10 | 5 | 31 |
| pcg | 10 | 6 | 11 | 5 | 32 |
| **Total** | | | | | **323 + 4 ctx** |

**QA:**
- **NaN rates:** max 8.3%. Only 8 features exceed 5%, all `ecg_*__hr__peak3_*` at recording level (fewer than 3 spectral peaks).
- **Constants:** 0 constant columns.
- **Inf:** none.
- **Redundancy:** `peak1_hr` is identical to `welch_hr` in 6/10 channels.
- **Degenerate feature:** `perfusion_index` (median ≈ 2, max ≈ 1.9 × 10⁴, because the data provider removed the PPG DC) is kept in the files but **excluded from model inputs**.

**Best HR candidate per channel (win10s5; |Spearman| vs label, MAE in bpm):**

| Channel | Best candidate | \|ρ\| | MAE | | Channel | Best candidate | \|ρ\| | MAE |
|---|---|---|---|---|---|---|---|---|
| ecg_V3 | peakcount | 0.999 | 0.57 | | ppg_bra660 | peakcount | 0.976 | 1.63 |
| ecg_V4 | peakcount | 0.994 | 0.61 | | ppg_car660 | peakcount | 0.909 | 2.95 |
| ecg_II | harmsum | 0.970 | 1.58 | | ppg_bra880 | peakcount | 0.850 | 4.23 |
| ecg_I | welch | 0.970 | 1.49 | | ppg_car880 | peakcount | 0.821 | 4.88 |
| pcg | harmsum | 0.967 | 1.97 | | acc_z | harmsum | 0.946 | 2.04 |

**Phase 1 reproduction** (`phase2_featqa_phase1_repro.csv`): **16/20 within 0.5 bpm**. The 4 outside are all *improvements* (−0.52 to −0.65 bpm): Phase 1's window Welch used only the first 8 s of each 10-s window, while Phase 2 uses the full window. Recording-level Welch values are identical (diff 0.00), so per-window filtering broke nothing.

## 3. Timing pilot (C5): PPG+ACC+PCG, no ctx, 213 features, LOSO

| Method | s | MAE | | Method | s | MAE | | Method | s | MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| Ridge | 0.3 | 1.93 | | Huber | 17.7 | 1.76 | | HistGB | 24.6 | 1.34 |
| Lasso | 0.4 | 1.86 | | SVR | 1.0 | 3.36 | | XGBoost | 15.4 | 1.31 |
| ElasticNet | 0.5 | 2.02 | | KNN | 0.4 | 4.03 | | LightGBM | 7.7 | 1.31 |
| Dummy | 2.9 | 15.23 | | RandomForest | 36.4 | 1.21 | | **CatBoost** | **171.3** | 1.61 |
| MLP | 5.9 | 4.08 | | ExtraTrees | 24.9 | 1.13 | | No-ML (×3) | < 0.2 | 1.85–5.10 |

- **Estimate:** 30 configs × 17 methods × feature scale 0.91 → **2.35 h ≤ 3 h, so full LOSO**.
- **Actual: 2.85 h for 465 runs.** The CPU throttled under sustained load: workers ran at about 30% of a core and CatBoost slowed from 171 to 445 s per configuration. CatBoost alone consumed 1.5 h.
- Parallelism: 12 fold-level joblib workers with single-threaded models. Imputer and scaler are fitted inside each training fold.
- Every run is checkpointed in `04_experiments/registry.parquet` (config hash; restarts skip completed runs) and its OOF predictions are in `04_experiments/predictions/<run_id>.parquet`. Both are git-ignored.

## 4. Leaderboard, top 20 per track (LOSO, win10s5; `05_results/tables/phase2_leaderboard.csv`)

Columns: window MAE / RMSE / R², Bland–Altman bias and LoA, recording-level MAE / RMSE (mean of window predictions vs official median HR), MAE for status A, MAE for label HR > 150 bpm, and the fraction of windows with |error| > 5 and > 10 bpm.

### ECG-free

| # | Combination | ctx | Method | MAE | RMSE | R² | Bias | LoA− | LoA+ | Rec MAE | Rec RMSE | MAE A | MAE >150 | \|e\|>5 | \|e\|>10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | PPG+ACC |  | ExtraTrees | 1.12 | 2.95 | 0.978 | 0.14 | -5.64 | 5.91 | 1.00 | 2.36 | 0.95 | 4.41 | 0.030 | 0.015 |
| 2 | PPG+ACC | ✓ | ExtraTrees | 1.13 | 2.90 | 0.979 | 0.14 | -5.53 | 5.81 | 1.01 | 2.32 | 0.97 | 4.32 | 0.031 | 0.018 |
| 3 | PPG+ACC+PCG |  | ExtraTrees | 1.13 | 3.47 | 0.970 | 0.26 | -6.53 | 7.04 | 1.06 | 2.99 | 1.07 | 4.09 | 0.033 | 0.017 |
| 4 | PPG+ACC+PCG | ✓ | ExtraTrees | 1.16 | 3.61 | 0.967 | 0.28 | -6.78 | 7.33 | 1.08 | 3.08 | 1.11 | 4.31 | 0.033 | 0.016 |
| 5 | PPG+PCG | ✓ | ExtraTrees | 1.20 | 3.94 | 0.961 | 0.22 | -7.50 | 7.94 | 1.13 | 3.33 | 1.26 | 5.35 | 0.028 | 0.012 |
| 6 | PPG+ACC+PCG |  | RandomForest | 1.21 | 4.26 | 0.955 | 0.29 | -8.04 | 8.61 | 1.13 | 3.60 | 1.16 | 4.21 | 0.031 | 0.018 |
| 7 | PPG+ACC+PCG | ✓ | RandomForest | 1.23 | 4.36 | 0.953 | 0.28 | -8.25 | 8.80 | 1.14 | 3.68 | 1.18 | 4.40 | 0.032 | 0.017 |
| 8 | PPG+ACC |  | RandomForest | 1.24 | 3.76 | 0.965 | 0.17 | -7.19 | 7.53 | 1.12 | 3.06 | 1.03 | 4.58 | 0.033 | 0.020 |
| 9 | PPG+PCG |  | ExtraTrees | 1.24 | 4.01 | 0.960 | 0.20 | -7.65 | 8.06 | 1.16 | 3.40 | 1.30 | 5.63 | 0.032 | 0.015 |
| 10 | PPG+ACC |  | Huber | 1.25 | 3.09 | 0.976 | 0.01 | -6.04 | 6.06 | 0.98 | 1.88 | 1.22 | 4.93 | 0.037 | 0.009 |
| 11 | PPG+ACC |  | LightGBM | 1.26 | 3.33 | 0.972 | 0.21 | -6.30 | 6.72 | 1.06 | 2.53 | 1.05 | 4.16 | 0.034 | 0.019 |
| 12 | PPG+ACC | ✓ | Huber | 1.27 | 3.55 | 0.968 | -0.04 | -7.00 | 6.92 | 0.99 | 2.04 | 1.26 | 4.98 | 0.037 | 0.010 |
| 13 | PPG+PCG |  | RandomForest | 1.28 | 4.88 | 0.941 | 0.17 | -9.38 | 9.73 | 1.18 | 4.02 | 1.35 | 5.72 | 0.030 | 0.017 |
| 14 | PPG+ACC+PCG | ✓ | LightGBM | 1.28 | 3.79 | 0.964 | 0.25 | -7.17 | 7.67 | 1.12 | 3.09 | 1.18 | 5.04 | 0.036 | 0.017 |
| 15 | PPG+ACC | ✓ | RandomForest | 1.28 | 3.90 | 0.962 | 0.21 | -7.43 | 7.86 | 1.15 | 3.20 | 1.06 | 4.58 | 0.035 | 0.020 |
| 16 | PPG+PCG | ✓ | RandomForest | 1.29 | 4.93 | 0.939 | 0.17 | -9.49 | 9.83 | 1.20 | 4.06 | 1.37 | 5.79 | 0.031 | 0.017 |
| 17 | PPG+ACC+PCG |  | XGBoost | 1.31 | 4.07 | 0.959 | 0.34 | -7.62 | 8.30 | 1.18 | 3.42 | 1.29 | 4.50 | 0.043 | 0.014 |
| 18 | PPG+ACC+PCG |  | LightGBM | 1.31 | 3.87 | 0.963 | 0.27 | -7.29 | 7.84 | 1.16 | 3.17 | 1.20 | 4.88 | 0.036 | 0.018 |
| 19 | PPG+ACC | ✓ | HistGB | 1.32 | 3.59 | 0.968 | 0.23 | -6.80 | 7.26 | 1.09 | 2.63 | 1.09 | 4.23 | 0.038 | 0.019 |
| 20 | PPG+ACC |  | HistGB | 1.32 | 3.60 | 0.968 | 0.23 | -6.81 | 7.26 | 1.09 | 2.63 | 1.10 | 4.27 | 0.036 | 0.019 |

### With ECG

| # | Combination | ctx | Method | MAE | RMSE | R² | Bias | LoA− | LoA+ | Rec MAE | Rec RMSE | MAE A | MAE >150 | \|e\|>5 | \|e\|>10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ECG+ACC+PCG |  | RandomForest | 0.60 | 1.50 | 0.994 | 0.17 | -2.76 | 3.10 | 0.66 | 1.41 | 0.48 | 1.25 | 0.018 | 0.009 |
| 2 | ECG+ACC | ✓ | RandomForest | 0.60 | 1.52 | 0.994 | 0.16 | -2.81 | 3.12 | 0.66 | 1.41 | 0.50 | 1.27 | 0.017 | 0.009 |
| 3 | ECG+PPG+ACC+PCG |  | RandomForest | 0.60 | 1.48 | 0.995 | 0.17 | -2.70 | 3.05 | 0.66 | 1.42 | 0.48 | 1.26 | 0.019 | 0.009 |
| 4 | ECG+PPG+ACC+PCG |  | ExtraTrees | 0.60 | 1.38 | 0.995 | 0.17 | -2.51 | 2.85 | 0.65 | 1.25 | 0.48 | 1.29 | 0.018 | 0.004 |
| 5 | ECG+PCG | ✓ | RandomForest | 0.61 | 1.55 | 0.994 | 0.18 | -2.84 | 3.20 | 0.67 | 1.43 | 0.49 | 1.26 | 0.018 | 0.009 |
| 6 | ECG+PPG+ACC |  | ExtraTrees | 0.61 | 1.42 | 0.995 | 0.17 | -2.59 | 2.93 | 0.66 | 1.31 | 0.48 | 1.37 | 0.021 | 0.004 |
| 7 | ECG+PCG |  | RandomForest | 0.62 | 1.61 | 0.994 | 0.18 | -2.96 | 3.32 | 0.68 | 1.49 | 0.50 | 1.25 | 0.018 | 0.009 |
| 8 | ECG+PPG+ACC | ✓ | ExtraTrees | 0.62 | 1.51 | 0.994 | 0.17 | -2.77 | 3.11 | 0.67 | 1.36 | 0.49 | 1.40 | 0.021 | 0.005 |
| 9 | ECG+ACC+PCG | ✓ | RandomForest | 0.62 | 1.63 | 0.993 | 0.19 | -2.98 | 3.37 | 0.69 | 1.51 | 0.49 | 1.23 | 0.019 | 0.009 |
| 10 | ECG | ✓ | RandomForest | 0.62 | 1.58 | 0.994 | 0.17 | -2.91 | 3.26 | 0.68 | 1.45 | 0.52 | 1.29 | 0.022 | 0.008 |
| 11 | ECG |  | RandomForest | 0.63 | 1.58 | 0.994 | 0.17 | -2.91 | 3.26 | 0.69 | 1.46 | 0.53 | 1.31 | 0.022 | 0.008 |
| 12 | ECG+ACC |  | RandomForest | 0.63 | 1.63 | 0.993 | 0.19 | -2.98 | 3.35 | 0.68 | 1.50 | 0.51 | 1.25 | 0.021 | 0.009 |
| 13 | ECG+PPG+ACC+PCG | ✓ | RandomForest | 0.63 | 1.63 | 0.993 | 0.20 | -2.97 | 3.36 | 0.69 | 1.55 | 0.50 | 1.28 | 0.019 | 0.009 |
| 14 | ECG+PPG+ACC+PCG | ✓ | ExtraTrees | 0.63 | 1.53 | 0.994 | 0.19 | -2.78 | 3.15 | 0.68 | 1.37 | 0.50 | 1.39 | 0.022 | 0.006 |
| 15 | ECG+PPG+PCG | ✓ | ExtraTrees | 0.63 | 1.64 | 0.993 | 0.18 | -3.02 | 3.38 | 0.68 | 1.45 | 0.48 | 1.39 | 0.024 | 0.008 |
| 16 | ECG+ACC+PCG |  | HistGB | 0.64 | 1.29 | 0.996 | 0.17 | -2.32 | 2.67 | 0.65 | 1.20 | 0.55 | 1.99 | 0.016 | 0.002 |
| 17 | ECG+ACC+PCG | ✓ | HistGB | 0.64 | 1.30 | 0.996 | 0.18 | -2.34 | 2.69 | 0.65 | 1.21 | 0.55 | 1.99 | 0.015 | 0.002 |
| 18 | ECG+ACC |  | ExtraTrees | 0.64 | 1.79 | 0.992 | 0.18 | -3.32 | 3.68 | 0.68 | 1.51 | 0.49 | 1.39 | 0.021 | 0.008 |
| 19 | ECG+PPG+PCG |  | RandomForest | 0.64 | 1.80 | 0.992 | 0.20 | -3.30 | 3.70 | 0.70 | 1.71 | 0.50 | 1.24 | 0.019 | 0.009 |
| 20 | ECG+PPG+PCG | ✓ | RandomForest | 0.64 | 1.72 | 0.993 | 0.20 | -3.15 | 3.56 | 0.70 | 1.65 | 0.50 | 1.32 | 0.021 | 0.009 |

**Method ranking** (mean rank of window MAE across the 30 combination × ctx settings; 13 models): ExtraTrees 1.63 (17 wins) · RandomForest 1.70 (13) · XGBoost 3.57 · LightGBM 4.43 · HistGB 4.83 · Huber 6.57 · Ridge 7.63 · CatBoost 7.73 · ElasticNet 9.23 · Lasso 9.40 · SVR 10.3 · MLP 11.9 · KNN 12.1.

**Single-sensor ladder (ECG-free, best model):** PPG 1.36 → ACC 1.44 → PCG 1.57. Pairs: **PPG+ACC 1.12** < PPG+PCG 1.24 < ACC+PCG 1.38. All three: 1.13.

## 5. Figures (`05_results/figures/`, PNG 200 dpi + SVG)

![Heatmap](../05_results/figures/phase2_heatmap_combo_method.png)
*Window MAE for every combination × method (no ctx). Box = best per row. Log colour scale.*

![Best per combination](../05_results/figures/phase2_best_per_combo.png)
*Best model per combination: MAE (bar), RMSE (diamond), split by track.*

![Bland–Altman](../05_results/figures/phase2_bland_altman_best.png)
*Bland–Altman plots for the best ECG-free (PPG+ACC · ExtraTrees) and best with-ECG (ECG+ACC+PCG · RF) configurations.*

![MAE by HR band](../05_results/figures/phase2_mae_by_hr_band.png)
*Top-5 ECG-free models vs the best no-ML reference, by label-HR band.*

![Context effect](../05_results/figures/phase2_ctx_effect.png)
*Δ MAE (with ctx − without) for the best model per combination; circle = median across 13 models.*

## 6. Anomalies and observations

| # | Observation | Interpretation / action |
|---|---|---|
| 1 | **At rest, ML is worse than no-ML.** For label HR ≤ 90, the best ECG-free model has MAE 2.07 vs 1.72 for the best no-ML reference; at 90–150 it is better (0.6–1.0 vs 0.9–1.8), and above 150 much better (4.4 vs 12.8) | Shrinkage toward the training mean at the sparse low-HR end. Phase 3: HR-aware targets (predict the correction to a fused candidate) or quantile/stratified loss |
| 2 | **Subject 9 dominates the tail:** 16 of the 26 windows with \|error\| > 10 bpm (best ECG-free config); per-subject MAE 5.99 vs median 0.82. Only 8% of those windows are in Phase-1-flagged recordings | A subject-specific SCG failure (ACC Welch MAE ≈ 31 bpm for subject 9), not a QC flag. Worth a per-subject error table in Phase 3 |
| 3 | **In-fold "best single candidate" selection is fragile.** A channel that is best on 31 subjects can fail on the held-out one: subject 1 lead-II peak count 21.6 bpm (with-ECG row 1.19 vs 0.57 for V3 alone); subjects 9/10 flip PPG→ACC (PPG+ACC+PCG row 3.04) | An honest LOSO number and a strong argument for learned fusion. The selection rule was cleaned to use training MAE including the NaN fallback (v2); results unchanged |
| 4 | **ACF HR candidate fails on ECG** (MAE 13–15): the first ACF peak with prominence 0.05 locks onto sub-period structure of the QRS-energy signal | Phase 3: require ACF height ≥ 0.3 or use the highest peak |
| 5 | **Harmonic-sum HR fails on PPG** (MAE 11–24) but is the best candidate for PCG/ACC/ECG II: the PPG 0.5–8 Hz spectrum leaks respiration and a sub-harmonic | Phase 3: product (HPS) form, or restrict harmonics to the 0.7–3.5 Hz-validated f0 |
| 6 | **Untuned CatBoost is slow and mediocre** (mean rank 7.7, 1.5 h of compute) | Tune in Phase 3, or drop it if it stays dominated |
| 7 | **SVR, KNN and MLP are poor** (MAE 2–5) with 100–345 standardised features | Expected without tuning or feature selection |
| 8 | Runtime 2.85 h vs the 2.35 h estimate | CPU throttling (§3). Use GroupKFold screening for Phase 3 grids |
| 9 | Heavy-tailed errors persist: the best ECG-free model has RMSE / MAE = 2.6 and LoA ±5.8 bpm | Tail metrics are part of the leaderboard. Phase 3 should optimise for them |

## 7. Open decisions for Phase 3

1. **Headline track:** confirm that the ECG-free result (PPG+ACC, MAE 1.12 / RMSE 2.95) is the main finding, with with-ECG reported as an upper reference.
2. **Statistics:** the top 5 ECG-free configurations differ by ≤ 0.08 bpm. Use per-subject paired tests (Wilcoxon / Friedman + Nemenyi on 32 subjects) before ranking them.
3. **Tuning:** nested LOSO (inner GroupKFold) with Optuna for ExtraTrees, RF, LightGBM, XGBoost and Huber; drop or tune CatBoost.
4. **Channel-level selection** inside PPG (660 vs 880 nm, carotid vs brachial) and feature-family ablation (hr / quality / stat / ibi).
5. **Primary metric** for selection: window MAE, or recording RMSE (the Huber model wins on the latter: 1.88 vs 2.36).
6. Whether to fix the ACF and harmonic-sum candidates (anomalies 4–5) before tuning. This would change feature version `p2-v1`.
7. Context block: drop it (no measurable benefit), or keep it only as a covariate for analyses split by B/A.
