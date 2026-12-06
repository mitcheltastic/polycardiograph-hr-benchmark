# Results data dictionary (Phase 4 dashboard inputs)

All files live in `05_results/tables/`. Units: bpm unless stated. Errors are prediction − label.

## all_runs.csv: one row per evaluated configuration (all phases)

| Column | Meaning |
|---|---|
| run_id | Registry hash (12 hex) linking to `04_experiments/predictions/<run_id>.parquet`; Phase 1 baselines use `p1:<level>:<method>` |
| phase | `1` baselines · `2` sensor-level search · `3a` · `3b` |
| block | Pipeline block that produced the run (e.g. `p2_grid`, `b3_screen`, `b4_trackB`, `b3_nestedA`) |
| track | `ecg_free` (no ECG channel used) or `with_ecg` |
| feature_version | `p2-v1` (Phase 2), `p2-v2` (ACF highest peak, harmonic product), `p3-v3` (sensor-specific candidates + quality-aware fusion) |
| unit_cfg | Prediction unit: `win10s5` (10-s windows, 5-s step), `win8s4`, `recording` (whole recording, official median HR) |
| channels | `+`-joined canonical channels (ppg_car660/880, ppg_bra660/880, acc_z, pcg, ecg_I/II/V3/V4) |
| n_channels | Number of channels |
| families | Feature families used (`all` or subset of hr, quality, stat, ibi); fusion features are always included |
| ctx | Context block (status, age, sex, BMI) included |
| method | Full method string (e.g. `ExtraTrees`, `tuned[15x3]:LightGBM`, `gate:ExtraTrees\|Huber`, `nestedA[...]`) |
| model | Base learner name |
| approach | plain · tuned · nested_selection_tuning · gated · stacking · ensemble · residual · no_ml · baseline · dummy |
| tuned | Hyper-parameters tuned with Optuna inside each outer training fold |
| cv_scheme | Outer evaluation: `loso` (leave-one-subject-out), `groupkfold5` (screening only), `none (no fitting)` |
| nested | Some selection (hyper-parameters, gate thresholds, meta-learner) was learned on inner CV inside the outer fold |
| selection_nested | The channel subset itself was selected inside each outer fold (track A headline) |
| inner_cv | Inner CV scheme where applicable |
| window_mae / window_rmse / window_r2 / window_mape / window_pearson_r | Metrics over all evaluated windows (`src/metrics.py`) |
| ba_bias, ba_loa_low, ba_loa_high | Bland–Altman mean difference and 95% limits of agreement |
| coverage | Fraction of windows with a finite prediction |
| n_windows | Number of evaluated windows (or recordings for `unit_cfg = recording`) |
| recording_mae / recording_rmse / recording_pearson_r | Mean of window predictions per recording vs the official Demographics median HR |
| mae_hr_le90 … mae_hr_gt150 | Window MAE by label-HR band (≤90, 90–110, 110–130, 130–150, >150) |
| mae_B, mae_A | Window MAE before (B) / after (A) running |
| frac_err_gt5, frac_err_gt10 | Fraction of windows with \|error\| > 5 / > 10 bpm |
| n_features | Number of model input columns |
| time_s | Approximate wall time (sum of fold fit times / workers) |
| has_oof_predictions | Out-of-fold predictions file exists |

## per_subject_all.csv: long format, one row per (run, subject)

| Column | Meaning |
|---|---|
| run_id | As above |
| subject | Subject number (1–32) |
| n_windows | Windows of that subject |
| mae, rmse, bias, max_abs_err | Subject-level errors (window level) |

## headline.json

- `ecg_free_headline_nested`: track A, fully nested (channel subset + hyper-parameters chosen inside each outer LOSO fold). The unbiased thesis number, with bootstrap 95% CIs (subjects resampled, 2000 reps).
- `with_ecg_reference_nested` / `with_ecg_reference_note`: upper-bound reference.
- `best_tuned_trackB`: best tuned model on the fixed subset b660+acc+pcg (subset chosen on the same data, so optimistic).
- `references`: Phase 2 best, Phase 3a best, best no-ML.
- `comparisons`: paired Wilcoxon signed-rank tests on per-subject MAE (Holm-corrected).
- `protocol`: CV schemes, Optuna trials, runtime fallbacks applied.

## Other Phase 3b tables

`phase3b_trackB_leaderboard.csv`, `phase3b_bootstrap_ci.csv`, `phase3b_headline_tests.csv`, `phase3b_stats_*`,
`phase3b_b3_nestedA_folds.csv` (per outer fold: chosen subset, params, inner MAE), `phase3b_gated.csv`,
`phase3b_v3_recheck.csv`, `phase3b_sensitivity*.{json,csv}`, `phase3b_subject9.csv`, `phase3b_runtime_estimate.csv`,
`phase3b_state.json`.
