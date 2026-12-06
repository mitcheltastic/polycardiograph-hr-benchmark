# Phase 3b Report: Feature v3, nested headline, tuned model comparison, consolidation

*2026-12-06 · `run_phase3b.py` · seed 42 · win10s5 unless stated · wall time 2.98 h (estimate 2.48 h)*
***Runtime fallbacks applied (pre-approved, in order): (a) inner GroupKFold(3) instead of 5; (b) Optuna 15 trials instead of 30.** (c) was not needed, so all outer evaluation is **LOSO** (32 subjects). Every tuned and nested number below uses inner GroupKFold(3) and 15 trials.*

## 0. Summary

| | Configuration | Window MAE [95% CI] | Window RMSE [95% CI] | BA bias [LoA] | Rec MAE / RMSE | MAE ≤ 90 / > 150 |
|---|---|---|---|---|---|---|
| **ECG-free headline: fully nested (track A)** | Feature v3; inside each outer LOSO fold: channel subset chosen from 63 (ET-200, inner GKF3), ExtraTrees tuned with Optuna on it, refit. Modal subset: **c660+b660+acc+pcg** (23/32 folds) | **0.822** [0.61, 1.11] | **2.17** [1.11, 3.18] | +0.10 [−4.16, +4.35] | **0.76 / 1.80** | 1.16 / 2.60 |
| Best tuned (track B, optimistic*) | Gated ET\|Huber, b660+acc+pcg | 0.745 [0.59, 0.97] | 2.08 [0.96, 3.25] | | 0.67 / 1.60 | 1.04 / 1.59 |
| Best tuned model by mean rank (track B*) | RandomForest (tuned) | 0.749 [0.59, 0.97] | 2.31 [1.06, 3.60] | | 0.68 / 1.77 | 1.04 / 1.60 |
| Phase 3a best (*) | v2 · b660+acc+pcg · ExtraTrees | 0.862 [0.62, 1.21] | 2.31 [1.17, 3.33] | | 0.79 / 1.87 | 1.43 / 2.58 |
| Phase 2 best | v1 · PPG+ACC · ExtraTrees | 1.124 [0.82, 1.56] | 2.95 [1.66, 4.16] | | 1.00 / 2.36 | 2.07 / 4.41 |
| Best no-ML | PPG · in-fold best single candidate (v1) | 1.631 [1.25, 2.09] | 5.76 [3.42, 7.88] | | 1.29 / 4.03 | 1.72 / 12.8 |
| *With-ECG reference* | *nested run skipped (over budget). Best non-nested (Phase 3a, LOSO): V3+V4+c660+pcg · LightGBM* | *0.538* | *1.17* | | *0.56 / 1.00* | *0.49 / 1.43* |

\* The subset and/or the feature design were chosen on the same data, so these numbers are optimistic. Track A is the unbiased number.

**Paired tests** (Wilcoxon signed-rank on per-subject MAE, Holm across 6 tests):
- Nested headline vs **Phase 2 best**: **p = 1.8 × 10⁻⁶** (better in 29/32 subjects).
- Nested headline vs **no-ML**: **p = 3.9 × 10⁻⁵** (29/32).
- Nested headline vs the optimistic Phase 3a best: p = 0.53 (19/32). Vs track-B RandomForest: p = 0.79 (16/32).
- RandomForest vs gated: p = 0.64.

**Improvement of the unbiased headline over Phase 2:**

| Level | MAE | RMSE |
|---|---|---|
| Window | **−27%** (1.124 → 0.822) | **−26%** (2.95 → 2.17) |
| Recording | −24% (1.00 → 0.76) | −24% (2.36 → 1.80) |

**What this means:** the fully nested model is statistically indistinguishable from the best optimistic configurations, so the development choices made on the same data (feature versions, subset screening) did not noticeably inflate earlier results. Among the tuned models, a large tie group (tree ensembles, the gated model, ElasticNet, Huber, even the v3 no-ML median) cannot be separated with 32 subjects.

## 1. Runtime guard

**Calibration** (contended per-fit wall, 12 parallel fits, b660+acc+pcg v3, 80% of the outer training fold):

| Model | Fit (s) | | Model | Fit (s) | | Model | Fit (s) |
|---|---|---|---|---|---|---|---|
| ExtraTrees | 4.3 | | XGBoost | 6.4 | | Huber | 4.2 |
| RandomForest | 8.4 | | **CatBoost CPU** | **23.3** | | MLP | 2.1 |
| LightGBM | 3.3 | | **CatBoost GPU** | **2.0** | | Ridge, ElasticNet, SVR, KNN | ≤ 0.1 |

ExtraTrees with the selection defaults (200 trees, max_features 1.0) takes 6.9 s per fit.

**CatBoost** ran on the RTX 4050 (`task_type="GPU"`) as a **dedicated lane concurrent with the 12-worker CPU pool**. The GPU is 11× faster per fit than a loaded CPU core.

Estimated totals by fallback level:

| Level | Estimated total |
|---|---|
| Default (k = 5, 30 trials) | 7.7 h |
| (a) | 3.9 h |
| **(a)+(b)** | **2.48 h → chosen** |
| (a)+(b)+(c) | 1.6 h (not needed) |

The with-ECG nested reference did not fit within the budget at the chosen level, so it was skipped.

| Block | Estimate (min) | Actual (min) |
|---|---|---|
| calib (incl. v3 extraction) | – | 2.0 |
| b1 v3 re-check | 1.0 | 1.0 |
| b2 gated | 2.9 | 2.2 |
| b4 track B (12 tuned models) | 68 | **95** (GPU lane CPU-starved: 1.8 → 4 min per fold while the pool was busy) |
| b3 track A nested | 65 | 58 |
| b5 sensitivity win8s4 | 12 | 20 |
| **Total** | **149** | **179 (2.98 h)** |

Mid-run re-projection: about 3.2 h. Fallback (c) would have downgraded the headline to GroupKFold(8), so LOSO was kept; the final total stayed within 3 h.

## 2. Feature v3 (`*_v3.parquet`, `p3-v3`; v1/v2 kept)

**Sensor-specific HR candidates:**
- ACF uses the v1 first-peak rule for PPG and the v2 highest-peak (≥ 0.3) rule for ECG/PCG/ACC.
- The harmonic product spectrum is used for ECG/PCG/ACC; there is no harmonic candidate for PPG.

**Quality-aware fusion** (per combination):
- `fus3__qw_median`: a median weighted by spec_conc × acf_height (label-free).
- `fus3__dis__a__b`, `fus3__dis_max`, `fus3__dis_mean`: pairwise disagreement between the channels' primary candidates (label-free; primary = PPG/ECG peak count, ACC/PCG ACF).
- **QualityGatedMedian:** an sklearn transformer *inside* the pipeline that drops channels whose spec_conc is in the lowest quartile, with the threshold fitted on the training fold only.

**Re-check (ExtraTrees default, LOSO):**

| Set | v2 MAE / RMSE | v3 MAE / RMSE | ≤ 90 v2 → v3 | > 150 v2 → v3 |
|---|---|---|---|---|
| b660+acc+pcg | 0.862 / 2.31 | **0.822 / 2.29** | 1.43 → 1.32 | 2.58 → 2.35 |
| all 6 ECG-free | 0.916 / 2.42 | **0.827 / 1.83** | 1.42 → 1.26 | 3.23 → 2.78 |
| PPG+ACC | 1.028 / 2.42 | **1.007 / 2.41** | 1.71 → 1.66 | 3.64 → 3.97 |

Mean MAE 0.936 → 0.885. **v3 kept** (rule: ≤ v2 + 0.005). *This is a development decision taken on the same data (see Limitations).*

## 3. Gated Huber/ExtraTrees (v3, LOSO; t_low ∈ 80–100, t_high ∈ 130–160 chosen on inner GKF3 OOF within each outer fold)

| Subset | Method | MAE | RMSE | ≤ 90 | 90–110 | 110–130 | 130–150 | > 150 |
|---|---|---|---|---|---|---|---|---|
| b660+acc+pcg | ExtraTrees | 0.822 | 2.29 | 1.32 | **0.74** | **0.48** | **0.56** | 2.35 |
| b660+acc+pcg | Huber | 0.826 | 2.26 | **1.03** | 0.86 | 0.64 | 0.66 | **1.17** |
| b660+acc+pcg | **Gated** | **0.745** | **2.08** | 1.04 | 0.74 | 0.48 | 0.61 | 1.59 |
| c660+acc+pcg | ExtraTrees | 0.835 | 2.32 | 1.25 | 0.76 | 0.51 | 0.83 | 2.00 |
| c660+acc+pcg | Huber | 0.871 | 2.82 | 0.99 | 0.92 | 0.68 | 1.08 | 0.73 |
| c660+acc+pcg | **Gated** | **0.741** | **2.05** | 0.97 | 0.77 | 0.51 | 0.85 | 0.73 |

**Chosen thresholds:**
- b660+acc+pcg: t_low 85–95 (mode 85/90/95, 10 folds each), t_high mostly 145; Huber used for 28% of windows.
- c660+acc+pcg: t_low 90 (21 folds), t_high 145 (28 folds); Huber used for 32% of windows.

The gate keeps ExtraTrees' mid-range accuracy and Huber's accuracy at the extremes, giving **−9 to −11% MAE vs either model alone**.

## 4. Fully nested headline (track A): stability of selection

| Channel | c660 | c880 | b660 | b880 | acc | pcg |
|---|---|---|---|---|---|---|
| Selected in outer folds (of 32) | 28 | 4 | 31 | 1 | 30 | **32** |

- **Selected subsets:** c660+b660+acc+pcg 23 · c880+b660+acc+pcg 3 · c660+b660+pcg 2 · 4 others once each.
- **Tuned ExtraTrees parameters** (per-fold means): n_estimators ≈ 330, max_features ≈ 0.84, min_samples_leaf ≈ 1.5, max_depth mostly large or None, bootstrap = False in 29/32 folds.
- **Median inner MAE:** 0.84 (outer: 0.82), so there is no sign of inner-CV over-fitting.
- **Selection is stable:** PCG, brachial-660, ACC and carotid-660 together. The 880 nm channels are almost never chosen, which is consistent with Phases 1 and 3a.

## 5. Tuned model comparison (track B: fixed subset b660+acc+pcg, v3, outer LOSO, Optuna 15 trials, inner GKF3)

| Model | MAE [95% CI] | RMSE | Rec MAE / RMSE | ≤ 90 | > 150 | \|e\|>10 | Mean rank | vs best (Holm) |
|---|---|---|---|---|---|---|---|---|
| Gated ET\|Huber | **0.745** [0.59, 0.97] | 2.08 | 0.67 / 1.60 | 1.04 | 1.59 | 0.4% | 5.23 | n.s. |
| RandomForest | 0.749 [0.59, 0.97] | 2.31 | 0.68 / 1.77 | 1.04 | 1.60 | 0.5% | **4.78 (best)** | – |
| XGBoost | 0.754 [0.61, 0.96] | 2.10 | 0.66 / 1.59 | 1.05 | 1.72 | 0.5% | 5.12 | n.s. |
| LightGBM | 0.794 [0.63, 1.01] | 2.16 | 0.70 / 1.69 | 1.20 | 1.91 | 0.5% | 6.56 | n.s. |
| ExtraTrees | 0.798 [0.60, 1.10] | 2.11 | 0.73 / 1.70 | 1.26 | 1.84 | 0.5% | 5.00 | n.s. |
| No-ML median (v3 candidates) | 0.809 [0.60, 1.15] | 3.32 | 0.68 / 2.59 | 0.95 | 0.87 | 0.2% | 6.91 | n.s. |
| ElasticNet | 0.810 [0.64, 1.03] | 2.17 | 0.70 / 1.72 | 1.06 | 1.29 | 0.4% | 6.94 | n.s. |
| ExtraTrees (default, untuned) | 0.822 [0.61, 1.14] | 2.29 | 0.76 / 1.84 | 1.32 | 2.35 | 0.7% | 5.33 | n.s. |
| Huber | 0.828 [0.66, 1.05] | 2.22 | 0.70 / 1.80 | 1.04 | 1.16 | 0.4% | 8.16 | n.s. |
| HistGB | 0.834 [0.64, 1.10] | 2.96 | 0.72 / 2.32 | 1.10 | 2.04 | 0.5% | 7.66 | p = 0.005 |
| Ridge | 0.933 [0.74, 1.19] | 2.48 | 0.80 / 2.01 | 1.19 | 1.33 | 0.5% | 10.66 | p = 0.001 |
| CatBoost (GPU) | 1.105 [0.82, 1.53] | 2.62 | 0.94 / 2.14 | 2.02 | 2.64 | 1.2% | 11.62 | p < 10⁻⁴ |
| SVR | 1.126 [0.86, 1.44] | 3.03 | 1.01 / 2.35 | 1.72 | 3.18 | 0.8% | 10.97 | p < 10⁻⁴ |
| No-ML best single | 1.323 [0.95, 1.88] | 5.73 | 1.10 / 4.41 | 1.26 | 2.64 | 0.8% | 12.97 | p < 10⁻⁴ |
| KNN | 1.710 [1.49, 1.99] | 2.56 | 1.37 / 2.13 | 2.52 | 5.37 | 0.7% | 15.34 | p < 10⁻⁴ |
| MLP | 1.772 [1.28, 2.40] | 4.56 | 1.53 / 3.54 | 2.67 | 2.70 | 1.5% | 14.31 | p < 10⁻⁴ |
| No-ML q-weighted mean | 3.306 [2.18, 4.73] | 7.16 | 3.21 / 6.75 | 8.53 | 6.51 | 11.5% | 15.44 | p < 10⁻⁴ |

**Friedman** χ² = 292, p = 1.1 × 10⁻⁵², Nemenyi CD = 4.37 (k = 17, N = 32). **8/16 differ from the best (RandomForest) after Holm.**

*The fixed subset b660+acc+pcg was chosen on the same data (Phase 3a). This is optimistic equally for all models; track A is the unbiased number.* Tuning helped ExtraTrees only slightly (0.822 → 0.798).

## 6. Sensitivity: win8s4 vs win10s5 (track-B best = RandomForest, same tuning protocol)

| | Recording MAE | Recording RMSE | Median per-subject recording MAE |
|---|---|---|---|
| 10-s windows | **0.684** | **1.77** | **0.52** |
| 8-s windows | 0.722 | 1.78 | 0.56 |

8-s windows were better in 15/32 subjects; Wilcoxon **p = 0.28**. This does not support switching (the Phase 3a gain on window-level MAE does not carry over to recording level). **win10s5 stays the main setting.**

## 7. Subject 9 re-check (feature v3)

| Configuration | Subject-9 MAE | Bias | Others: median subject MAE |
|---|---|---|---|
| Phase 3a best (v2, ET) | 4.78 | +4.63 | 0.63 |
| Gated ET\|Huber (v3) | 3.18 | +2.90 | 0.63 |
| RandomForest tuned (v3) | 3.15 | +2.88 | 0.62 |
| XGBoost tuned (v3) | **2.89** | +2.59 | 0.62 |
| Nested headline (v3) | 4.42 | +4.24 | 0.68 |
| *[feature] plain fused median* | *5.00* | *+4.75* | *0.61* |
| *[feature] fus3 quality-weighted median* | ***0.95*** | *+0.48* | *0.62* |
| *[feature] fold-gated median (fit on other subjects)* | *1.75* | *+0.96* | *0.64* |

**The quality-aware fusion features solve subject 9 on their own** (0.95 vs 5.0 for the plain median), and the tuned/gated models improve from 4.8 to about 3. The learned models still only partly trust these features: they are fitted mostly on subjects where all channels agree, so subject 9's PCG failure is rare in training. The nested model (4.42) selects PCG in every fold and suffers most.

## 8. Consolidation for Phase 4

| File | Content |
|---|---|
| `05_results/tables/all_runs.csv` | **1752 runs**: Phase 1 (36), 2 (465), 3a (1226), 3b (25). Columns cover phase, block, track, feature version, unit, channels, families, ctx, method/model/approach, tuned, CV scheme, nested / selection_nested / inner_cv, all metrics, HR-band and B/A MAE, tail fractions, n_features, time, OOF flag |
| `05_results/tables/per_subject_all.csv` | 54,912 rows (1716 runs × 32 subjects): n_windows, MAE, RMSE, bias, max error |
| `05_results/tables/headline.json` | Nested ECG-free headline with CIs, with-ECG reference note, best tuned model, references, all paired tests, protocol (fallbacks) |
| `00_admin/results_dictionary.md` | Column-by-column data dictionary |

## 9. Figures (`05_results/figures/`)

![Selection frequency](../05_results/figures/phase3b_nested_selection_frequency.png)
![Tuned comparison](../05_results/figures/phase3b_tuned_model_comparison.png)
![CD track B](../05_results/figures/phase3b_cd_diagram_trackB.png)
![Gated by band](../05_results/figures/phase3b_gated_by_hr_band.png)
![win8 vs win10](../05_results/figures/phase3b_win8_vs_win10_recording.png)
![Bland-Altman headline](../05_results/figures/phase3b_bland_altman_nested_headline.png)

## 10. Limitations

1. **Development decisions on the same data.** Feature versions (v2, v3), the primary-candidate choice for the disagreement features, the gating grid, the fixed track-B subset and the window settings were all chosen while looking at LOSO results on these 32 subjects. Track A nests channel selection and tuning but **not** these design decisions. The good news: it is indistinguishable from the optimistic numbers (p = 0.53–0.79), but an external test set is the only full remedy.
2. **32 subjects.** Bootstrap CIs are wide (headline MAE 0.61–1.11), and most mid-table differences are not significant. One subject (9) dominates the tail.
3. **Label derived from ECG.** The reference HR comes from ECG R peaks (reproduced at 0.19 bpm). The ECG-free models therefore learn to imitate an ECG-based label, and with-ECG numbers are near-trivial upper bounds.
4. **Reduced tuning budget.** Inner GroupKFold(3) and 15 Optuna trials (pre-approved fallbacks). More trials could slightly change the ranking within the tie group; this does not affect validity (all nested).
5. **CPU throttling and GPU-lane contention** affected only runtime, never results. CatBoost GPU results differ numerically from CPU CatBoost.
6. **The with-ECG nested reference is missing** (budget). The with-ECG upper bound is the non-nested Phase 3a value.

## 11. Anomalies

| # | Observation | Note |
|---|---|---|
| 1 | **CatBoost underperforms even when tuned** (1.105; ≤ 90 bpm 2.02) | Consistent with Phases 2–3a: ordered boosting with depth ≤ 8 on 1600 windows and ~150 features seems ill-suited here |
| 2 | **The v3 no-ML median is competitive on MAE** (0.809) but has a much worse RMSE (3.32) | Simple fusion of the v3 candidates is already good in the typical case; ML mainly fixes the tail |
| 3 | The nested model's subject-9 error (4.42) is worse than the tuned fixed-subset models (2.9–3.2) | ExtraTrees-on-c660+b660+acc+pcg relies more on PCG. A sample/quality-weighted loss or a learned gate on `fus3__qw_median` could help |
| 4 | Track B took 95 min vs a 68 min estimate | The GPU lane was CPU-starved while the pool was saturated. A future fix: give the GPU lane a reserved CPU core (11 pool workers) |
| 5 | The win8s4 window-level gain seen in Phase 3a does not carry over to recording level | More, shorter windows mainly add correlated samples |
