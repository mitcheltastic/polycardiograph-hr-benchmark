# Phase 3a Report: Feature v2, new fusion approaches, channel-level and family search, statistics

*2026-12-06 · `run_phase3a.py` (bench → estimate → b1–b5 → stats → figures) · seed 42 · win10s5 unless stated · total compute 40 min*
*CV scheme is stated for every number: **LOSO** = leave-one-subject-out (32 folds); **GKF5** = GroupKFold(5) by subject (screening only). Per-subject statistics use N = 32 subjects.*

## 0. Summary

| Configuration (ECG-free) | CV | Window MAE [95% CI] | Window RMSE [95% CI] | BA bias [LoA] | Rec MAE / RMSE | MAE ≤ 90 bpm | MAE > 150 bpm | \|e\|>10 |
|---|---|---|---|---|---|---|---|---|
| **New best: v2 · brachial-660 PPG + ACC + PCG · ExtraTrees** | LOSO | **0.862** [0.62, 1.20] | **2.31** [1.18, 3.36] | +0.16 [−4.36, +4.67] | **0.79 / 1.87** | 1.43 | 2.58 | 0.8% |
| Best observed (post-hoc family subset: same + *ibi* family only) | LOSO | 0.811 [0.61, 1.12] | 2.40 [1.15, 3.52] | | | | | |
| Phase 2 best: v1 · PPG+ACC · ExtraTrees | LOSO | 1.124 [0.83, 1.54] | 2.95 [1.69, 4.08] | +0.14 [−5.64, +5.91] | 1.00 / 2.36 | 2.07 | 4.41 | 1.5% |
| Best no-ML: PPG · best single candidate (in-fold) | LOSO | 1.631 [1.27, 2.09] | 5.76 [3.37, 7.90] | −0.37 [−11.6, +10.9] | 1.29 / 4.03 | 1.72 | 12.76 | 1.7% |
| *Reference, with ECG: V3+V4+car660+PCG · LightGBM* | *LOSO* | *0.538* | *1.17* | *[−2.28, +2.31]* | *0.56 / 1.00* | *0.49* | *1.43* | *0.2%* |

**Significance** (Wilcoxon signed-rank on per-subject MAE, Holm across 4 tests):
- New best vs Phase 2 best: **p = 3.0 × 10⁻⁴** (better in 26/32 subjects; median subject MAE 0.64 vs 0.82).
- Post-hoc *ibi* variant vs Phase 2 best: p = 3.1 × 10⁻⁵ (27/32).
- *ibi* variant vs no-ML: p = 3.4 × 10⁻⁵ (29/32).
- Phase 2 best vs no-ML: p = 4.3 × 10⁻⁴.

**Improvement over Phase 2:**

| Level | MAE | RMSE |
|---|---|---|
| Window | **−23%** | **−22%** |
| Recording | −21% | −21% |

The shrinkage-at-rest problem from Phase 2 is fixed: MAE at ≤ 90 bpm fell from 2.07 to 1.43, and the model now **beats the no-ML reference at rest** (1.72).

What drove it:
1. **Feature v2** (fixed ACF and harmonic-product HR candidates) gave −0.10 to −0.22 bpm on every model configuration (§2).
2. **Channel selection:** 3 channels (b660 + ACC + PCG) beat all 6 (§4). PCG and ACC are now the most valuable ECG-free channels, and the 880 nm PPG channels slightly hurt.

None of the new fusion approaches (residual, ensemble, stacking) beat plain ExtraTrees (§3).

## 1. Runtime guard

| N_JOBS | 6 | 8 | **12** |
|---|---|---|---|
| ExtraTrees LOSO, PPG+ACC (wall s) | 33.9 | 26.4 | **24.4** |

CatBoost, SVR, KNN and MLP are excluded. The per-fit cost model is calibrated under load (ET / LGBM / Huber / Ridge). The engine reproduces Phase 2 bit-for-bit (ExtraTrees PPG+ACC: 1.124014 vs 1.124014).

| Block | Runs | Estimate (min) | Actual (min) |
|---|---|---|---|
| v2 extraction + b1 re-check | 1 + 5 | 2.3 | 2.5 |
| b2 approaches | 16 (+2 ensembles) | 8.9 | 8.2 |
| b3 screen (GKF5) + confirm (LOSO) | 1149 + 14 | 15.1 + 2.4 | 21.1 |
| b4 family ablation | 28 | 4.1 | 4.7 |
| b5 other settings | 10 | 0.7 | 0.9 |
| **Total** (estimate before start: **0.65 h**, guard 2.5 h) | | | **≈ 40 min (incl. 2 min benchmark)** |

## 2. Feature version p2-v2 (v1 files kept; `*_v2.parquet`, registry `feature_version`)

v2 changes:
- **ACF HR:** use the *highest* normalised ACF peak in lags 0.28–1.5 s, accepted only if its height is ≥ 0.3 (else NaN).
- **Harmonic HR:** use the harmonic **product** spectrum P(f)·P(2f)·P(3f), with f in 0.7–3.5 Hz (log domain).

Candidate MAE vs label (win10s5), v1 → v2 (`phase3a_v1_vs_v2_candidates.csv`):

| Channel | ACF v1 → v2 | Harmonic v1 → v2 | | Channel | ACF v1 → v2 | Harmonic v1 → v2 |
|---|---|---|---|---|---|---|
| ecg_I | 14.5 → **1.33** | 1.68 → 1.71 | | ppg_car660 | 5.43 → *22.6* | 17.5 → 17.2 |
| ecg_II | 13.1 → **1.43** | 1.58 → 1.48 | | ppg_car880 | 8.22 → *27.7* | 24.3 → 23.9 |
| ecg_V3 | 13.2 → **0.94** | 1.28 → 1.33 | | ppg_bra660 | 3.57 → *17.2* | 11.2 → 13.1 |
| ecg_V4 | 14.6 → **0.96** | 1.34 → 1.39 | | ppg_bra880 | 7.01 → *26.4* | 18.0 → 19.2 |
| acc_z | 6.90 → **2.13** | 2.04 → 2.32 | | pcg | 13.8 → **1.32** | 1.97 → **1.65** |

The new ACF fixes ECG, PCG and ACC (now the best single PCG candidate) but breaks PPG: the smooth PPG pulse gives a higher ACF peak at 2× the period, and coverage drops to 90–96%. The harmonic product is roughly neutral and still fails on PPG.

**Re-check of the Phase 2 top-3 (ExtraTrees, LOSO):** PPG+ACC 1.124 → **1.028**; PPG+ACC +ctx 1.131 → **1.020**; PPG+ACC+PCG 1.133 → **0.916** (RMSE 3.47 → 2.42; ≤ 90 bpm 1.84 → 1.42). Mean 1.129 → 0.988.
**Decision:** keep v2 (rule: mean MAE over the 3 configurations ≤ v1 + 0.005). All later blocks use v2.

## 3. New approaches (LOSO, v2) vs Phase 2 best (1.12 / 2.95)

| Method | PPG+ACC: MAE / RMSE / ≤ 90 | PPG+ACC+PCG: MAE / RMSE / ≤ 90 |
|---|---|---|
| ExtraTrees | 1.028 / 2.42 / 1.71 | **0.916 / 2.42 / 1.42** |
| LightGBM | 1.239 / 3.07 / 2.10 | 1.061 / 3.18 / 1.57 |
| Huber | 1.523 / 4.82 / 1.96 | 1.427 / 4.22 / 1.92 |
| Ridge | 1.842 / 4.36 / 2.14 | 1.846 / 4.59 / 2.10 |
| Residual · ExtraTrees | 2.357 / 5.52 / 1.96 | 1.720 / 4.88 / 1.53 |
| Residual · LightGBM | 2.257 / 5.07 / 2.23 | 1.921 / 5.09 / 2.01 |
| Residual · Huber | 1.523 / 4.83 / 1.96 | 1.429 / 4.22 / 1.92 |
| Ensemble ET + Huber (mean of OOF) | 1.197 / 3.29 / 1.71 | 1.086 / 3.14 / 1.56 |
| Stacking (nested: inner GKF5 OOF → non-negative Ridge) | 1.158 / **2.52** / 1.81 | 0.994 / 2.74 / 1.49 |

- **Residual learning fails.** Its base (the fused median of all v2 candidates) includes the broken PPG ACF candidates, so it is off by up to about 20 bpm above 150 bpm (MAE > 150: 9.6–12.4). Residual · Huber equals Huber because a linear model absorbs the base anyway.
- **Stacking** is close to ExtraTrees but not better. **Linear models got worse with v2** (Huber 1.25 → 1.52), because of NaN-imputed PPG ACF features.

## 4. Channel-level combination search (`phase3a_channel_leaderboard.csv`)

**Screen (GKF5):**
- ECG-free: 63 subsets × {ExtraTrees, LightGBM, Huber}.
- With-ECG: 960 subsets × LightGBM.
- Fusion features are recomputed per subset in every case.

**Confirm (LOSO):** the top 10 ECG-free and top 5 with-ECG configurations.

| # (LOSO) | ECG-free subset | Model | MAE | RMSE | Rec MAE / RMSE | ≤ 90 | > 150 |
|---|---|---|---|---|---|---|---|
| 1 | **b660 + acc + pcg** | ExtraTrees | **0.862** | 2.31 | 0.79 / 1.87 | 1.43 | 2.58 |
| 2 | b880 + acc + pcg | ExtraTrees | 0.874 | 2.32 | 0.79 / 1.98 | 1.53 | 2.21 |
| 3 | c660 + c880 + b660 + acc + pcg | ExtraTrees | 0.880 | 2.34 | 0.82 / 1.97 | 1.26 | 3.14 |
| 4 | c660 + b660 + b880 + acc + pcg | ExtraTrees | 0.886 | **2.25** | 0.82 / 1.88 | 1.39 | 3.34 |
| 5 | c660 + acc + pcg | Huber | 0.897 | 2.41 | **0.76** / 1.96 | **1.07** | **0.90** |
| 6 | c660 + b660 + acc + pcg | ExtraTrees | 0.905 | 2.44 | 0.83 / 2.05 | 1.47 | 2.87 |
| 7 | all 6 ECG-free channels | ExtraTrees | 0.916 | 2.42 | 0.85 / 2.09 | 1.42 | 3.23 |
| 8 | c880 + b660 + acc + pcg | ExtraTrees | 0.917 | 2.52 | 0.85 / 2.13 | 1.48 | 2.80 |
| 9 | b880 + acc + pcg | Huber | 0.919 | 2.38 | 0.77 / 1.94 | 1.11 | 1.66 |
| 10 | b660 + acc + pcg | Huber | 0.983 | 2.57 | 0.83 / 1.97 | 1.10 | 2.17 |

**With-ECG (LightGBM, LOSO):** V3+V4+c660+pcg 0.538 / 1.17 · V3+V4+c660+b660+acc 0.546 / 1.15 · V3+V4+c880+acc 0.548 / 1.28 · V3+V4+c660+b880+acc 0.551 / 1.16 · V3+V4+c880+pcg 0.555 / 1.28. All top-5 contain **V3+V4** and neither limb lead.

**Marginal contribution** (mean screen MAE of subsets with − without the channel; < 0 = helps):

| Track | Channel | Δ MAE (bpm) | | Track | Channel | Δ MAE (bpm) |
|---|---|---|---|---|---|---|
| ECG-free | pcg | **−0.64** | | With-ECG | ecg_V3 | **−0.22** |
| ECG-free | acc_z | **−0.51** | | With-ECG | ecg_V4 | −0.16 |
| ECG-free | ppg_bra660 | −0.36 | | With-ECG | acc_z | −0.09 |
| ECG-free | ppg_car660 | −0.09 | | With-ECG | pcg | −0.05 |
| ECG-free | ppg_bra880 | +0.08 | | With-ECG | PPG (×4) | 0.00 to +0.03 |
| ECG-free | ppg_car880 | +0.12 | | With-ECG | ecg_II / ecg_I | +0.10 / +0.15 |

(ECG-free: mean over the 3 models. With-ECG: LightGBM.) The 660 nm (red) PPG channels help and the 880 nm channels hurt, which is consistent with the Phase 1 wavelength finding.

## 5. Feature-family ablation (ExtraTrees, LOSO; fusion features always included)

| Families | b660+acc+pcg MAE / RMSE | PPG+ACC MAE / RMSE |
|---|---|---|
| ibi | **0.811** / 2.40 | 0.960 / 2.25 |
| quality | 0.826 / 2.19 | **0.944 / 2.11** |
| quality + stat | 0.832 / **2.15** | 1.038 / 2.18 |
| hr | 0.835 / 2.28 | 0.980 / 2.39 |
| all four | 0.862 / 2.31 | 1.028 / 2.42 |
| worst subset | 0.869 / 2.41 (quality+stat+ibi) | 1.038 / 2.18 (quality+stat) |

**Reading:** all 15 subsets fall within **0.06 bpm** on b660+acc+pcg (0.10 on PPG+ACC). The 22 fusion features carry most of the information, and adding families mostly adds noise for ExtraTrees. Picking the best family subset from these LOSO scores is post-hoc; the Friedman test across the top-10 (all family variants) is not significant (§7).

## 6. Other settings (final top-5 ECG-free = the 5 best family variants of b660+acc+pcg · ExtraTrees)

| Families | win10s5 MAE / RMSE | **win8s4** MAE / RMSE (rec MAE / RMSE) | **Recording level** MAE / RMSE (official median HR) |
|---|---|---|---|
| ibi | 0.811 / 2.40 | **0.786** / 2.35 (0.79 / 1.94) | 0.996 / 2.85 |
| quality | 0.826 / 2.19 | 0.813 / 2.41 (0.79 / 2.02) | 0.994 / 2.73 |
| hr + ibi | 0.830 / 2.33 | 0.830 / 2.66 (0.82 / 2.22) | 1.064 / 3.36 |
| quality + stat | 0.832 / 2.15 | 0.822 / **2.27** (0.80 / **1.91**) | 1.001 / 2.63 |
| stat | 0.833 / 2.22 | 0.831 / 2.44 (0.81 / 2.05) | 1.007 / 2.63 |

**8-s windows are slightly better than 10-s windows** (more training windows, 2365 vs 1690). Whole-recording models (338 rows) are worse, MAE ≈ 1.0. Averaging window predictions per recording (≈ 0.79) beats modelling the recording directly.

## 7. Statistics and error analysis (`src/stats.py`)

| Test | Set | Result |
|---|---|---|
| Friedman + Nemenyi | top-10 overall (as specified; all 10 are family variants of one model) | χ² = 9.6, **p = 0.38**, CD = 2.39; 0/9 differ from best (Wilcoxon-Holm) |
| Friedman + Nemenyi | top-10 *distinct* configurations (unique channels × model × version, all families) | χ² = 40.3, **p = 6.6 × 10⁻⁶**, CD = 2.39. Best mean rank: c660+c880+b660+acc+pcg · ET (4.47). **0/9 differ from best** after Holm (the 3 Huber configurations rank lowest, p_raw down to 0.03) |
| Wilcoxon (Holm, 4 tests) | new best vs P2 best · *ibi* variant vs P2 best · *ibi* variant vs no-ML · P2 best vs no-ML | p = 3.0 × 10⁻⁴ · 3.1 × 10⁻⁵ · 3.4 × 10⁻⁵ · 4.3 × 10⁻⁴ (all significant) |

So the ExtraTrees v2 configurations with PCG + ACC + any PPG form **one statistical tie group**, each clearly better than Phase 2 and the no-ML references. The exact channel subset or family set within that group is not identifiable with 32 subjects.

**Bootstrap 95% CIs** (subjects resampled, 2000 reps) are wide because of between-subject heterogeneity: MAE 0.86 [0.62, 1.20], RMSE 2.31 [1.18, 3.36]. They overlap with Phase 2's CI ([0.83, 1.54]); the *paired* test above is the appropriate comparison.

**Per-subject errors** (best post-hoc config; `phase3a_per_subject_best.csv`):
- **Median subject MAE: 0.63.**
- Worst subjects: **9** (4.18, bias +4.0, 22% of windows > 5 bpm) · 31 (1.65; one 54-bpm spike) · 10 (1.65) · 13 (1.59) · 12 (1.47) · 21 (1.35).
- Subjects 31, 12 and 21 improved strongly over the no-ML reference (4.4 → 1.65, 4.5 → 1.47, 5.4 → 1.35).

**Subject 9:** 55 windows (15 B / 40 A), HR 68–145. Error is similar at rest and after running (MAE 3.9 B / 4.3 A). **The failing sensor is PCG:** its best candidate has MAE 7.96 vs 0.88 for the median subject, with **SNR 1.2 dB vs a cohort median of 3.1**. Subject 9's PPG is normal (b660 peak count 1.17 vs 1.25), and so are ACC (0.92 vs 1.14; SNR 6.3 vs 4.9) and ECG. Only 1 of 11 recordings carries a Phase 1 QC flag. The model trusts PCG (the most valuable channel on average) and inherits its systematic over-estimation for this subject. (In Phase 2/v1 the culprit was the SCG Welch candidate; v2 fixed that.)

## 8. Figures (`05_results/figures/`)

![v1 vs v2](../05_results/figures/phase3a_v1_vs_v2_candidates.png)
![Approaches](../05_results/figures/phase3a_approaches.png)
![63 subsets](../05_results/figures/phase3a_channel_subsets_ranked.png)
![Marginal](../05_results/figures/phase3a_channel_marginal.png)
![Family ablation](../05_results/figures/phase3a_family_ablation.png)
![CD distinct](../05_results/figures/phase3a_cd_diagram_distinct.png)
![CD top10](../05_results/figures/phase3a_cd_diagram_top10.png)
![Per-subject](../05_results/figures/phase3a_per_subject_strip.png)

## 9. Anomalies

| # | Observation | Note |
|---|---|---|
| 1 | v2 ACF **breaks on PPG** (MAE 17–28, coverage 90–96%) while fixing ECG/PCG/ACC | Sensor-specific candidate rules (v1 ACF for PPG, v2 for others) would likely help further. Not done in 3a, to keep one feature version |
| 2 | Residual learning is worse than direct regression | Its base inherits issue #1. Retry with a robust base (e.g. peak-count median only) if pursued |
| 3 | Linear models degrade with v2 (Huber 1.25 → 1.52 on PPG+ACC) | NaN-heavy PPG ACF features plus median imputation. Trees are unaffected |
| 4 | Huber gives the best *rest* and *high-HR* errors (c660+acc+pcg: ≤ 90 1.07, > 150 0.90, rec MAE 0.76) but the worst mid-range | Different error profile from ET. A gated or stratified combination could exploit this |
| 5 | GKF5 screen ranks ≠ LOSO ranks (e.g. b660+acc+pcg ET 3rd in screen, 1st in LOSO) | Differences inside the top group are within noise (§7) |
| 6 | **Selection optimism:** the best subset was chosen on the GKF5 screen and the best family subset on LOSO itself | Headline uses the all-family model. A fully nested selection is needed for an unbiased final estimate (Phase 3b) |
| 7 | Subject 9: PCG failure (SNR 1.2 dB) drives 22% of its windows above 5 bpm | Candidate for PCG quality gating (`pcg__quality__spec_conc`/SNR-aware weighting) |

## 10. Open decisions for Phase 3b

1. **Headline model:** b660+acc+pcg · ExtraTrees · v2 · all families (0.862 / 2.31), or the statistically tied 5-channel variant with the lowest mean rank (c660+c880+b660+acc+pcg)? Proposal: the 3-channel model, because it is simpler and uses fewer sensors.
2. **Nested evaluation** (outer LOSO, inner GKF5) covering subset and hyper-parameter selection, for an unbiased final number. Tune ExtraTrees, LightGBM and Huber with Optuna; bring CatBoost, SVR, KNN and MLP back as planned.
3. **Feature v3 = sensor-specific candidates** (PPG: v1 ACF; ECG/PCG/ACC: v2 ACF), plus PCG quality gating (anomalies 1 and 7).
4. **Window length:** 8-s windows were better in §6. Should win8s4 become the main setting?
5. **Reporting level for the thesis:** window or recording-aggregated (0.79 / 1.87)?
6. Whether to report the post-hoc family result (0.811) at all, or only as an ablation finding ("fusion features suffice").
