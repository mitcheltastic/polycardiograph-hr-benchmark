# Phase 1 Report: Foundations

*2026-12-06 · workspace `mitchel_hr_research/` · full pipeline: `.venv\Scripts\python.exe run_phase1.py` (≈ 1.5 min, deterministic, seed 42)*
*Model inputs are only the supervisor's raw WFDB / CSV / Demographics. Prior derived outputs (filtered CSVs, hr_summary, segment and split files) were read for cross-checks only.*

## 0. Summary

| # | Result |
|---|---|
| 1 | The paper's label is **reproduced from raw ECG: MAE 0.19 bpm**. 336/338 recordings are within 1 bpm and 2 are > 2 bpm (both noisy, high-HR). |
| 2 | **The PPG wavelength tags in the CSV/WFDB headers are swapped.** The 1st column at each site (header `*_880nm`) is the **660 nm** channel (paper PPG11/PPG21). Evidence is decisive (§4). Canonical names are now `ppg_car660, ppg_car880, ppg_bra660, ppg_bra880`. |
| 3 | WFDB matches CSV for all 10 channels (r ≥ 0.9997 at a 3–4 ms lag); channel order and labels are consistent between the two formats. |
| 4 | Labels, windows (10 s/5 s: 1690; 8 s/4 s: 2365), quality flags and subject-grouped splits (LOSO + GroupKFold5, zero overlap asserted) are built. |
| 5 | **The no-ML baselines are already strong.** PPG brachial-660 peak counting gets MAE **1.66 bpm** and the SCG (ACC) envelope spectrum **1.69 bpm**, versus 11.7 bpm for the B/A-mean baseline. Any ML model has to beat these. |

## 1. Environment

| Item | Value |
|---|---|
| venv | `mitchel_hr_research/.venv` (Python 3.12.10, 1.2 GB) · `00_admin/requirements.txt` (71 pinned packages) |
| Key versions | numpy 2.5.5 · **pandas 3.1.2** · scipy 1.18.1 · scikit-learn 1.9.1 · xgboost 3.4.1 · lightgbm 4.7.0 · catboost 1.2.10 · optuna 5.1.0 · shap 0.54.1 · neurokit2 0.3.0 · wfdb 6.1.0 · statsmodels 0.15.0 · pyarrow 26.0.1 |
| torch | not installed (as instructed) |
| Notes | The pipeline runs clean under `-W error::DeprecationWarning`. wfdb 6 deprecates `rdrecord`, so `read_record(layout="uniform")` is used. No chained assignment (pandas 3 copy-on-write). |

## 2. Code layout (`src/` package)

| Module | Role |
|---|---|
| `config.py` | Absolute paths, channel maps, final PPG identity, fs, `RANDOM_SEED=42`, paper Table 1, window/band settings |
| `io.py` | `load_record(id) -> (signals, meta)` on the WFDB 1 kHz axis (`(1)` duplicates never listed), `load_csv`, `clean_demographics`, WFDB-vs-CSV check |
| `dsp.py` | Zero-phase Butterworth (sosfiltfilt), polyphase downsampling, Hilbert envelope |
| `rpeaks.py` | 8–23 Hz band-pass + neurokit2 Elgendi on I/II/V3, majority vote (≥ 2/3 within ±50 ms) |
| `snr.py` | Paper Eq. 1 median-beat SNR + PPG identity test |
| `qc.py` | `quality_flags.csv`, `labels_recording.parquet` |
| `windows.py` | `make_windows(win_s, step_s, min_beats)` |
| `splits.py` | `splits.json`, `load()`, `get_fold()` |
| `metrics.py` | **Single source of truth**: MAE, RMSE, R², MAPE, Pearson r, Bland–Altman bias and 95% LoA (self-tested on import) |
| `baselines.py` | Mean, status-mean and per-channel signal-processing HR, evaluated with LOSO |
| `run_phase1.py` | Run order: io → rpeaks → snr → qc → windows → splits → baselines |

⚠ Import as a package (`from src import io as sio`). Never put `src/` on `sys.path`, because `src/io.py` would shadow the stdlib `io`.

## 3. Loader and data checks

| Check | Result | Status |
|---|---|---|
| Demographics cleaning | 338 × 16 (`02_data/interim/demographics_clean.csv`). 8 junk `Unnamed` cols dropped. Stray cells in files 20/21 (subject 2: 5662/5666, 0, 0, 0, 42293, 26323, 50141, 31791) removed and logged in `demographics_stray_cells.json`; core values intact. Types cast; `status` is categorical [B, A] | ✅ |
| Integrity asserts | record id unique; prefix = subject; file stems = `<id>_<modality>` | ✅ |
| WFDB stems | 1352 usable (338 × 4); 8 `(1)` duplicate stems (16 files) ignored | ✅ |
| WFDB lengths | All 4 modalities equal length in 338/338 records; 28,501–29,997 samples | ✅ |
| WFDB vs CSV (records 1_10-09-54, 10_18-12-33, 12_19-33-30; CSV interpolated to 1 kHz) | Same-label r: ECG 1.000000, ACC 0.999998, PCG 0.999893, PPG 0.999700, best lag 3–4 ms. Best-matching WFDB channel = same label in **30/30**. Max r with a different channel: ECG 0.983, PPG 0.978 | ✅ order and labels identical across formats |
| `hr_interval_results` 339 vs 338 | **No record is extra or duplicated.** 338 per-record `*_hr.csv` files match Demographics 1:1. The 339th file is `hr_interval_all_records.csv` (the combined table: 17,517 rows = sum of the per-record files, 338 records), byte-identical to the copy in `hr_analysis_results/` | ✅ explained |

Note: the WFDB-vs-CSV check confirms that the two formats agree with each other. It cannot test whether the original wavelength tags are right, because both formats carry the same tags. That is what §4 tests.

## 4. R peaks and label reproduction (`05_results/tables/label_check.csv`)

Method: zero-phase Butterworth 8–23 Hz (order 2 per pass) → `nk.ecg_findpeaks(method="elgendi2010")` on leads I, II, V3 (1 kHz) → clusters within ±50 ms with ≥ 2 leads → position = median of members → median HR = 60 / median RR.

| Metric | Value |
|---|---|
| MAE vs Demographics median HR | **0.191 bpm** (bias −0.04, SD 0.32) |
| Max abs error | 3.19 bpm |
| Within 0.5 / 1 / 2 bpm | 94.4% / 99.4% / 99.4% |
| Consensus beats | 17,727 (paper: 17,816; prior pipeline: 17,855) |
| Cross-check vs prior `hr_median` (not an input) | MAE 0.16 bpm (prior vs official: 0.17) |

| Record > 2 bpm | Official | Reproduced | Error | 3-lead agreement | Note |
|---|---|---|---|---|---|
| 13_20-12-30 | 140.8 | 137.6 | −3.19 | 36% | Also the prior pipeline's only "meragukan" (doubtful) record |
| 31_11-31-14 | 157.5 | 155.0 | −2.46 | 64% | Missed-beat suspect (max RR / median RR > 1.6) |

Tried and rejected: refining peaks on a combined 3-lead energy signal (MAE 0.200, worse), so the paper-faithful consensus is kept.

## 5. Channel SNR and PPG identity (`snr_validation.csv`, `snr_ppg_identity.csv`)

Implemented Eq. 1: HP 1 Hz; beats (Rᵢ − 0.15 RRmed, Rᵢ + 0.8 RRmed); median beat M; M_hb = M·max(S_hb)/max(M); SNR_hb = ΣM_hb² / Σ(S_hb − M_hb)². The paper's text is ambiguous about the dB convention, so two are reported: "lin" = 10·log₁₀(mean SNR_hb) and "dbavg" = mean of 10·log₁₀ SNR_hb.

| Channel (canonical) | CSV/WFDB header | Paper label | Ours dbavg (dB) | Ours lin (dB) | Paper (dB) |
|---|---|---|---|---|---|
| ecg_I | lead_I / I | ECG I | 9.7 ± 3.8 | 10.1 | 8.8 ± 3.5 |
| ecg_II | lead_II / II | ECG II | 12.2 ± 3.8 | 12.6 | 10.9 ± 3.6 |
| ecg_V3 | v3 / V3 | ECG V3 | 14.9 ± 3.4 | 15.7 | 12.8 ± 3.5 |
| ecg_V4 | v4 / V4 | ECG V4 | 15.8 ± 3.4 | 16.7 | 13.5 ± 3.1 |
| **ppg_car660** | **carotid_880nm** | PPG11 (660) | 12.6 ± 5.0 | 14.5 | 10.2 ± 5.4 |
| **ppg_car880** | **carotid_660nm** | PPG12 (880) | 9.4 ± 5.0 | 11.0 | 7.3 ± 5.3 |
| **ppg_bra660** | **brachial_880nm** | PPG21 (660) | 12.4 ± 4.1 | 13.8 | 10.3 ± 4.7 |
| **ppg_bra880** | **brachial_660nm** | PPG22 (880) | 8.1 ± 3.8 | 9.3 | 6.2 ± 4.2 |
| acc_z | az | ACC | 4.9 ± 2.7 | 5.6 | 4.6 ± 2.6 |
| pcg | pcg | PCG | 3.5 ± 2.1 | 4.2 | 3.1 ± 2.1 |

- **Agreement with the paper:** across the 10 channels r = 0.990 (dbavg), but there is a systematic offset of +1.6 dB (+0.3 for ACC/PCG, up to +2.4 for PPG). The rank order is identical, and so are the HR-band trends: SNR falls with HR for ECG/PPG/ACC and stays flat for PCG. The offset is probably an unstated implementation detail (filter order, original vs resampled axis). It does not affect the conclusions below.
- **PPG identity test** (by column position, with an offset-invariant score):

| Site | SNR 1st − 2nd column | Paper 660 − 880 | RMSE of difference if header correct | RMSE if swapped | Band-profile r (1st vs paper 660) |
|---|---|---|---|---|---|
| Carotid | +3.2 dB | +2.9 dB | 5.6 dB | **0.37 dB** | 0.994 |
| Brachial | +4.3 dB | +4.1 dB | 7.8 dB | **0.18 dB** | 0.989 |

- **Final statement:** at each site, the **1st column (header "880nm") = 660 nm (red)** and the **2nd column (header "660nm") = 880 nm (near-IR)**. Supporting evidence:
  - The paper's column listing order also puts 660 nm first (PPG11 = carotid 660 nm).
  - In every baseline (§9), the "660" channels beat the "880" channels.
  - The final naming is recorded in `config.PPG_IDENTITY`, with the raw header kept for traceability.

## 6. Label tables (`02_data/processed/`)

| File | Rows | Content |
|---|---|---|
| `labels_recording.parquet` | 338 | record_id, subject, status, **median_hr (official)**, hr_repro, label_err, frac_3votes, max_rr_ratio, rec_index_in_subject, n_flags, 8 `flag_*` columns |
| `labels_win10s5.parquet` | 1690 (5 per recording) | window_id, record_id, subject, status, start/end sample, n_beats, **label_hr = 60/median RR inside the window**, rr_cv, max_rr_ratio, valid, end_aligned |
| `labels_win8s4.parquet` | 2365 (6–7 per recording) | same |

| Window stats | win10s5 | win8s4 |
|---|---|---|
| Valid (min_beats = 5) | 1690/1690 | 2365/2365 |
| Per subject min / median / max | 25 / 52.5 / 100 | 35 / 73.5 / 140 |
| HR mean ± SD | 105.9 ± 20.0 | 105.8 ± 19.9 |
| HR min / p5 / median / p95 / max | 55.2 / 74.6 / 105.8 / 143.0 / 180.7 | 55.2 / 75.1 / 105.8 / 142.9 / 181.3 |
| B / A windows | 480 / 1210 | 672 / 1693 |
| Median within-recording label SD | 1.58 bpm | 1.83 bpm |
| Missed-beat suspects (max RR > 1.6 × median) | 7 | 9 |

HR bands (win10s5): ≤ 90: 343 · 90–110: 685 · 110–130: 479 · 130–150: 127 · > 150: 56 windows (the high-HR end is sparse).
**Decision taken:** WFDB records are < 30 s (28,501–29,997 samples), so the regular grid left the last ~5 s unused. One **end-aligned** final window is added per recording when the uncovered tail is ≥ 1 s (flag `end_aligned`). Window boundaries are fixed in time, never snapped to R peaks, so they carry no RR information.

## 7. Quality flags (`02_data/interim/quality_flags.csv`): flagged, nothing dropped

| Flag | n rec | Records |
|---|---|---|
| CSV gap (Δt > 3× median, any sensor) | 11 | 6_11-05-07, 19_14-50-13, 19_14-51-47, 19_14-53-24, 19_14-55-09, 19_15-05-30, 20_15-29-10, 20_15-30-11, 20_15-38-38, 28_11-59-50, 32_12-06-06 |
| Backward timestamps (CSV) | 1 | 6_11-05-07 (ECG, 4 samples) |
| Short (< 29.5 s) | 1 | 10_18-34-40 (28.5 s) |
| Subject-19 gap files | 5 | 19_14-50-13, 19_14-51-47, 19_14-53-24, 19_14-55-09, 19_15-05-30 |
| Label error > 2 bpm | 2 | 13_20-12-30, 31_11-31-14 |
| Low 3-lead vote agreement (< 80%) | 36 | 29 A / 7 B; subject 1 accounts for 10 |
| Missed-beat suspect | 5 | 1_10-25-13, 3_10-21-32, 5_09-07-48, 30_10-29-17, 31_11-31-14 |

Flags per recording: 0 → 288, 1 → 40, 2 → 8, 3 → 1, 4 → 1. The file also holds per-sensor gap counts, max gap, CSV durations and SNR per channel.

## 8. CV splits (`02_data/processed/splits.json`)

| Level | LOSO (32 folds) test size | GroupKFold(5, shuffle, seed 42) test size |
|---|---|---|
| recording (338) | 5–20 | 58–79 |
| window_win10s5 (1690) | 25–100 | 290–395 |
| window_win8s4 (2365) | 35–140 | 406–553 |

- The subject → fold assignment is computed once and shared by all levels. GroupKFold folds: {9,10,16,18,25,30,31} · {1,5,6,13,14,17,26} · {2,3,4,12,24,27} · {19,21,22,23,28,32} · {7,8,11,15,20,29}.
- Asserts passed for every fold: zero subject overlap between train and test; each id appears in exactly one test fold; train + test = all.

## 9. Baselines (LOSO; `05_results/tables/baselines.csv`)

Recording level targets the official median HR (n = 338). Window level targets the 10-s window label (n = 1690). Signal-processing methods (c) have no trainable parameters. Their pre-processing is: downsample to 100 Hz, band-pass 0.7–3.5 Hz, then Welch (≤ 8 s segments, NFFT 16384) for the dominant frequency, or `find_peaks` (distance 0.28 s, prominence 0.3·SD) for peak counting. `welch_env_*` first takes a Hilbert envelope (PCG 25–150 Hz, ACC 10–40 Hz); it was added because raw PCG/SCG carries no 0.7–3.5 Hz cardiac component.

| Method | Rec MAE | Rec RMSE | Rec R² | Rec r | Rec BA bias [LoA] | MAE B / A | Win10 MAE | Win10 RMSE | Win10 r |
|---|---|---|---|---|---|---|---|---|---|
| a) mean (train) | 15.15 | 19.99 | −0.01 | −0.45* | 0.0 [−39.3, 39.2] | 19.3 / 13.5 | 15.23 | 20.14 | −0.45* |
| b) mean per B/A (train) | 11.69 | 15.93 | 0.36 | 0.60 | 0.0 [−31.3, 31.3] | 9.3 / 12.6 | 11.80 | 16.07 | 0.60 |
| **peaks ppg_bra660** | **1.66** | 7.61 | **0.85** | 0.93 | −0.9 [−15.8, 13.9] | 0.8 / 2.0 | **1.72** | 6.68 | 0.94 |
| **welch_env acc_z** | **1.69** | 9.43 | 0.77 | 0.90 | 0.9 [−17.6, 19.3] | 2.5 / 1.4 | 2.70 | 11.35 | 0.86 |
| peaks ppg_car660 | 2.81 | 9.40 | 0.78 | 0.89 | −2.2 | 1.0 / 3.5 | 2.91 | 9.27 | 0.89 |
| peaks ppg_bra880 | 4.25 | 13.54 | 0.54 | 0.76 | −2.0 | 3.4 / 4.6 | 4.41 | 12.81 | 0.79 |
| welch ppg_bra660 | 4.88 | 18.33 | 0.15 | 0.64 | −4.6 | 1.2 / 6.3 | 4.74 | 17.01 | 0.68 |
| peaks ppg_car880 | 5.58 | 16.00 | 0.35 | 0.72 | −5.0 | 1.1 / 7.4 | 5.06 | 14.02 | 0.77 |
| welch_env pcg | 5.87 | 21.49 | −0.17 | 0.60 | +5.1 | 11.3 / 3.7 | 7.65 | 23.86 | 0.54 |
| welch ppg_car660 | 7.70 | 23.67 | −0.42 | 0.46 | −7.5 | 1.8 / 10.0 | 7.04 | 21.91 | 0.52 |
| welch ecg_V3 | 8.81 | 25.73 | −0.68 | 0.50 | −3.0 | 10.7 / 8.1 | 9.64 | 26.38 | 0.47 |
| welch ppg_bra880 | 9.93 | 26.87 | −0.83 | 0.39 | −9.0 | 1.8 / 13.2 | 9.40 | 24.73 | 0.47 |
| welch ppg_car880 | 11.31 | 27.97 | −0.98 | 0.34 | −11.1 | 2.3 / 14.9 | 10.59 | 26.32 | 0.40 |
| welch ecg_II | 12.83 | 32.54 | −1.68 | 0.33 | +6.5 | 22.3 / 9.1 | 16.18 | 36.12 | 0.27 |
| welch ecg_I | 17.15 | 39.09 | −2.87 | 0.25 | +6.2 | 14.7 / 18.1 | 20.48 | 42.14 | 0.19 |
| welch ecg_V4 | 18.22 | 38.71 | −2.80 | 0.20 | −1.2 | 18.9 / 18.0 | 18.30 | 38.56 | 0.20 |
| welch acc_z (raw) | 31.98 | 47.05 | −4.61 | −0.18 | −27.2 | 16.4 / 38.2 | 33.58 | 47.16 | −0.18 |
| welch pcg (raw) | 68.16 | 77.23 | −14.1 | −0.16 | +62.3 | 87.2 / 60.6 | 65.11 | 74.98 | −0.16 |

*Coverage is 100% for every method, except PPG carotid peak counting at window level (1689/1690).*

Reading the table:
1. **Errors are heavy-tailed.** MAE is about 1.7 bpm, but the LoA spans about ±15 bpm and RMSE is 4–5× MAE: most recordings are near-perfect and a few fail badly (harmonic or half-rate locking, mostly after running). That tail is where ML and sensor fusion can add value.
2. *The negative r of the global-mean baseline is a known LOSO artefact: leaving out a high-HR subject lowers the training mean.
3. Welch on ECG is poor because the spectrum of the QRS train is dominated by harmonics. Raw PCG/ACC fail outright in this band, and their envelope variants work.
4. The 660 nm channels beat the 880 nm channels in every method (consistent with §5).

## 10. Checks: passed / failed

| Check | Status |
|---|---|
| venv + 19 requested packages, no torch, requirements frozen | ✅ |
| All work confined to `mitchel_hr_research/`; supervisor files untouched | ✅ |
| `(1)` duplicates excluded from every listing | ✅ |
| WFDB ↔ CSV channel order and labels consistent (30/30) | ✅ |
| Label reproduction MAE < 0.5 bpm | ✅ 0.19 |
| All recordings within 2 bpm | ❌ 2 recordings (flagged, not dropped) |
| SNR rank order and HR trends vs paper Table 1 | ✅ (r 0.99) |
| SNR absolute values vs paper | ⚠ +1.6 dB systematic offset |
| PPG wavelength identity resolved | ✅ header tags swapped |
| Zero subject overlap, every fold, every level | ✅ asserted |
| Metrics self-test | ✅ |
| Deprecation-clean (pandas 3 / wfdb 6) | ✅ |

## 11. Anomalies and decisions still open

| # | Issue | Proposed default |
|---|---|---|
| 1 | **Is ECG an allowed input?** The label comes from ECG R peaks, so ECG-based models are near-trivial | Report "with ECG" and "ECG-free" subsets separately; the headline result is ECG-free |
| 2 | PPG header wavelength tags swapped (§5) | Use the canonical names; ask the supervisor whether to confirm with the dataset authors (contact in README) |
| 3 | SNR +1.6 dB offset vs the paper | Accept; it only affects absolute values, not the identity test or rankings |
| 4 | Label for window-level models | Use our consensus R-peak label (validated at 0.19 bpm); the recording level keeps the official Demographics label |
| 5 | Keep the 2 records with label error > 2 bpm and the 36 low-agreement records? | Keep everything; run sensitivity analyses excluding `n_flags > 0` |
| 6 | End-aligned final window (§6) | Keep; the `end_aligned` flag allows exclusion |
| 7 | `min_beats = 5` never binds (all windows valid) | Keep; it matters only if shorter windows are tried |
| 8 | Primary evaluation level: recording (n = 338, official label) or 10-s window | Primary = window level under LOSO, scored on pooled windows **and** aggregated per recording |
| 9 | Baseline (c) windows were cut from a whole-record filtered signal (filter context only, no label information) | Phase 2 features: filter per window or use causal filters if deployment realism matters |
| 10 | High-HR data is sparse (56 windows > 150 bpm, from few subjects) | Report error by HR band; consider stratified diagnostics |
| 11 | The bar for ML is MAE ≈ 1.7 bpm (no-ML PPG/SCG) | Phase 2 targets the error tail (RMSE, LoA, A-status, > 130 bpm), not just MAE |
| 12 | "Every sensor combination" = 15 subsets of 4 sensors (1023 over 10 channels) | Use nested subject-grouped CV for selection; report all subsets, with correction for multiple comparisons |
