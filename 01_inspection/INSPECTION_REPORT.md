# Inspection Report: SensSmartTech HR-prediction repo

*Generated 2026-12-06. Read-only inspection: nothing outside `mitchel_hr_research/` was modified and no packages were installed.*
*Reproducible: `python mitchel_hr_research/01_inspection/inspect_data.py` (about 15 s) regenerates `auto_sections.md` (full table profiles), `waveform_inventory.csv` (1 row per recording × sensor) and `recording_inventory.csv`.*

## TL;DR

| # | Finding |
|---|---|
| 1 | Raw data is complete and intact: **338 recordings × 4 sensors**, 32 subjects, and **all 4060 SHA256 checksums match**. |
| 2 | **No code exists** (.py/.ipynb/.m/.R): 0 files. Prior work exists only as outputs: filtered waveforms, ECG R-peak/HR tables, and 3-beat segment split files. |
| 3 | **No ML feature table exists.** Every sensor feature has to be extracted from the waveforms. |
| 4 | The target is defined from **ECG R-peaks** (paper: Elgendi detector, inverse of the median RR). Any ECG-derived HR/RR/peak-count column is effectively the target. `hr_summary.hr_median` gives r = 0.9999 and MAE 0.17 bpm. |
| 5 | **Both existing splits leak subjects.** In the 80/20 manifest, all 32 subjects appear in both train and test. In `model_split`, subject 27 is split across train, validation and test, and validation is a record-level split. |
| 6 | In the segment file, `target_hr_mean_bpm = 180 / duration_s` exactly, so `duration_s` and `*_samples` are perfect leakage (Spearman = −1.000). |

---

## 1. Workspace (Step 1)

Created `mitchel_hr_research/`, which did not exist before, with `00_admin/ 01_inspection/ 02_data/{interim,processed}/ 03_features/ 04_experiments/ 05_results/{tables,figures,models}/ 06_reports/ src/ notebooks/ logs/` and `README.md`.
**The repo is not a git repository**, so no `.gitignore` was added (per the instructions).

## 2. Repository map (Step 2)

Total size is about 1.6 GB. Git: **none** (no branch, no commits).

```
ECG Jantung (3rd research)/
├── README.txt                 1.7 KB  PhysioNet dataset readme
├── LICENSE.txt               14.8 KB  CC BY 4.0
├── RECORDS                   28.0 KB  1352 lines (WFDB/<rec>_<sensor>)
├── SHA256SUMS.txt           362.8 KB  4060 checksums (CSV/, WFDB/, root files)
├── Demographics.csv          50.4 KB  official reference table (target)
├── senssmarttech_recording_manifest_80_20.csv   48.1 KB  [prior work; mtime 2026-12-06 07:43]
├── model_split_train_validation_test.csv       804.2 KB  [prior work; mtime 2026-12-06 07:43]
├── CSV/                     1352 × .csv, 391 MB   e.g. 10_18-12-33_ecg.csv, 10_18-12-33_ppg.csv, 10_18-12-33_pcg.csv
├── WFDB/                    1360 × .dat 394 MB + 1360 × .hea 1.4 MB   e.g. 10_18-12-33_ecg.dat/.hea, 10_18-12-33_acc.hea
├── preprocessed_csv/        1014 × .csv, 743 MB   e.g. 10_18-12-33_ecg_cleaned.csv, …_ppg_cleaned.csv, …_pcg_cleaned.csv
│   └── CD2_preprocessing_report/   batch_cleaning_summary.csv, dataset_validation.csv, filter_parameters.csv
├── hr_analysis_results/
│   ├── hr_summary_per_record.csv   89 KB
│   ├── hr_interval_all_records.csv 2.1 MB
│   ├── hr_per_peak_all_records.csv 2.4 MB
│   └── per_record/          338 × .csv, 2.9 MB   e.g. 10_18-12-33_hr_per_peak.csv
├── hr_interval_results/     339 × .csv, 4.6 MB   e.g. 10_18-12-33_hr.csv (+ duplicate hr_interval_all_records.csv)
├── Papers/s41597-025-05781-4.pdf   2.7 MB
└── mitchel_hr_research/     (new)
```

## 3. Data inventory (Step 3)

### 3.1 Files and formats

| Path | Format | Rows × cols | Grain | Key(s) |
|---|---|---|---|---|
| `Demographics.csv` | CSV (title row + header, 48 raw cols, 22 non-empty after cleaning) | 338 × 14 useful | recording | `File number`, `Subject number`, `ECG` (→ recording id) |
| `senssmarttech_recording_manifest_80_20.csv` | CSV | 338 × 15 | recording | `recording_id` |
| `model_split_train_validation_test.csv` | CSV | 5716 × 18 | 3-beat segment | `segment_id`, `recording_id` |
| `hr_analysis_results/hr_summary_per_record.csv` | CSV | 338 × 22 | recording | `record` |
| `hr_analysis_results/hr_interval_all_records.csv` | CSV | 17517 × 12 | RR interval | `record` |
| `hr_analysis_results/hr_per_peak_all_records.csv` | CSV | 17855 × 14 | R peak | `record`, `beat_no` |
| `hr_analysis_results/per_record/*_hr_per_peak.csv` | CSV × 338 | ≈50 × 14 each | R peak | per-record split of the file above |
| `hr_interval_results/*_hr.csv` | CSV × 338 (+1 dup) | ≈50 × 10 each | RR interval | file name |
| `CSV/<rec>_{ecg,ppg,pcg,acc}.csv` | CSV, `t` in **ms** + channels | see §3.5 | sample | file name |
| `WFDB/<rec>_{…}.dat/.hea` | WFDB fmt 32, **resampled to 1 kHz**, common axis | 28501–29997 samples | sample | file name |
| `preprocessed_csv/<rec>_{ecg,ppg,pcg}_cleaned.csv` | CSV, same `t` and shape as raw (no ACC) | = raw | sample | file name |
| `CD2_preprocessing_report/*.csv` | CSV | 1014 × 5, 1014 × 6, 3 × 5 | file | `filename` |

None found: xlsx, parquet, mat, npy, pkl, joblib, json.

### 3.2 Tabular profiles (summary; full profiles and first-3-rows in `auto_sections.md`)

| Table | dtypes | Missing (non-zero cols only) | Dup rows |
|---|---|---|---|
| Demographics (cleaned) | 15 float, 7 str | 8 stray `Unnamed:*` cols: 336/338 NaN (see Open Q #6) | 0 |
| manifest_80_20 | 8 str, 5 int, 2 float | none | 0 |
| model_split segments | 6 int, 5 str, 4 float, 3 bool | none | 0 |
| hr_summary_per_record | 13 float, 5 int, 3 str, 1 bool | none | 0 |
| hr_interval_all_records | 5 float, 3 str, 3 bool, 1 int | `HR_clean_bpm` 72 | 0 |
| hr_per_peak_all_records | 5 float, 3 str, 3 int, 3 bool | `rr_prev_s` 338, `hr_bpm` 338 (first beat), `hr_clean_bpm` 410, `beat_corr` 109 | 0 |
| batch_cleaning_summary / dataset_validation | str/int/bool | none; 1014/1014 `success` / `OK` | 0 |

**First 3 rows, Demographics (target table):**

| File number | Subject number | Recording time | Gender | Age | Height | Weight | BMI | ECG | … | B/A | Median HR (bpm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 10:09:54 | M | 53 | 175 | 88 | 28.73 | 1_10-09-54_ecg | … | B | 91.2 |
| 2 | 1 | 10:11:48 | M | 53 | 175 | 88 | 28.73 | 1_10-11-48_ecg | … | B | 90.1 |
| 3 | 1 | 10:12:41 | M | 53 | 175 | 88 | 28.73 | 1_10-12-41_ecg | … | B | 92.9 |

**Glossary for Indonesian column names in prior outputs:** `baik` = good, `meragukan` = doubtful, `janggal` = odd/abnormal, `dikoreksi` = corrected, `durasi` = duration, `awal`/`berikutnya` = start/next, `diperbaiki` = repaired, `jumlah_sampel_sama` = same sample count, `kolom_sama` = same columns, `tanpa_nan_inf` = no NaN/Inf, `Modalitas`/`Jenis`/`Orde` = modality/type/order.

### 3.3 Role of key columns

| Role | Column(s) |
|---|---|
| **Target** | `Demographics."Median heart rate (bpm)"` (also copied into the manifest). Segment-level alternative: `model_split.target_hr_mean_bpm` |
| Subject ID | `Subject number` (= prefix of recording id), `subject`, `hr_summary.subject` |
| Recording ID | `<subject>_<hh-mm-ss>`, e.g. `10_18-12-33`. Demographics `ECG`/`PPG`/`PCG`/`ACC` hold the file stems |
| Activity status | `Before (B)  / after (A) activity` (**two spaces** before `/` in the raw header) |
| Demographics | `Gender`, `Age (year)`, `Height (cm)`, `Weight (kg)`, `Body-mass index`. All constant within subject; BMI recomputes to within 0.005 |
| Time | `Recording time (hh:mm:ss)`. Order within subject captures recovery dynamics after running |

### 3.4 Feature-column → sensor map

There is **no engineered feature table**. The map below covers every signal or derived column that exists.

| Sensor | Channel(s) (CSV header) | n cols | Where | Example columns |
|---|---|---|---|---|
| ECG | lead I, II, V3, V4 | 4 | CSV/WFDB/preprocessed `_ecg` | `lead_I`, `lead_II`, `v3`, `v4` |
| PPG carotid | 880 nm, 660 nm | 2 | CSV/WFDB/preprocessed `_ppg` | `carotid_880nm`, `carotid_660nm` |
| PPG brachial | 880 nm, 660 nm | 2 | CSV/WFDB/preprocessed `_ppg` | `brachial_880nm`, `brachial_660nm` |
| PCG | apex/sternum microphone | 1 | CSV/WFDB/preprocessed `_pcg` | `pcg` |
| ACC (SCG) | Z axis | 1 | CSV/WFDB `_acc` only (**no preprocessed ACC**) | `az` |
| ECG-derived (prior pipeline) | best lead (lead_II 316, lead_I 8, v4 8, v3 6) | 18 | `hr_summary` | `hr_mean`, `hr_median`, `n_peaks`, `sdnn_ms`, `snr`, `score_lead_*` |
| ECG-derived per beat | — | ~10 | `hr_interval_*`, `hr_per_peak_*` | `RR_interval_s`, `HR_bpm`, `r_time_s`, `beat_corr` |
| Segment meta (ECG R-peak based) | — | 9 | `model_split` | `duration_s`, `ECG_samples`, `PCG_samples`, `PPG_samples` |
| Demographic / meta | — | 7 | Demographics | `Age (year)`, `Gender`, `Body-mass index`, B/A |

Unmapped columns: the 8 `Unnamed:*` columns in Demographics (stray numbers in 2 rows, see Open Q #6). The PPG channel → `PPG11/12/21/22` naming is **ambiguous** (Open Q #3).

### 3.5 Raw waveforms (CSV, original acquisition times; `t` in ms)

| Sensor | Files | Nominal fs | **Measured fs** (median Δt) | Effective fs range | Rows (min–max) | Duration s (min/med/max) | Files with gaps (Δt > 3× median) | NaN files |
|---|---|---|---|---|---|---|---|---|
| ECG | 338 | 500 | **500.0** | 496.6–500.6 | 14260–15018 | 28.51 / 30.0 / 30.0 | 8 (1 non-monotonic) | 0 |
| PPG | 338 | 100 | **100.0** | 100.5–101.2 | 2884–3035 | 28.50 / 29.99 / 30.0 | 5 | 0 |
| PCG | 338 | 1000 | **1000.0** | 997.7–999.9 | 28510–29998 | 28.51 / 30.0 / 30.0 | 2 | 0 |
| ACC | 338 | 500 | **505.05** (Δt ≈ 1.98 ms) | 502.7–505.8 | 14420–15173 | 28.51 / 30.0 / 30.0 | 5 | 0 |

- **All 4 sensors are present for 338/338 recordings** in both CSV and WFDB. Preprocessed ECG/PPG/PCG: 1014/1014, with identical row counts and time axis to raw.
- WFDB headers: all fs = 1000 Hz, 28501–29997 samples. ECG gain 6990.5/mV, PPG 100/au, PCG 36.4/mV, ACC 327.68/g. No flat channels.
- Sensor start offsets are small: median t0 is ECG 1 ms, PPG 3 ms, PCG 0 ms, ACC 3 ms (max 9.9 ms).
- Recordings per subject: min 5, median 10.5, max 20 (B 1–4, A 3–16 per subject; every subject has both B and A).
- Prior filtering (`filter_parameters.csv`): ECG 4th-order Butterworth HP 0.5 Hz; PCG BP 20–400 Hz; PPG BP 0.5–8 Hz.

### 3.6 How the "datasets" relate

| Pair | Shared key | 1:1? | Same order? | Notes |
|---|---|---|---|---|
| Demographics ↔ manifest | recording id / File number | **yes** (338 ↔ 338) | **yes** | All shared columns are numerically 100% identical; the manifest is a cleaned copy plus file names plus `split` |
| Demographics ↔ hr_summary | `record` | yes | no (sorted as strings: `10_…` first) | ECG-derived, see leakage |
| Demographics ↔ segments | `recording_id` | 1:N (9–28 segs/rec, median 17) | — | Segments cover 25.8–29.9 s of each recording |
| CSV ↔ WFDB ↔ preprocessed | file stem | yes (WFDB has 2 extra duplicate records) | — | WFDB is resampled to 1 kHz; CSV and preprocessed share the native sampling |
| hr_per_peak ↔ hr_interval | `record` | 17855 peaks = 17517 intervals + 338 first beats | — | The paper reports 17816 beats (diff +39) |

### 3.7 Target statistics (`Median heart rate (bpm)`)

| Group | n | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|---|
| All | 338 | 105.9 | 19.9 | 58.4 | 106.4 | 172.9 |
| B (before) | 96 | 86.7 | 11.4 | 58.4 | 88.2 | 107.1 |
| A (after) | 242 | 113.5 | 17.2 | 74.3 | 111.1 | 172.9 |

- 32 unique subjects (18 F / 14 M; 199 F-recordings, 139 M-recordings). Recordings per subject: 5 / 10.5 / 20 (min/median/max).
- Within-subject HR range (max − min): median 63.5 bpm, so most variance is **within** subject.
- Segment target `target_hr_mean_bpm`: n = 5716, mean 109.8, std 20.7, range 53.6–182.1.

### 3.8 Correlation with the target (recording level, descriptive only)

Candidate columns: demographics/meta plus the 18 numeric `hr_summary` columns (`hrsum__`). No waveform features exist yet.

| Rank | Feature | Source | Pearson r | Spearman ρ |
|---|---|---|---|---|
| 1 | hrsum__hr_median | ECG-derived | 1.000 | 1.000 |
| 2 | hrsum__hr_mean | ECG-derived | 0.999 | 0.999 |
| 3 | hrsum__n_peaks | ECG-derived | 0.998 | 0.997 |
| 4 | hrsum__n_hr_valid | ECG-derived | 0.980 | 0.978 |
| 5 | hrsum__hr_max | ECG-derived | 0.932 | 0.936 |
| 6 | hrsum__hr_min | ECG-derived | 0.921 | 0.925 |
| 7 | activity_A (B=0/A=1) | meta | 0.610 | 0.668 |
| 8 | hrsum__snr | ECG-derived | −0.607 | −0.646 |
| 9 | hrsum__sdnn_ms | ECG-derived | −0.441 | −0.464 |
| 10 | hrsum__corr_median | ECG-derived | −0.313 | −0.315 |
| 11 | rec_index_in_subject | meta | 0.217 | 0.337 |
| 12 | hrsum__reg_rr | ECG-derived | 0.148 | 0.095 |
| 13 | hrsum__n_rr_janggal | ECG-derived | −0.125 | −0.024 |
| 14 | hrsum__score_lead_II | ECG-derived | −0.105 | −0.286 |
| 15 | hrsum__n_r_dikoreksi | ECG-derived | 0.105 | 0.088 |

The Spearman top 15 is the same set, except that `score_v3` (ρ −0.374), `score_v4` (−0.361) and `score_lead_I` (−0.233) replace `reg_rr`, `n_rr_janggal` and `n_r_dikoreksi`.
**Non-ECG columns only:** activity_A ρ 0.668; rec_index_in_subject 0.337; BMI 0.116; time of day −0.104; weight 0.085; height 0.036; age 0.033; gender_M −0.025. Demographics on their own are near-useless for HR.

### 3.9 Leakage check

| Column(s) | Evidence | Verdict |
|---|---|---|
| `hr_summary.hr_median`, `hr_mean`, `n_peaks`, `n_hr_valid` | \|r\| ≥ 0.98; hr_median MAE 0.17 bpm, max diff 1.2 bpm vs target | **Target in disguise** |
| `hr_summary.hr_min/max`, `sdnn_ms`; all `RR_interval_s`, `HR_bpm`, `HR_clean_bpm`, `r_time_s`, `rr_prev_s` | RR / ECG-HR by construction | **Leakage** (do not use as features) |
| `model_split.duration_s`, `ECG_samples`, `PCG_samples`, `PPG_samples` | `target_hr_mean_bpm × duration_s / 60 = 3.000` for every segment; Spearman −1.000 | **Perfect leakage**: each segment is exactly 3 RR intervals |
| `model_split.target_hr_mean_bpm` (mean per rec) | r = 0.9988, MAE 0.52 bpm vs official target | Alternative target, not a feature |
| Segment boundaries themselves (`start_time_s`/`end_time_s`) | Placed on detected R peaks | Windows leak the RR rhythm. Use fixed-length windows instead |
| `hr_summary.snr` | ρ −0.65 | Indirect (noise increases after running); allowed only if computed from the input signals |

> Implication: the scientifically meaningful task is predicting HR **from PPG, PCG, ACC (and ECG morphology)** without reusing the ECG R-peak pipeline that defines the target. Any ECG-in-the-input model will trivially solve the task. Results should be reported separately for "with ECG" and "without ECG" sensor subsets.

## 4. Code and prior work (Step 4)

**Code files: none.** 0 `.py`, `.ipynb`, `.m`, `.R` files anywhere in the repo, so the scripts that produced the outputs below are not here.

| Prior-work output | Inferred purpose | Inputs → outputs | Models / CV / metrics |
|---|---|---|---|
| `preprocessed_csv/` + `CD2_preprocessing_report/` (mtime 2026-11-07) | Butterworth filtering of ECG/PCG/PPG; validation that shape, columns, timestamps and NaN status are preserved | `CSV/*` → `*_cleaned.csv` (1014 files, all `success`/`OK`) | none |
| `hr_analysis_results/` (mtime 2026-11-27) | ECG R-peak detection on the best lead (quality score per lead), RR outlier flags and correction, per-record HR summary | cleaned ECG → per-beat, per-interval and per-record tables | none. Status: 337 `baik`, 1 `meragukan` (`13_20-12-30`, 14 corrected R peaks); 1 record with `timestamp_diperbaiki=True` (`6_11-05-07`) |
| `hr_interval_results/` | Per-record RR/HR tables (subset of the above) | same | none |
| `senssmarttech_recording_manifest_80_20.csv` | 80/20 **record-level** split: 270 train / 68 test, about 2 test recordings per subject | Demographics + cleaned-file names | split only |
| `model_split_train_validation_test.csv` | 3-beat segments with split: train 3613 / validation 939 / test 1164 segments (216 / 54 / 68 recordings) | hr_per_peak + manifest | split only. Test = file numbers 271–338 (subjects 27–32); validation = random recordings of subjects 1–27 |
| Result files (metrics / models / figures) | **none found** | — | — |

**Supervisor / reference documents:**

| Document | Title | Summary of requirements / relevant content |
|---|---|---|
| `Papers/s41597-025-05781-4.pdf` (12 pp.) | Lazović et al., *"Synchronous post-exercise electrocardiogram, phonocardiogram, photoplethysmograms and seismocardiogram"*, Sci Data 12:1452 (2025) | (1) 338 × 30 s recordings from 32 healthy volunteers (18 F / 14 M, age 34.6 ± 9.1), HR 52–182 bpm via treadmill running; 96 B / 242 A; 36 recordings were already rejected for PPG quality or interruption. (2) **Median HR = 1 / median RR from Elgendi R-detection on leads I, II, V3 with a majority vote** (8–23 Hz filtered); R positions are not distributed. (3) 660 nm PPG has SNR > 10 dB, 880 nm is noisier; post-exercise signals contain motion artifacts and baseline wander from breathing. |
| `README.txt` | PhysioNet readme v1.0.0 | Describes the formats (CSV = original times; WFDB = 1 kHz common axis) and the dataset's own filtering (ECG LP 150 Hz plus 50/100/150 Hz notch; PPG mean removed). |
| `LICENSE.txt` | CC BY 4.0 | Attribution required. |

No instruction or requirement documents from the supervisor were found (no docx/pptx/txt/md beyond the above). The "test every sensor/feature combination" requirement comes only from the task brief.

## 5. Environment (Step 5)

| Item | Value |
|---|---|
| OS | Windows 11 Home Single Language 10.0.26300 |
| Python | 3.12.10 (MSC, 64-bit; Microsoft Store alias `python`) |
| CPU | Intel Core i7-13620H: 10 cores / 16 threads |
| RAM | 15.7 GB |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6 GB, driver 621.47 (CUDA 12.3 toolkit on PATH) |

| Package | Version | Package | Version |
|---|---|---|---|
| numpy | 2.4.6 | shap | 0.52.0 |
| pandas | **3.0.3** (string dtype default changed) | matplotlib | 3.11.0 |
| scipy | 1.17.1 | seaborn | 0.13.2 |
| scikit-learn | 1.8.0 | joblib | 1.5.3 |
| xgboost | 3.2.0 | pypdf, psutil | present (extra) |

**Missing (9 of 18 requested):** lightgbm, catboost, optuna, neurokit2, wfdb, statsmodels, plotly, torch, openpyxl. (psutil present.)
Notes: the WFDB format can be read without `wfdb` (fmt 32 is plain int32; headers parse easily), and the CSVs need nothing extra. Without `torch` there is no deep learning, and GPU use is limited to XGBoost's CUDA support.

## 6. Open questions / anomalies

| # | Issue | Detail | Suggested handling |
|---|---|---|---|
| 1 | **Subject leakage in both existing splits** | Manifest 80/20: all 32 subjects in train and test. `model_split`: subject 27 has 3 train + 1 validation + 11 test recordings; validation is record-level | Use **subject-grouped CV** (GroupKFold / LOSO on `Subject number`); do not reuse these splits for final numbers. Ask the supervisor whether record-level splits are intended |
| 2 | **Target defined from ECG** | `hr_summary` and segment durations reproduce the target almost exactly | Decide with the supervisor whether ECG is an allowed input. If yes, report ECG-free combinations separately |
| 3 | PPG channel naming / order | CSV header: `carotid_880nm, carotid_660nm, brachial_880nm, brachial_660nm`. The paper lists PPG11 = carotid **660**, PPG12 = carotid "**800**" nm (typo for 880) in the opposite order | Trust the CSV header names; avoid "PPG11/12" labels or confirm the mapping |
| 4 | Corrupt timestamps in `6_11-05-07_ecg.csv` | 4 samples (idx 13096–13099) run backwards 26206 → 19660 ms, then jump to 26216. The prior pipeline flagged `timestamp_diperbaiki=True` | Rebuild t from the sample index × 2 ms, or drop those samples |
| 5 | Short recording `10_18-34-40` | All 4 sensors are 28.5 s (vs about 30 s) | Fine for windowed features; note it in methods |
| 6 | Stray cells in Demographics | Rows for files 20–21 (subject 2) contain numbers in empty trailing columns (5662/5666, 0, 0, 0, 42293, 26323, 50141, 31791) | Ignore; read only the first 14 columns |
| 7 | Duplicate WFDB records | `26_15-52-07_*(1)` and `26_15-52-54_*(1)` (16 files) are byte-identical copies and not in SHA256SUMS | Ignore `*(1)*` files (likely browser re-download) |
| 8 | Duplicate file | `hr_interval_results/hr_interval_all_records.csv` is identical to the copy in `hr_analysis_results/` | Ignore |
| 9 | ACC effective rate ≈ 505 Hz, not 500 | Median Δt = 1.98 ms in all files; PPG effective ≈ 100.5–101 Hz | Resample on the actual `t` (or use WFDB's 1 kHz common axis), never assume nominal fs |
| 10 | Small acquisition gaps | 20 files: ECG 7 (≤ 34 ms), PPG 5 (≤ 38 ms), PCG 2 (64–68 ms), ACC 5 (≤ 30 ms). 13 of the 20 are from subject 19 and 4 from subject 20 | Interpolate on t; flag in QC |
| 11 | No preprocessed ACC | `preprocessed_csv` has ECG/PPG/PCG only | Filter ACC (SCG) yourself |
| 12 | Beat count | 17855 detected R peaks vs 17816 in the paper; 1 doubtful record (`13_20-12-30`) | Minor; just note it |
| 13 | Prior-work code missing | Cleaned files, HR tables and splits have no generating scripts. The two split files have mtime today (2026-12-06 07:43) | Ask the supervisor for the scripts or regenerate. Treat the outputs as unverified |
| 14 | Paper file naming differs | Paper says `##_time_mic.csv`; actual files are `_pcg.csv` | Cosmetic |
| 15 | Class imbalance B/A | 96 B vs 242 A; B covers only 58–107 bpm | Stratify or report error by B/A and by HR band |
| 16 | Small n | 338 recordings / 32 subjects; "every sensor/feature combination" over 4 sensors gives 15 sensor subsets (or 1023 over 10 channels) | Use nested, subject-grouped CV and correct for multiple comparisons; the risk of overfitting the model selection is high |
