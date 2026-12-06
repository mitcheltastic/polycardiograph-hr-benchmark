## AUTO: Tabular profiles
`Demographics.csv` raw grid: 403 lines x 48 cols (row 1 = title, row 2 = header, empty trailing rows/cols). Cleaned below.

#### `Demographics.csv (cleaned)`
- shape: **338 x 22**
- columns: `File number`, `Subject number`, `Recording time (hh:mm:ss)`, `Gender`, `Age (year)`, `Height (cm)`, `Weight (kg)`, `Body-mass index`, `ECG`, `PPG`, `PCG`, `ACC`, `Before (B) / after (A) activity`, `Median heart rate (bpm)`, `Unnamed: 26`, `Unnamed: 29`, `Unnamed: 32`, `Unnamed: 35`, `Unnamed: 38`, `Unnamed: 41`, `Unnamed: 44`, `Unnamed: 47`
- dtypes: {'float64': 15, 'str': 7}
- missing (non-zero): {'Unnamed: 26': np.int64(336), 'Unnamed: 29': np.int64(336), 'Unnamed: 32': np.int64(336), 'Unnamed: 35': np.int64(336), 'Unnamed: 38': np.int64(336), 'Unnamed: 41': np.int64(336), 'Unnamed: 44': np.int64(336), 'Unnamed: 47': np.int64(336)}
- duplicate rows: 0
- first 3 rows (first 9 of 22 cols):

| File number | Subject number | Recording time (hh:mm:ss) | Gender | Age (year) | Height (cm) | Weight (kg) | Body-mass index | ECG |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 1.0 | 10:09:54 | M | 53.0 | 175.0 | 88.0 | 28.73 | 1_10-09-54_ecg |
| 2.0 | 1.0 | 10:11:48 | M | 53.0 | 175.0 | 88.0 | 28.73 | 1_10-11-48_ecg |
| 3.0 | 1.0 | 10:12:41 | M | 53.0 | 175.0 | 88.0 | 28.73 | 1_10-12-41_ecg |

#### `senssmarttech_recording_manifest_80_20.csv`
- shape: **338 x 15**
- columns: `File number`, `Subject number`, `recording_id`, `Recording time (hh:mm:ss)`, `Before (B) / after (A) activity`, `Median heart rate (bpm)`, `ecg_cleaned_file`, `pcg_cleaned_file`, `ppg_cleaned_file`, `split`, `Gender`, `Age (year)`, `Height (cm)`, `Weight (kg)`, `Body-mass index`
- dtypes: {'str': 8, 'int64': 5, 'float64': 2}
- missing (non-zero): none
- duplicate rows: 0
- first 3 rows (first 9 of 15 cols):

| File number | Subject number | recording_id | Recording time (hh:mm:ss) | Before (B) / after (A) activity | Median heart rate (bpm) | ecg_cleaned_file | pcg_cleaned_file | ppg_cleaned_file |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1_10-09-54 | 10:09:54 | B | 91.2 | 1_10-09-54_ecg_cleaned | 1_10-09-54_pcg_cleaned | 1_10-09-54_ppg_cleaned |
| 2 | 1 | 1_10-11-48 | 10:11:48 | B | 90.1 | 1_10-11-48_ecg_cleaned | 1_10-11-48_pcg_cleaned | 1_10-11-48_ppg_cleaned |
| 3 | 1 | 1_10-12-41 | 10:12:41 | B | 92.9 | 1_10-12-41_ecg_cleaned | 1_10-12-41_pcg_cleaned | 1_10-12-41_ppg_cleaned |

#### `model_split_train_validation_test.csv`
- shape: **5716 x 18**
- columns: `segment_id`, `recording_id`, `subject`, `split`, `segment_number`, `start_time_s`, `end_time_s`, `duration_s`, `target_hr_mean_bpm`, `record_status`, `is_meragukan`, `rr_outlier_any`, `r_dikoreksi_any`, `ECG_samples`, `PCG_samples`, `PPG_samples`, `sample_index`, `model_split`
- dtypes: {'int64': 6, 'str': 5, 'float64': 4, 'bool': 3}
- missing (non-zero): none
- duplicate rows: 0
- first 3 rows (first 9 of 18 cols):

| segment_id | recording_id | subject | split | segment_number | start_time_s | end_time_s | duration_s | target_hr_mean_bpm |
|---|---|---|---|---|---|---|---|---|
| 1_10-09-54_seg001 | 1_10-09-54 | 1 | train | 1 | 0.046 | 2.043 | 1.997 | 90.137 |
| 1_10-09-54_seg002 | 1_10-09-54 | 1 | train | 2 | 2.043 | 4.012 | 1.969 | 91.418 |
| 1_10-09-54_seg003 | 1_10-09-54 | 1 | train | 3 | 4.012 | 5.971 | 1.959 | 91.885 |

#### `hr_analysis_results/hr_summary_per_record.csv`
- shape: **338 x 22**
- columns: `record`, `subject`, `lead_used`, `status`, `n_peaks`, `n_hr_valid`, `durasi_s`, `hr_mean`, `hr_median`, `hr_min`, `hr_max`, `sdnn_ms`, `reg_rr`, `corr_median`, `snr`, `n_rr_janggal`, `n_r_dikoreksi`, `score_lead_II`, `score_lead_I`, `score_v3`, `score_v4`, `timestamp_diperbaiki`
- dtypes: {'float64': 13, 'int64': 5, 'str': 3, 'bool': 1}
- missing (non-zero): none
- duplicate rows: 0
- first 3 rows (first 9 of 22 cols):

| record | subject | lead_used | status | n_peaks | n_hr_valid | durasi_s | hr_mean | hr_median |
|---|---|---|---|---|---|---|---|---|
| 10_18-12-33 | 10 | lead_II | baik | 50 | 49 | 29.996 | 100.335 | 99.792 |
| 10_18-13-23 | 10 | lead_II | baik | 48 | 47 | 29.991 | 98.614 | 99.784 |
| 10_18-14-33 | 10 | lead_II | baik | 45 | 44 | 29.998 | 91.747 | 88.72 |

#### `hr_analysis_results/hr_interval_all_records.csv`
- shape: **17517 x 12**
- columns: `record`, `subject`, `R_peak_awal`, `R_peak_berikutnya`, `RR_interval_s`, `HR_bpm`, `hr_valid`, `HR_clean_bpm`, `rr_outlier`, `r_dikoreksi`, `lead_used`, `record_status`
- dtypes: {'float64': 5, 'str': 3, 'bool': 3, 'int64': 1}
- missing (non-zero): {'HR_clean_bpm': np.int64(72)}
- duplicate rows: 0
- first 3 rows (first 9 of 12 cols):

| record | subject | R_peak_awal | R_peak_berikutnya | RR_interval_s | HR_bpm | hr_valid | HR_clean_bpm | rr_outlier |
|---|---|---|---|---|---|---|---|---|
| 10_18-12-33 | 10 | 0.094 | 0.589 | 0.495 | 121.114 | True | 121.114 | False |
| 10_18-12-33 | 10 | 0.589 | 1.236 | 0.647 | 92.707 | True | 92.707 | False |
| 10_18-12-33 | 10 | 1.236 | 1.868 | 0.631 | 95.057 | True | 95.057 | False |

#### `hr_analysis_results/hr_per_peak_all_records.csv`
- shape: **17855 x 14**
- columns: `record`, `subject`, `beat_no`, `r_sample`, `r_time_s`, `lead_used`, `rr_prev_s`, `hr_bpm`, `hr_valid`, `hr_clean_bpm`, `rr_outlier`, `r_dikoreksi`, `beat_corr`, `record_status`
- dtypes: {'float64': 5, 'str': 3, 'int64': 3, 'bool': 3}
- missing (non-zero): {'rr_prev_s': np.int64(338), 'hr_bpm': np.int64(338), 'hr_clean_bpm': np.int64(410), 'beat_corr': np.int64(109)}
- duplicate rows: 0
- first 3 rows (first 9 of 14 cols):

| record | subject | beat_no | r_sample | r_time_s | lead_used | rr_prev_s | hr_bpm | hr_valid |
|---|---|---|---|---|---|---|---|---|
| 10_18-12-33 | 10 | 1 | 46 | 0.094 | lead_II | nan | nan | False |
| 10_18-12-33 | 10 | 2 | 294 | 0.589 | lead_II | 0.495 | 121.114 | True |
| 10_18-12-33 | 10 | 3 | 618 | 1.236 | lead_II | 0.647 | 92.707 | True |

#### `CD2_preprocessing_report/batch_cleaning_summary.csv`
- shape: **1014 x 5**
- columns: `modality`, `filename`, `samples`, `channels`, `status`
- dtypes: {'str': 3, 'int64': 2}
- missing (non-zero): none
- duplicate rows: 0
- first 3 rows:

| modality | filename | samples | channels | status |
|---|---|---|---|---|
| ecg | 10_18-12-33_ecg_cleane | 15018 | 4 | success |
| ecg | 10_18-13-23_ecg_cleane | 15014 | 4 | success |
| ecg | 10_18-14-33_ecg_cleane | 15016 | 4 | success |

#### `CD2_preprocessing_report/dataset_validation.csv`
- shape: **1014 x 6**
- columns: `file`, `jumlah_sampel_sama`, `kolom_sama`, `timestamp_sama`, `tanpa_nan_inf`, `status`
- dtypes: {'bool': 4, 'str': 2}
- missing (non-zero): none
- duplicate rows: 0
- first 3 rows:

| file | jumlah_sampel_sama | kolom_sama | timestamp_sama | tanpa_nan_inf | status |
|---|---|---|---|---|---|
| 10_18-12-33_ecg_cleane | True | True | True | True | OK |
| 10_18-13-23_ecg_cleane | True | True | True | True | OK |
| 10_18-14-33_ecg_cleane | True | True | True | True | OK |

#### `CD2_preprocessing_report/filter_parameters.csv`
- shape: **3 x 5**
- columns: `Modalitas`, `Jenis Filter`, `Orde`, `Cutoff (Hz)`, `Sampling Rate (Hz)`
- dtypes: {'str': 3, 'int64': 2}
- missing (non-zero): none
- duplicate rows: 0
- first 3 rows:

| Modalitas | Jenis Filter | Orde | Cutoff (Hz) | Sampling Rate (Hz) |
|---|---|---|---|---|
| ECG | Butterworth High-pass | 4 | 0.5 | 500 |
| PCG | Butterworth Band-pass | 4 | 20–400 | 1000 |
| PPG | Butterworth Band-pass | 4 | 0.5–8 | 100 |

#### Categorical value counts
- demo gender: {'F': 199, 'M': 139}
- demo activity: {'A': 242, 'B': 96}
- manifest split: {'train': 270, 'test': 68}
- segments split: {'train': 4552, 'test': 1164}
- segments model_split: {'train': 3613, 'test': 1164, 'validation': 939}
- segments record_status: {'baik': 5694, 'meragukan': 22}
- segments is_meragukan: {False: 5687, True: 29}
- segments rr_outlier_any: {False: 5701, True: 15}
- segments r_dikoreksi_any: {False: 5711, True: 5}
- hr_summary status: {'baik': 337, 'meragukan': 1}
- hr_summary lead_used: {'lead_II': 316, 'lead_I': 8, 'v4': 8, 'v3': 6}
- hr_summary timestamp_diperbaiki: {False: 337, True: 1}
- batch_cleaning status: {'success': 1014}
- batch_cleaning modality: {'ecg': 338, 'pcg': 338, 'ppg': 338}
- dataset_validation status: {'OK': 1014}

## AUTO: Keys and joins
- unique recording ids: demo=338, manifest=338, hr_summary=338, segments=338
- demo vs manifest: missing_in_man=[], extra_in_man=[]
- demo vs hr_summary: missing=[], extra=[]
- demo vs segments: missing=[], extra=[]
- manifest same row order as demo: True
  - manifest `Subject number` equals demo: 100.0% of rows
  - manifest `Before (B) / after (A) activity` equals demo: 100.0% of rows
  - manifest `Median heart rate (bpm)` equals demo: 100.0% of rows
  - manifest `Gender` equals demo: 100.0% of rows
  - manifest `Age (year)` equals demo: 100.0% of rows
  - manifest `Height (cm)` equals demo: 100.0% of rows
  - manifest `Weight (kg)` equals demo: 100.0% of rows
  - manifest `Body-mass index` equals demo: 100.0% of rows
- manifest file numbers 1..338 contiguous: True
- demo file numbers 1..338 contiguous: True
- record-id prefix == Subject number: True

### Split integrity
- manifest (80/20): split counts {'train': 270, 'test': 68}; subjects in >1 split: 32 / 32
  - test subjects (32): [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
  - train subjects (32): [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
- segments: max distinct split per recording = {'split': 1, 'model_split': 1}
  - model_split=test: 1164 segs, 68 recs, subjects (6): [27, 28, 29, 30, 31, 32]
  - model_split=train: 3613 segs, 216 recs, subjects (27): [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
  - model_split=validation: 939 segs, 54 recs, subjects (25): [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27]
- subjects appearing in >1 model_split: 25
- crosstab segments split (rows) x model_split (cols):

| split | test | train | validation |
|---|---|---|---|
| test | 1164 | 0 | 0 |
| train | 0 | 3613 | 939 |

- segment `split` == manifest `split` per recording: 68.0%
- segments per recording: min=9, median=17.0, max=28, total=5716
- segment duration_s: min=0.988, median=1.658, max=3.359
- ECG_samples: min=495, median=830.0, max=1680
- PCG_samples: min=988, median=1658.0, max=3358
- PPG_samples: min=100, median=168.0, max=339

## AUTO: Target stats (`Median heart rate (bpm)`, recording level)
| group | n | mean | std | min | median | max |
|---|---|---|---|---|---|---|
| all | 338 | 105.9 | 19.9 | 58.4 | 106.4 | 172.9 |
| B (before) | 96 | 86.7 | 11.4 | 58.4 | 88.2 | 107.1 |
| A (after) | 242 | 113.5 | 17.2 | 74.3 | 111.1 | 172.9 |

- unique subjects: 32 (ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32])
- recordings per subject: min=5, median=10.5, max=20
- B per subject: min=1, max=4; A per subject: min=3, max=16
- subjects with no B: []; with no A: []
- within-subject HR range (max-min): median=63.5 bpm
- segment target_hr_mean_bpm: n=5716, mean=109.8, std=20.7, min=53.6, max=182.1, NaN=0
- demographic cols constant within subject (max nunique per subject): {'Gender': 1, 'Age (year)': 1, 'Height (cm)': 1, 'Weight (kg)': 1, 'Body-mass index': 1}
- BMI recomputed vs stored: max abs diff = 0.005

### Prior ECG-derived HR (hr_summary) vs official median HR
- hr_median vs target: r=0.9999, MAE=0.17 bpm, max|diff|=1.2 bpm, |diff|>5 bpm: 0 recs

| recording_id | Median heart rate (bpm) | hr_median | status | lead_used | n_rr_janggal | n_r_dikoreksi |
|---|---|---|---|---|---|---|
| 23_13-45-39 | 104.0 | 105.2 | baik | lead_II | 0 | 8 |
| 12_19-33-30 | 172.9 | 171.9 | baik | lead_II | 0 | 0 |
| 19_14-51-47 | 110.5 | 109.5 | baik | lead_II | 0 | 0 |
| 6_10-52-15 | 159.6 | 158.7 | baik | lead_II | 0 | 0 |
| 22_10-32-31 | 160.4 | 159.5 | baik | lead_II | 0 | 0 |

- mean(segment target) vs official median HR: r=0.9988, MAE=0.52 bpm

## AUTO: Correlation with target (recording level, descriptive)
### Top 15 by |Pearson|
| feature | source | pearson_r | spearman_rho |
|---|---|---|---|
| hrsum__hr_median | ECG-derived (prior HR pipeli | 1.0 | 1.0 |
| hrsum__hr_mean | ECG-derived (prior HR pipeli | 0.999 | 0.999 |
| hrsum__n_peaks | ECG-derived (prior HR pipeli | 0.998 | 0.997 |
| hrsum__n_hr_valid | ECG-derived (prior HR pipeli | 0.98 | 0.978 |
| hrsum__hr_max | ECG-derived (prior HR pipeli | 0.932 | 0.936 |
| hrsum__hr_min | ECG-derived (prior HR pipeli | 0.921 | 0.925 |
| activity_A | demographic/meta | 0.61 | 0.668 |
| hrsum__snr | ECG-derived (prior HR pipeli | -0.607 | -0.646 |
| hrsum__sdnn_ms | ECG-derived (prior HR pipeli | -0.441 | -0.464 |
| hrsum__corr_median | ECG-derived (prior HR pipeli | -0.313 | -0.315 |
| rec_index_in_subject | demographic/meta | 0.217 | 0.337 |
| hrsum__reg_rr | ECG-derived (prior HR pipeli | 0.148 | 0.095 |
| hrsum__n_rr_janggal | ECG-derived (prior HR pipeli | -0.125 | -0.024 |
| hrsum__score_lead_II | ECG-derived (prior HR pipeli | -0.105 | -0.286 |
| hrsum__n_r_dikoreksi | ECG-derived (prior HR pipeli | 0.105 | 0.088 |

### Top 15 by |Spearman|
| feature | source | spearman_rho | pearson_r |
|---|---|---|---|
| hrsum__hr_median | ECG-derived (prior HR pipeli | 1.0 | 1.0 |
| hrsum__hr_mean | ECG-derived (prior HR pipeli | 0.999 | 0.999 |
| hrsum__n_peaks | ECG-derived (prior HR pipeli | 0.997 | 0.998 |
| hrsum__n_hr_valid | ECG-derived (prior HR pipeli | 0.978 | 0.98 |
| hrsum__hr_max | ECG-derived (prior HR pipeli | 0.936 | 0.932 |
| hrsum__hr_min | ECG-derived (prior HR pipeli | 0.925 | 0.921 |
| activity_A | demographic/meta | 0.668 | 0.61 |
| hrsum__snr | ECG-derived (prior HR pipeli | -0.646 | -0.607 |
| hrsum__sdnn_ms | ECG-derived (prior HR pipeli | -0.464 | -0.441 |
| hrsum__score_v3 | ECG-derived (prior HR pipeli | -0.374 | -0.071 |
| hrsum__score_v4 | ECG-derived (prior HR pipeli | -0.361 | -0.032 |
| rec_index_in_subject | demographic/meta | 0.337 | 0.217 |
| hrsum__corr_median | ECG-derived (prior HR pipeli | -0.315 | -0.313 |
| hrsum__score_lead_II | ECG-derived (prior HR pipeli | -0.286 | -0.105 |
| hrsum__score_lead_I | ECG-derived (prior HR pipeli | -0.233 | 0.003 |

### Non-ECG-derived columns only
| feature | pearson_r | spearman_rho |
|---|---|---|
| activity_A | 0.61 | 0.668 |
| rec_index_in_subject | 0.217 | 0.337 |
| bmi | 0.057 | 0.116 |
| rec_time_of_day_s | -0.101 | -0.104 |
| weight | 0.031 | 0.085 |
| height | -0.015 | 0.036 |
| age | 0.036 | 0.033 |
| gender_M | -0.033 | -0.025 |

- **Leakage (|r|>0.98)**: ['hrsum__n_peaks', 'hrsum__n_hr_valid', 'hrsum__hr_mean', 'hrsum__hr_median']

- segment-level Spearman with target_hr_mean_bpm: {'duration_s': -1.0, 'ECG_samples': -1.0, 'PCG_samples': -1.0, 'PPG_samples': -1.0, 'start_time_s': -0.016}

## AUTO: Raw waveform inventory
| modality | files | cols | fs_median | fs_eff_min | fs_eff_max | rows_min | rows_max | dur_min | dur_med | dur_max | nan_files | gap_files | nonmono_files | flat_ch | wfdb | wfdb_fs | wfdb_nsamp_min | wfdb_nsamp_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acc | 338 | az | 505.05 | 502.72 | 505.78 | 14420 | 15173 | 28.51 | 30.0 | 30.0 | 0 | 5 | 0 | 0 | 338 | [1000.0] | 28501 | 29997 |
| ecg | 338 | lead_I|lead_II|v3|v4 | 500.0 | 496.59 | 500.63 | 14260 | 15018 | 28.51 | 30.0 | 30.0 | 0 | 8 | 1 | 0 | 338 | [1000.0] | 28501 | 29997 |
| pcg | 338 | pcg | 1000.0 | 997.67 | 999.91 | 28510 | 29998 | 28.51 | 30.0 | 30.0 | 0 | 2 | 0 | 0 | 338 | [1000.0] | 28501 | 29997 |
| ppg | 338 | carotid_880nm|carotid_660nm|brachial_880nm|brachia | 100.0 | 100.54 | 101.16 | 2884 | 3035 | 28.5 | 29.99 | 30.0 | 0 | 5 | 0 | 0 | 338 | [1000.0] | 28501 | 29997 |

- preprocessed files present: 1014/1014; rows match raw: 1014; time axis identical: 1014; ACC has no preprocessed version
- recordings with all 4 CSV modalities: 338/338; all 4 WFDB: 338/338
- largest time gaps (dt > 3x median):

| recording_id | modality | n_gaps | dt_median_ms | dt_max_ms | dur_s |
|---|---|---|---|---|---|
| 6_11-05-07 | ecg | 1 | 2.0 | 6555.6 | 30.0 |
| 19_14-55-09 | pcg | 1 | 1.0 | 68.0 | 30.0 |
| 19_14-51-47 | pcg | 1 | 1.0 | 64.0 | 30.0 |
| 19_14-53-24 | ppg | 7 | 10.0 | 38.0 | 29.99 |
| 20_15-29-10 | ppg | 2 | 10.0 | 37.0 | 30.0 |
| 19_15-05-30 | ppg | 1 | 10.0 | 37.0 | 29.99 |
| 19_14-50-13 | ppg | 1 | 10.0 | 37.0 | 29.99 |
| 19_14-51-47 | ppg | 3 | 10.0 | 37.0 | 29.99 |

- files with duration < 29 s: 4

| recording_id | modality | dur_s | n_rows |
|---|---|---|---|
| 10_18-34-40 | ppg | 28.5 | 2884 |
| 10_18-34-40 | ecg | 28.51 | 14260 |
| 10_18-34-40 | acc | 28.51 | 14420 |
| 10_18-34-40 | pcg | 28.51 | 28510 |

- sensor start time t0 (ms) median per modality: {'acc': 3.0, 'ecg': 1.0, 'pcg': 0.0, 'ppg': 3.0}; max t0: {'acc': 4.0, 'ecg': 9.9, 'pcg': 0.0, 'ppg': 4.0}

## AUTO: SHA256SUMS verification
- entries: 4060; OK: 4060; mismatched: 0 []; missing locally: 0 []
- files in CSV/ + WFDB/ not in SHA256SUMS: 16 ['WFDB/26_15-52-07_acc(1).dat', 'WFDB/26_15-52-07_acc(1).hea', 'WFDB/26_15-52-07_ecg(1).dat', 'WFDB/26_15-52-07_ecg(1).hea', 'WFDB/26_15-52-07_pcg(1).dat', 'WFDB/26_15-52-07_pcg(1).hea', 'WFDB/26_15-52-07_ppg(1).dat', 'WFDB/26_15-52-07_ppg(1).hea', 'WFDB/26_15-52-54_acc(1).dat', 'WFDB/26_15-52-54_acc(1).hea', 'WFDB/26_15-52-54_ecg(1).dat', 'WFDB/26_15-52-54_ecg(1).hea', 'WFDB/26_15-52-54_pcg(1).dat', 'WFDB/26_15-52-54_pcg(1).hea', 'WFDB/26_15-52-54_ppg(1).dat', 'WFDB/26_15-52-54_ppg(1).hea']