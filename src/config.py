"""Single configuration module. Every script imports paths/constants from here.

Supervisor material (repo root) is READ-ONLY. All outputs go under WORKSPACE.
NOTE: `src` is a package; always import as `from src import io as sio` (or run with
`python -m src.<module>` from the workspace root). Never put `src/` itself on sys.path,
because `src/io.py` would shadow the standard-library `io` module.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ----------------------------------------------------------------------------- paths
WORKSPACE = Path(__file__).resolve().parents[1]          # git repo root (mitchel_hr_research/)
# Machine-specific locations live in the git-ignored WORKSPACE/.env (template: .env.example).
load_dotenv(WORKSPACE / ".env", override=False)


def _env_path(name: str, default: str | None = None) -> Path:
    val = os.environ.get(name, default)
    if not val:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    p = Path(val).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"{name}={p} does not exist (check .env)")
    return p


REPO_ROOT = _env_path("SUPERVISOR_DATA_ROOT")             # SensSmartTech data (read-only)
WFDB_DIR = REPO_ROOT / os.environ.get("WFDB_SUBDIR", "WFDB")
CSV_DIR = REPO_ROOT / os.environ.get("CSV_SUBDIR", "CSV")
DEMOGRAPHICS_CSV = REPO_ROOT / os.environ.get("DEMOGRAPHICS_FILE", "Demographics.csv")
# prior derived outputs: cross-checks ONLY, never model inputs
PRIOR_HR_SUMMARY = REPO_ROOT / "hr_analysis_results" / "hr_summary_per_record.csv"
PRIOR_HR_INTERVAL_DIR = REPO_ROOT / "hr_interval_results"
PRIOR_HR_ANALYSIS_DIR = REPO_ROOT / "hr_analysis_results"

ADMIN = WORKSPACE / "00_admin"
INSPECTION = WORKSPACE / "01_inspection"
INTERIM = WORKSPACE / "02_data" / "interim"
PROCESSED = WORKSPACE / "02_data" / "processed"
FEATURES = WORKSPACE / "03_features"
EXPERIMENTS = WORKSPACE / "04_experiments"
TABLES = WORKSPACE / "05_results" / "tables"
FIGURES = WORKSPACE / "05_results" / "figures"
MODELS = WORKSPACE / "05_results" / "models"
REPORTS = WORKSPACE / "06_reports"
LOGS = WORKSPACE / "logs"

DEMOGRAPHICS_CLEAN = INTERIM / "demographics_clean.csv"
RPEAKS_FILE = INTERIM / "rpeaks_consensus.parquet"
QUALITY_FLAGS = INTERIM / "quality_flags.csv"
LABELS_RECORDING = PROCESSED / "labels_recording.parquet"
SPLITS_JSON = PROCESSED / "splits.json"

# ----------------------------------------------------------------------------- constants
RANDOM_SEED = 42
N_JOBS = int(os.environ.get("N_JOBS", "12"))   # i7-13620H: 16 threads, 16 GB RAM
FS = 1000                      # WFDB shared axis (Hz)
FS_NATIVE = {"ecg": 500, "ppg": 100, "pcg": 1000, "acc": 500}   # nominal acquisition rates
FS_MEASURED = {"ecg": 500.0, "ppg": 100.0, "pcg": 1000.0, "acc": 505.05}  # median dt in CSV
MODALITIES = ("ecg", "ppg", "pcg", "acc")
DUPLICATE_PATTERN = "(1)"     # 16 byte-identical duplicate WFDB files to ignore

# ----------------------------------------------------------------------------- PPG identity
# DECIDED in Phase 1 step 5 (05_results/tables/snr_validation.csv, snr_ppg_identity.csv):
# The supervisor's CSV/WFDB headers label the 1st column of each site "880nm" and the 2nd "660nm".
# Paper (Lazovic 2025) lists the PPG columns as PPG11 = carotid 660 nm, PPG12 = carotid 880 nm,
# PPG21 = brachial 660 nm, PPG22 = brachial 880 nm (in that order) and states 660 nm has the
# higher SNR. Our median-beat SNR: 1st column > 2nd column by 3-4 dB at both sites, and the
# per-HR-band SNR profiles match PPG11/PPG21 for the 1st column. => the header WAVELENGTH TAGS
# ARE SWAPPED; the 1st column of each site is 660 nm (red), the 2nd is 880 nm (near-IR).
# Canonical names below follow the evidence; the raw header is kept in `header`.
PPG_IDENTITY: dict[str, dict] = {
    "ppg_car660": {"header": "carotid_880nm", "position": 1, "site": "carotid", "wavelength_nm": 660, "paper": "PPG11"},
    "ppg_car880": {"header": "carotid_660nm", "position": 2, "site": "carotid", "wavelength_nm": 880, "paper": "PPG12"},
    "ppg_bra660": {"header": "brachial_880nm", "position": 3, "site": "brachial", "wavelength_nm": 660, "paper": "PPG21"},
    "ppg_bra880": {"header": "brachial_660nm", "position": 4, "site": "brachial", "wavelength_nm": 880, "paper": "PPG22"},
}
PAPER_PPG_LABEL = {k: v["paper"] for k, v in PPG_IDENTITY.items()}
_PPG_HEADER_TO_CANON = {v["header"]: k for k, v in PPG_IDENTITY.items()}

# WFDB signal name -> canonical channel name (order as stored in the .hea files)
WFDB_SIGNAL_MAP = {
    "ecg": {"I": "ecg_I", "II": "ecg_II", "V3": "ecg_V3", "V4": "ecg_V4"},
    "ppg": dict(_PPG_HEADER_TO_CANON),
    "pcg": {"pcg": "pcg"},
    "acc": {"az": "acc_z"},
}
# CSV column -> canonical channel name (CSV headers differ from WFDB names for ECG)
CSV_COLUMN_MAP = {
    "ecg": {"lead_I": "ecg_I", "lead_II": "ecg_II", "v3": "ecg_V3", "v4": "ecg_V4"},
    "ppg": dict(_PPG_HEADER_TO_CANON),
    "pcg": {"pcg": "pcg"},
    "acc": {"az": "acc_z"},
}

ECG_CHANNELS = ["ecg_I", "ecg_II", "ecg_V3", "ecg_V4"]
PPG_CHANNELS = ["ppg_car660", "ppg_car880", "ppg_bra660", "ppg_bra880"]
ALL_CHANNELS = ECG_CHANNELS + PPG_CHANNELS + ["acc_z", "pcg"]
SENSOR_OF = {c: c.split("_")[0] for c in ALL_CHANNELS}

# ----------------------------------------------------------------------------- R-peak settings
RPEAK_BAND = (8.0, 23.0)       # paper: LP 23 Hz, HP 8 Hz Butterworth
RPEAK_LEADS = ["ecg_I", "ecg_II", "ecg_V3"]
RPEAK_VOTE_TOL_S = 0.050
RPEAK_MIN_VOTES = 2

# ----------------------------------------------------------------------------- paper Table 1
PAPER_SNR_TABLE1_ALL = {"ECG I": (8.8, 3.5), "ECG II": (10.9, 3.6), "ECG V3": (12.8, 3.5),
                        "ECG V4": (13.5, 3.1), "PPG11": (10.2, 5.4), "PPG12": (7.3, 5.3),
                        "PPG21": (10.3, 4.7), "PPG22": (6.2, 4.2), "ACC": (4.6, 2.6),
                        "PCG": (3.1, 2.1)}
# per HR band (mean SNR dB): <90, 90-110, 110-130, 130-150, >150
PAPER_SNR_TABLE1_BANDS = {
    "ECG I": [9.2, 8.9, 8.6, 7.6, 8.5], "ECG II": [11.8, 10.8, 11.0, 9.4, 9.8],
    "ECG V3": [14.4, 12.7, 12.4, 11.5, 10.8], "ECG V4": [15.2, 13.6, 13.0, 11.5, 11.0],
    "PPG11": [13.1, 10.6, 9.3, 5.9, 3.4], "PPG12": [10.5, 7.6, 5.9, 4.0, 1.8],
    "PPG21": [11.4, 11.6, 8.9, 8.8, 3.4], "PPG22": [7.1, 7.3, 4.9, 5.3, 0.9],
    "ACC": [5.6, 5.0, 4.2, 2.7, 1.8], "PCG": [2.8, 3.0, 3.4, 2.6, 3.0]}
HR_BANDS = [(0, 90), (90, 110), (110, 130), (130, 150), (150, 1000)]
HR_BAND_LABELS = ["<90", "90-110", "110-130", "130-150", ">150"]

# ----------------------------------------------------------------------------- windows / baselines
WINDOW_CONFIGS = {"win10s5": (10.0, 5.0), "win8s4": (8.0, 4.0)}
WINDOW_MIN_BEATS = 5
HR_BAND_HZ = (0.7, 3.5)        # baseline spectral band (42-210 bpm)
