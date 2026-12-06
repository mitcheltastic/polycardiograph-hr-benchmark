"""Data loading: WFDB records (shared 1 kHz axis), raw CSV, cleaned Demographics.

Import as `from src import io as sio` (never put src/ on sys.path: would shadow stdlib io).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from functools import lru_cache

import numpy as np
import pandas as pd
import wfdb

from . import config as C

log = logging.getLogger(__name__)

ACT_RAW = "Before (B)  / after (A) activity"


# ----------------------------------------------------------------------------- demographics
def clean_demographics(save: bool = True) -> pd.DataFrame:
    """Read the supervisor's Demographics.csv, drop junk, cast dtypes, save a clean copy."""
    raw = pd.read_csv(C.DEMOGRAPHICS_CSV, skiprows=1)
    raw = raw.dropna(axis=0, how="all")
    junk_cols = [c for c in raw.columns if c.startswith("Unnamed")]
    stray = raw[junk_cols].dropna(how="all")
    stray = stray.dropna(axis=1, how="all")
    stray_report = [{"file_number": int(raw.loc[i, "File number"]),
                     "stray_values": {k: float(v) for k, v in stray.loc[i].dropna().items()}}
                    for i in stray.index]
    for s in stray_report:
        log.info("Demographics stray cells dropped (file %s): %s", s["file_number"], s["stray_values"])
    df = raw.drop(columns=junk_cols)
    ren = {"File number": "file_number", "Subject number": "subject",
           "Recording time (hh:mm:ss)": "rec_time", "Gender": "gender", "Age (year)": "age",
           "Height (cm)": "height_cm", "Weight (kg)": "weight_kg", "Body-mass index": "bmi",
           "ECG": "file_ecg", "PPG": "file_ppg", "PCG": "file_pcg", "ACC": "file_acc",
           ACT_RAW: "status", "Median heart rate (bpm)": "median_hr"}
    missing = set(ren) - set(df.columns)
    if missing:
        raise KeyError(f"Unexpected Demographics header, missing {missing}")
    df = df.rename(columns=ren)[list(ren.values())]
    for c in ["file_number", "subject", "age", "height_cm", "weight_kg"]:
        df[c] = df[c].astype("int64")
    for c in ["bmi", "median_hr"]:
        df[c] = df[c].astype("float64")
    df["gender"] = df["gender"].astype("category")
    df["status"] = pd.Categorical(df["status"], categories=["B", "A"])
    df.insert(0, "record_id", df["file_ecg"].str.removesuffix("_ecg"))
    # integrity
    assert df["record_id"].is_unique and len(df) == 338, len(df)
    assert (df["record_id"].str.split("_").str[0].astype(int) == df["subject"]).all()
    for m in C.MODALITIES:
        assert (df[f"file_{m}"] == df["record_id"] + f"_{m}").all()
    df["rec_index_in_subject"] = df.groupby("subject").cumcount()
    if save:
        C.INTERIM.mkdir(parents=True, exist_ok=True)
        df.to_csv(C.DEMOGRAPHICS_CLEAN, index=False)
        (C.INTERIM / "demographics_stray_cells.json").write_text(json.dumps(stray_report, indent=2))
    return df


@lru_cache(maxsize=1)
def demographics() -> pd.DataFrame:
    if not C.DEMOGRAPHICS_CLEAN.exists():
        return clean_demographics(save=True)
    df = pd.read_csv(C.DEMOGRAPHICS_CLEAN)
    df["status"] = pd.Categorical(df["status"], categories=["B", "A"])
    return df


def list_records() -> list[str]:
    """338 record ids in file order (from Demographics, so '*(1)' duplicates never appear)."""
    return demographics()["record_id"].tolist()


def list_wfdb_stems(include_duplicates: bool = False) -> list[str]:
    stems = sorted(p.stem for p in C.WFDB_DIR.glob("*.hea"))
    if not include_duplicates:
        stems = [s for s in stems if C.DUPLICATE_PATTERN not in s]
    return stems


# ----------------------------------------------------------------------------- WFDB
def load_record(record_id: str, modalities=C.MODALITIES) -> tuple[dict[str, np.ndarray], dict]:
    """Load one recording on the WFDB shared 1 kHz axis.

    Returns (signals, meta): signals = {canonical_channel: float64 array in physical units},
    meta = {record_id, subject, fs, n_samples, units, n_samples_per_modality}.
    All modalities are truncated to the shortest one (they are equal in this dataset).
    """
    if C.DUPLICATE_PATTERN in record_id:
        raise ValueError("duplicate '(1)' records are ignored")
    signals, units, lengths = {}, {}, {}
    for m in modalities:
        # wfdb>=6: read_record(layout=...) replaces the deprecated rdrecord
        rec = wfdb.read_record(str(C.WFDB_DIR / f"{record_id}_{m}"), layout="uniform").to_legacy_record()
        if rec.fs != C.FS:
            raise ValueError(f"{record_id}_{m}: fs={rec.fs}")
        lengths[m] = rec.sig_len
        for j, name in enumerate(rec.sig_name):
            ch = C.WFDB_SIGNAL_MAP[m][name]
            signals[ch] = rec.p_signal[:, j].astype(np.float64)
            units[ch] = rec.units[j]
    n = min(lengths.values())
    signals = {k: v[:n] for k, v in signals.items()}
    meta = {"record_id": record_id, "subject": int(record_id.split("_")[0]), "fs": C.FS,
            "n_samples": n, "units": units, "n_samples_per_modality": lengths}
    return signals, meta


def load_csv(record_id: str, modality: str) -> pd.DataFrame:
    """Raw CSV (original acquisition times, t in ms), columns renamed to canonical names."""
    df = pd.read_csv(C.CSV_DIR / f"{record_id}_{modality}.csv")
    return df.rename(columns=C.CSV_COLUMN_MAP[modality])


# ----------------------------------------------------------------------------- sanity checks
def wfdb_vs_csv_check(record_ids: list[str], max_lag_ms: int = 30) -> pd.DataFrame:
    """Interpolate each CSV channel to an integer-ms grid and correlate with every WFDB channel
    of the same modality at the best common lag. Confirms channel order/labels."""
    rows = []
    for rid in record_ids:
        sig, meta = load_record(rid)
        n = meta["n_samples"]
        for m in C.MODALITIES:
            csv = load_csv(rid, m)
            t = csv["t"].to_numpy(float)
            ok = np.r_[True, np.diff(t) > 0]
            csv = csv[ok]
            t = t[ok]
            chans = [c for c in csv.columns if c != "t"]
            # find best global offset using the first channel
            ref = sig[chans[0]]
            best = (-np.inf, 0)
            for lag in range(0, max_lag_ms + 1):
                grid = np.arange(n) + lag
                if grid[-1] > t[-1]:
                    grid = grid[grid <= t[-1]]
                x = np.interp(grid, t, csv[chans[0]].to_numpy(float))
                r = np.corrcoef(x, ref[:len(grid)])[0, 1]
                if r > best[0]:
                    best = (r, lag)
            lag = best[1]
            grid = np.arange(n) + lag
            grid = grid[grid <= t[-1]]
            for c_csv in chans:
                x = np.interp(grid, t, csv[c_csv].to_numpy(float))
                for c_w in chans:
                    r = np.corrcoef(x, sig[c_w][:len(grid)])[0, 1]
                    rows.append({"record_id": rid, "modality": m, "csv_channel": c_csv,
                                 "wfdb_channel": c_w, "lag_ms": lag, "pearson_r": r,
                                 "same_label": c_csv == c_w})
    return pd.DataFrame(rows)


def explain_hr_interval_results() -> dict:
    """Why does hr_interval_results/ hold 339 files for 338 recordings?"""
    files = sorted(C.PRIOR_HR_INTERVAL_DIR.glob("*.csv"))
    per_rec = [f for f in files if f.name.endswith("_hr.csv")]
    others = [f for f in files if not f.name.endswith("_hr.csv")]
    stems = {f.name.removesuffix("_hr.csv") for f in per_rec}
    recs = set(list_records())
    out = {"n_files": len(files), "n_per_record_files": len(per_rec),
           "per_record_match_demographics": stems == recs,
           "missing_records": sorted(recs - stems), "extra_records": sorted(stems - recs),
           "other_files": [f.name for f in others]}
    for f in others:
        twin = C.PRIOR_HR_ANALYSIS_DIR / f.name
        if twin.exists():
            h1 = hashlib.sha256(f.read_bytes()).hexdigest()
            h2 = hashlib.sha256(twin.read_bytes()).hexdigest()
            out[f"{f.name}_identical_to_hr_analysis_results_copy"] = h1 == h2
        comb = pd.read_csv(f)
        out[f"{f.name}_rows"] = len(comb)
        out[f"{f.name}_n_records"] = int(comb["record"].nunique())
        out["sum_rows_per_record_files"] = int(sum(len(pd.read_csv(p)) for p in per_rec))
    return out


def main() -> None:
    df = clean_demographics(save=True)
    log.info("demographics_clean: %s rows x %s cols -> %s", *df.shape, C.DEMOGRAPHICS_CLEAN)
    stems = list_wfdb_stems()
    dup = [s for s in list_wfdb_stems(include_duplicates=True) if C.DUPLICATE_PATTERN in s]
    log.info("WFDB stems: %d usable (%d duplicates ignored)", len(stems), len(dup))
    assert len(stems) == 4 * 338
    # one load per record to confirm equal lengths across modalities
    lens = []
    for rid in list_records():
        _, meta = load_record(rid)
        lens.append({"record_id": rid, **{f"n_{k}": v for k, v in meta["n_samples_per_modality"].items()}})
    L = pd.DataFrame(lens)
    L["equal_len"] = L[[f"n_{m}" for m in C.MODALITIES]].nunique(axis=1) == 1
    L.to_csv(C.INTERIM / "wfdb_lengths.csv", index=False)
    log.info("WFDB modalities equal length in %d/%d records; n range %d-%d", L.equal_len.sum(), len(L),
             L.n_ecg.min(), L.n_ecg.max())
    chk = wfdb_vs_csv_check(["1_10-09-54", "10_18-12-33", "12_19-33-30"])
    C.TABLES.mkdir(parents=True, exist_ok=True)
    chk.to_csv(C.TABLES / "io_wfdb_vs_csv.csv", index=False)
    diag = chk[chk.same_label]
    log.info("WFDB vs CSV same-label r: min=%.6f; lags=%s", diag.pearson_r.min(),
             sorted(diag.lag_ms.unique().tolist()))
    # is the matching channel always the best match?
    best = chk.loc[chk.groupby(["record_id", "modality", "csv_channel"]).pearson_r.idxmax()]
    log.info("best-matching WFDB channel == same label: %d/%d", best.same_label.sum(), len(best))
    expl = explain_hr_interval_results()
    (C.TABLES / "io_hr_interval_results_explained.json").write_text(json.dumps(expl, indent=2))
    log.info("hr_interval_results: %s", expl)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
