"""Fixed-length sliding windows on the WFDB 1 kHz axis with an ECG-consensus HR label.

Label = 60 / median RR, using only RR intervals whose BOTH R peaks lie inside the window.
Window boundaries are fixed in time (not snapped to R peaks), so they carry no RR information.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C
from . import io as sio

log = logging.getLogger(__name__)


def make_windows(win_s: float, step_s: float, min_beats: int = C.WINDOW_MIN_BEATS,
                 rpeaks: pd.DataFrame | None = None, lengths: pd.Series | None = None,
                 fs: int = C.FS) -> pd.DataFrame:
    """One row per window: start/end sample (end exclusive), n_beats, label (bpm), validity."""
    if rpeaks is None:
        rpeaks = pd.read_parquet(C.RPEAKS_FILE)
    if lengths is None:
        lengths = pd.read_csv(C.INTERIM / "wfdb_lengths.csv").set_index("record_id")["n_ecg"]
    demo = sio.demographics().set_index("record_id")
    win, step = int(round(win_s * fs)), int(round(step_s * fs))
    peaks_by_rec = {r: g["sample"].to_numpy() for r, g in rpeaks.groupby("record_id")}
    rows = []
    for rid in demo.index:
        n = int(lengths[rid])
        pk = peaks_by_rec[rid]
        starts = list(range(0, n - win + 1, step))
        # WFDB records are 28501-29997 samples (< 30 s), so the regular grid leaves an uncovered
        # tail of up to ~step. Add one END-ALIGNED window if the tail is >= 1 s.
        if n - (starts[-1] + win) >= fs:
            starts.append(n - win)
        for k, s in enumerate(starts):
            e = s + win
            inside = pk[(pk >= s) & (pk < e)]
            rr = np.diff(inside) / fs
            nb = len(inside)
            ok = nb >= min_beats
            med = float(np.median(rr)) if len(rr) else np.nan
            rows.append({
                "window_id": f"{rid}_w{k:02d}", "record_id": rid, "subject": int(demo.loc[rid, "subject"]),
                "status": demo.loc[rid, "status"], "win_idx": k, "start_sample": s, "end_sample": e,
                "n_beats": nb, "label_hr": 60.0 / med if ok else np.nan,
                "label_hr_mean_rr": 60.0 / float(np.mean(rr)) if ok else np.nan,
                "rr_cv": float(np.std(rr) / np.mean(rr)) if len(rr) > 1 else np.nan,
                "max_rr_ratio": float(rr.max() / med) if len(rr) else np.nan,   # >1.6 suggests a missed beat
                "valid": ok, "end_aligned": s % step != 0,
            })
    W = pd.DataFrame(rows)
    W["status"] = pd.Categorical(W["status"], categories=["B", "A"])
    W["record_median_hr"] = W["record_id"].map(demo["median_hr"])
    return W


def main() -> None:
    summ = []
    for name, (w, s) in C.WINDOW_CONFIGS.items():
        W = make_windows(w, s)
        W.to_parquet(C.PROCESSED / f"labels_{name}.parquet", index=False)
        V = W[W.valid]
        per_sub = W.groupby("subject").agg(n_windows=("window_id", "size"), n_valid=("valid", "sum"))
        summ.append({"config": name, "win_s": w, "step_s": s, "n_windows": len(W), "n_valid": int(W.valid.sum()),
                     "windows_per_record": f"{W.groupby('record_id').size().min()}-{W.groupby('record_id').size().max()}",
                     "per_subject_min": int(per_sub.n_windows.min()), "per_subject_median": float(per_sub.n_windows.median()),
                     "per_subject_max": int(per_sub.n_windows.max()),
                     "hr_mean": V.label_hr.mean(), "hr_std": V.label_hr.std(), "hr_min": V.label_hr.min(),
                     "hr_p05": V.label_hr.quantile(0.05), "hr_median": V.label_hr.median(),
                     "hr_p95": V.label_hr.quantile(0.95), "hr_max": V.label_hr.max(),
                     "n_B": int((V.status == "B").sum()), "n_A": int((V.status == "A").sum()),
                     "n_missed_beat_suspect": int((V.max_rr_ratio > 1.6).sum()),
                     "within_rec_label_sd_median": float(V.groupby("record_id").label_hr.std().median())})
        per_sub.to_csv(C.TABLES / f"windows_per_subject_{name}.csv")
        log.info("%s: %d windows (%d valid)", name, len(W), W.valid.sum())
    S = pd.DataFrame(summ)
    S.to_csv(C.TABLES / "windows_summary.csv", index=False)
    log.info("\n%s", S.round(2).T.to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
