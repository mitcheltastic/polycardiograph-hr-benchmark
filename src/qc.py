"""Per-recording quality flags (flag only, drop nothing) and the recording-level label table."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C
from . import io as sio

log = logging.getLogger(__name__)


def csv_time_qc(record_id: str) -> dict:
    out = {}
    for m in C.MODALITIES:
        t = pd.read_csv(C.CSV_DIR / f"{record_id}_{m}.csv", usecols=["t"])["t"].to_numpy(float)
        dt = np.diff(t)
        med = np.median(dt)
        fwd = dt[dt > 0]
        out[f"{m}_n_backward_ts"] = int((dt <= 0).sum())
        out[f"{m}_n_gaps"] = int((fwd > 3 * med).sum())
        out[f"{m}_max_gap_ms"] = float(fwd.max()) if (fwd > 3 * med).any() else 0.0
        out[f"{m}_csv_dur_s"] = float((t.max() - t.min()) / 1000)
    return out


def build_quality_flags() -> pd.DataFrame:
    demo = sio.demographics()
    lab = pd.read_csv(C.TABLES / "label_check.csv")
    snr = pd.read_csv(C.INTERIM / "snr_per_record_channel.csv")
    snr = snr.pivot(index="record_id", columns="channel", values="snr_dbavg_db").add_prefix("snr_db_")
    P = pd.read_parquet(C.RPEAKS_FILE)
    rr_ratio = P.groupby("record_id")["sample"].apply(
        lambda s: float((np.diff(s) / np.median(np.diff(s))).max())).rename("max_rr_ratio")
    rows = [{"record_id": r, **csv_time_qc(r)} for r in demo["record_id"]]
    Q = pd.DataFrame(rows)
    Q = demo[["record_id", "subject", "status"]].merge(Q, on="record_id")
    Q = Q.merge(lab[["record_id", "n_samples", "n_peaks", "frac_3votes", "hr_repro", "err", "abs_err"]],
                on="record_id").rename(columns={"err": "label_err", "abs_err": "label_abs_err"})
    Q = Q.merge(rr_ratio, on="record_id").merge(snr, left_on="record_id", right_index=True)
    gap_cols = [f"{m}_n_gaps" for m in C.MODALITIES]
    bw_cols = [f"{m}_n_backward_ts" for m in C.MODALITIES]
    Q["flag_csv_gap"] = Q[gap_cols].sum(axis=1) > 0
    Q["flag_backward_ts"] = Q[bw_cols].sum(axis=1) > 0
    Q["flag_short"] = Q["n_samples"] < 29_500
    Q["flag_subject19_gap"] = (Q["subject"] == 19) & Q["flag_csv_gap"]
    Q["flag_label_err_gt1"] = Q["label_abs_err"] > 1
    Q["flag_label_err_gt2"] = Q["label_abs_err"] > 2
    Q["flag_low_vote_agreement"] = Q["frac_3votes"] < 0.8
    Q["flag_missed_beat_suspect"] = Q["max_rr_ratio"] > 1.6
    flags = [c for c in Q.columns if c.startswith("flag_")]
    Q["n_flags"] = Q[flags].sum(axis=1)
    return Q


def main() -> None:
    Q = build_quality_flags()
    Q.to_csv(C.QUALITY_FLAGS, index=False)
    flags = [c for c in Q.columns if c.startswith("flag_")]
    log.info("quality flags (records flagged):\n%s", Q[flags].sum().to_string())
    demo = sio.demographics()
    L = demo[["record_id", "subject", "status", "median_hr", "file_number", "rec_index_in_subject"]].merge(
        Q[["record_id", "hr_repro", "label_err", "frac_3votes", "max_rr_ratio", "n_flags", *flags]], on="record_id")
    L["status"] = pd.Categorical(L["status"], categories=["B", "A"])
    L.to_parquet(C.LABELS_RECORDING, index=False)
    log.info("labels_recording: %s", L.shape)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
