"""R-peak detection replicating Lazovic et al. (2025) and reproduction of the median-HR label.

Paper: Butterworth LP 23 Hz + HP 8 Hz, Elgendi detector on leads I, II, V3, majority vote;
median HR = 1 / median RR per recording.
Here: zero-phase Butterworth band-pass 8-23 Hz (order 2 per pass), neurokit2 'elgendi2010'
peak finder per lead on the WFDB 1 kHz axis, consensus = clusters of detections within
+-50 ms supported by >= 2 of 3 leads; consensus position = median of member positions.
"""
from __future__ import annotations

import logging

import neurokit2 as nk
import numpy as np
import pandas as pd

from . import config as C
from . import io as sio
from .dsp import filt

log = logging.getLogger(__name__)


def detect_lead(x: np.ndarray, fs: int = C.FS) -> np.ndarray:
    xf = filt(x, fs, C.RPEAK_BAND[0], C.RPEAK_BAND[1], order=2)
    info = nk.ecg_findpeaks(xf, sampling_rate=fs, method="elgendi2010")
    return np.asarray(info["ECG_R_Peaks"], dtype=np.int64)


def majority_vote(peaks_by_lead: dict[str, np.ndarray], fs: int = C.FS,
                  tol_s: float = C.RPEAK_VOTE_TOL_S, min_votes: int = C.RPEAK_MIN_VOTES):
    """Greedy clustering of all leads' detections; keep clusters with >= min_votes distinct leads."""
    tol = int(round(tol_s * fs))
    ev = sorted((int(p), lead) for lead, ps in peaks_by_lead.items() for p in ps)
    out, votes = [], []
    i = 0
    while i < len(ev):
        j = i
        members = {}
        while j < len(ev) and ev[j][0] - ev[i][0] <= tol:
            members.setdefault(ev[j][1], ev[j][0])   # first detection per lead in cluster
            j += 1
        if len(members) >= min_votes:
            out.append(int(np.median(list(members.values()))))
            votes.append(len(members))
            i = j
        else:
            i += 1
    out = np.asarray(out, dtype=np.int64)
    votes = np.asarray(votes, dtype=np.int64)
    # guard: merge consensus peaks closer than the detector refractory (0.3 s), keep more votes
    keep = np.ones(len(out), bool)
    for k in range(1, len(out)):
        if out[k] - out[k - 1] < 0.3 * fs and keep[k - 1]:
            if votes[k] > votes[k - 1]:
                keep[k - 1] = False
            else:
                keep[k] = False
    return out[keep], votes[keep]


def detect_record(record_id: str) -> tuple[np.ndarray, np.ndarray, dict, int]:
    sig, meta = sio.load_record(record_id, modalities=("ecg",))
    per_lead = {lead: detect_lead(sig[lead]) for lead in C.RPEAK_LEADS}
    peaks, votes = majority_vote(per_lead)
    return peaks, votes, {k: len(v) for k, v in per_lead.items()}, meta["n_samples"]


def median_hr(peaks: np.ndarray, fs: int = C.FS) -> float:
    rr = np.diff(peaks) / fs
    return float(60.0 / np.median(rr)) if len(rr) else np.nan


def main() -> None:
    demo = sio.demographics()
    rows, prow = [], []
    for rid in demo["record_id"]:
        peaks, votes, nlead, n = detect_record(rid)
        rr = np.diff(peaks) / C.FS
        rows.append({"record_id": rid, "n_samples": n, "n_peaks": len(peaks),
                     "n_det_I": nlead["ecg_I"], "n_det_II": nlead["ecg_II"], "n_det_V3": nlead["ecg_V3"],
                     "frac_3votes": float(np.mean(votes == 3)) if len(votes) else np.nan,
                     "rr_min_s": rr.min(), "rr_max_s": rr.max(),
                     "hr_repro": median_hr(peaks)})
        prow.append(pd.DataFrame({"record_id": rid, "beat": np.arange(len(peaks)),
                                  "sample": peaks, "votes": votes}))
    P = pd.concat(prow, ignore_index=True)
    P.to_parquet(C.RPEAKS_FILE, index=False)
    R = pd.DataFrame(rows).merge(demo[["record_id", "subject", "status", "median_hr"]], on="record_id")
    R["err"] = R["hr_repro"] - R["median_hr"]
    R["abs_err"] = R["err"].abs()
    # cross-check only (never an input): prior pipeline's hr_median
    prior = pd.read_csv(C.PRIOR_HR_SUMMARY)[["record", "hr_median"]].rename(
        columns={"record": "record_id", "hr_median": "prior_hr_median"})
    R = R.merge(prior, on="record_id", how="left")
    R["flag_err_gt2"] = R["abs_err"] > 2
    R.to_csv(C.TABLES / "label_check.csv", index=False)
    log.info("label repro: MAE=%.3f max=%.2f >2bpm=%d >1bpm=%d >0.5bpm=%d; beats=%d",
             R.abs_err.mean(), R.abs_err.max(), (R.abs_err > 2).sum(), (R.abs_err > 1).sum(),
             (R.abs_err > 0.5).sum(), len(P))
    log.info("records >2 bpm:\n%s", R[R.flag_err_gt2][["record_id", "median_hr", "hr_repro", "err",
                                                        "prior_hr_median", "frac_3votes"]].to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
