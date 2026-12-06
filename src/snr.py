"""Median-beat SNR of Lazovic et al. (2025), Eq. (1), for all 10 channels + PPG identity check.

Per channel: high-pass 1 Hz; beats S_hb = (R_i - 0.15 RRmed, R_i + 0.8 RRmed) around consensus
R peaks; median beat M; normalised median M_hb = M * max(S_hb) / max(M);
SNR_hb = sum(M_hb^2) / sum((S_hb - M_hb)^2); SNR_rec = mean_hb SNR_hb.
Two dB conventions are reported because the paper's text is ambiguous:
  'lin'  : 10*log10(mean_hb SNR_hb)            (literal Eq. 1, then dB)
  'dbavg': mean_hb 10*log10(SNR_hb)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C
from . import io as sio
from .dsp import filt

log = logging.getLogger(__name__)

PAPER_NAME = {"ecg_I": "ECG I", "ecg_II": "ECG II", "ecg_V3": "ECG V3", "ecg_V4": "ECG V4",
              "acc_z": "ACC", "pcg": "PCG"}


def beat_matrix(x: np.ndarray, peaks: np.ndarray, fs: int = C.FS) -> np.ndarray:
    rrmed = np.median(np.diff(peaks))
    a, b = int(round(0.15 * rrmed)), int(round(0.8 * rrmed))
    ok = (peaks - a >= 0) & (peaks + b <= len(x))
    return np.stack([x[p - a:p + b] for p in peaks[ok]]) if ok.any() else np.empty((0, a + b))


def snr_channel(x: np.ndarray, peaks: np.ndarray, fs: int = C.FS) -> dict:
    xh = filt(x, fs, low=1.0, order=2)
    S = beat_matrix(xh, peaks, fs)
    if len(S) < 3:
        return {"snr_lin_db": np.nan, "snr_dbavg_db": np.nan, "n_beats": len(S)}
    M = np.median(S, axis=0)
    scale = S.max(axis=1) / M.max()
    Mhb = scale[:, None] * M[None, :]
    num = (Mhb ** 2).sum(axis=1)
    den = ((S - Mhb) ** 2).sum(axis=1)
    snr = num / np.maximum(den, 1e-30)
    return {"snr_lin_db": 10 * np.log10(snr.mean()), "snr_dbavg_db": float(np.mean(10 * np.log10(snr))),
            "n_beats": len(S)}


def compute_all() -> pd.DataFrame:
    P = pd.read_parquet(C.RPEAKS_FILE)
    demo = sio.demographics().set_index("record_id")
    rows = []
    for rid, g in P.groupby("record_id", sort=False):
        sig, _ = sio.load_record(rid)
        peaks = g["sample"].to_numpy()
        for ch in C.ALL_CHANNELS:
            rows.append({"record_id": rid, "channel": ch, "median_hr": demo.loc[rid, "median_hr"],
                         **snr_channel(sig[ch], peaks)})
    return pd.DataFrame(rows)


def summarise(S: pd.DataFrame, col: str) -> pd.DataFrame:
    S = S.copy()
    S["band"] = pd.cut(S["median_hr"], [b[0] for b in C.HR_BANDS] + [C.HR_BANDS[-1][1]],
                       labels=C.HR_BAND_LABELS, right=False)
    allr = S.groupby("channel")[col].agg(["mean", "std"]).rename(columns={"mean": "All_mean", "std": "All_std"})
    bands = S.pivot_table(index="channel", columns="band", values=col, aggfunc="mean", observed=False)
    return allr.join(bands).reindex(C.ALL_CHANNELS)


def main() -> None:
    S = compute_all()
    S.to_csv(C.INTERIM / "snr_per_record_channel.csv", index=False)
    out = []
    for conv in ["snr_lin_db", "snr_dbavg_db"]:
        T = summarise(S, conv)
        for ch, r in T.iterrows():
            out.append({"convention": conv, "channel": ch, "ours_all_mean": r["All_mean"],
                        "ours_all_std": r["All_std"], **{f"ours_{b}": r[b] for b in C.HR_BAND_LABELS}})
    O = pd.DataFrame(out)

    # --- PPG identity: compare each PPG column against both candidate paper labels (whole Table 1 row)
    def rowvec(paper_label):
        return np.array([C.PAPER_SNR_TABLE1_ALL[paper_label][0]] + C.PAPER_SNR_TABLE1_BANDS[paper_label])

    # Identity test is done on COLUMN POSITION (1st vs 2nd column of each site), independent of
    # the canonical names. Hypotheses: H_header = header tags correct (1st col = 880 nm);
    # H_swap = 1st col = 660 nm. Two scores: absolute RMSE vs paper, and offset-invariant RMSE of
    # the within-site difference (1st - 2nd) vs the paper's (expected) difference.
    by_pos = {(v["site"], v["position"] in (1, 3)): k for k, v in C.PPG_IDENTITY.items()}
    ident = []
    cols = ["ours_all_mean"] + [f"ours_{b}" for b in C.HR_BAND_LABELS]
    for conv in ["snr_lin_db", "snr_dbavg_db"]:
        sub = O[O.convention == conv].set_index("channel")
        for site, (lab660, lab880) in [("carotid", ("PPG11", "PPG12")), ("brachial", ("PPG21", "PPG22"))]:
            first, second = by_pos[(site, True)], by_pos[(site, False)]
            v1, v2 = sub.loc[first, cols].to_numpy(float), sub.loc[second, cols].to_numpy(float)
            p660, p880 = rowvec(lab660), rowvec(lab880)
            d_obs = v1 - v2
            ident.append({
                "convention": conv, "site": site,
                "header_1st_col": C.PPG_IDENTITY[first]["header"], "header_2nd_col": C.PPG_IDENTITY[second]["header"],
                "snr_1st_all": v1[0], "snr_2nd_all": v2[0], "paper_660_all": p660[0], "paper_880_all": p880[0],
                "diff_1st_minus_2nd_all": d_obs[0], "paper_diff_660_minus_880_all": p660[0] - p880[0],
                "rmse_abs_H_header": np.sqrt(np.mean(np.r_[v1 - p880, v2 - p660] ** 2)),
                "rmse_abs_H_swap": np.sqrt(np.mean(np.r_[v1 - p660, v2 - p880] ** 2)),
                "rmse_diff_H_header": np.sqrt(np.mean((d_obs - (p880 - p660)) ** 2)),
                "rmse_diff_H_swap": np.sqrt(np.mean((d_obs - (p660 - p880)) ** 2)),
                "band_profile_r_1st_vs_660": np.corrcoef(v1[1:], p660[1:])[0, 1],
                "band_profile_r_2nd_vs_880": np.corrcoef(v2[1:], p880[1:])[0, 1],
                "verdict": "1st column = 660 nm (header tags swapped)"
                if np.sqrt(np.mean((d_obs - (p660 - p880)) ** 2)) < np.sqrt(np.mean((d_obs - (p880 - p660)) ** 2))
                else "header tags correct"})
    I = pd.DataFrame(ident)

    O.to_csv(C.TABLES / "snr_validation_raw.csv", index=False)
    I.to_csv(C.TABLES / "snr_ppg_identity.csv", index=False)
    T = finalize_table()
    agree = T[T.convention == "snr_dbavg_db"]
    log.info("\n%s", O.round(2).to_string())
    log.info("\n%s", I.round(3).T.to_string())
    log.info("ours vs paper (All, dbavg): r=%.3f, mean offset=%.2f dB",
             np.corrcoef(agree.ours_all_mean, agree.paper_all_mean)[0, 1], agree.diff_all.mean())


def finalize_table() -> pd.DataFrame:
    """After PPG_IDENTITY is set in config: one tidy table with paper reference values."""
    O = pd.read_csv(C.TABLES / "snr_validation_raw.csv")
    names = {**PAPER_NAME, **C.PAPER_PPG_LABEL}
    O["paper_label"] = O["channel"].map(names)
    O["paper_all_mean"] = O["paper_label"].map(lambda k: C.PAPER_SNR_TABLE1_ALL[k][0])
    O["paper_all_std"] = O["paper_label"].map(lambda k: C.PAPER_SNR_TABLE1_ALL[k][1])
    for i, b in enumerate(C.HR_BAND_LABELS):
        O[f"paper_{b}"] = O["paper_label"].map(lambda k, i=i: C.PAPER_SNR_TABLE1_BANDS[k][i])
    O["diff_all"] = O["ours_all_mean"] - O["paper_all_mean"]
    O["wavelength_nm"] = O["channel"].map(lambda c: C.PPG_IDENTITY.get(c, {}).get("wavelength_nm"))
    hdr = {**{v: k for k, v in C.WFDB_SIGNAL_MAP["ecg"].items()}, "acc_z": "az", "pcg": "pcg",
           **{k: v["header"] for k, v in C.PPG_IDENTITY.items()}}
    O["csv_wfdb_column"] = O["channel"].map(hdr)
    O.to_csv(C.TABLES / "snr_validation.csv", index=False)
    return O


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
