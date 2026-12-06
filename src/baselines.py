"""Phase-1 baselines, evaluated with LOSO at recording level and 10-s window level.

a) global training mean, b) training mean per activity status (B/A),
c) no-ML signal-processing HR per channel: band-pass 0.7-3.5 Hz -> Welch PSD dominant
   frequency x 60; PPG additionally by peak counting. PCG and ACC also get an envelope variant
   (band-limited Hilbert envelope first), because their cardiac periodicity lives in the
   envelope, not in the 0.7-3.5 Hz band of the raw waveform.
(c) has no trainable parameters, so its predictions are fold-independent; it is still scored on
exactly the same samples as (a)/(b).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import signal as ss

from . import config as C
from . import io as sio
from . import splits as sp
from .dsp import downsample, envelope, filt
from .metrics import regression_metrics

log = logging.getLogger(__name__)

FS_LOW = 100           # processing rate for spectral baselines
DS = C.FS // FS_LOW
NFFT = 16384           # 100 Hz / 16384 = 0.0061 Hz = 0.37 bpm bins
ENV_BANDS = {"pcg": (25.0, 150.0), "acc_z": (10.0, 40.0)}


def preprocess(x: np.ndarray, env_band: tuple[float, float] | None = None) -> np.ndarray:
    if env_band is not None:
        x = envelope(x, C.FS, env_band, smooth_hz=10.0)
    x = downsample(x, DS)
    return filt(x, FS_LOW, C.HR_BAND_HZ[0], C.HR_BAND_HZ[1], order=2)


def welch_hr(seg: np.ndarray, fs: int = FS_LOW, max_nperseg_s: float = 8.0) -> float:
    nper = min(len(seg), int(max_nperseg_s * fs))
    f, P = ss.welch(seg, fs=fs, nperseg=nper, noverlap=nper // 2, nfft=NFFT, detrend="constant")
    band = (f >= C.HR_BAND_HZ[0]) & (f <= C.HR_BAND_HZ[1])
    return float(f[band][np.argmax(P[band])] * 60.0)


def peakcount_hr(seg: np.ndarray, fs: int = FS_LOW) -> float:
    pk, _ = ss.find_peaks(seg, distance=int(0.28 * fs), prominence=0.3 * np.std(seg))
    if len(pk) < 3:
        return np.nan
    return float(60.0 / (np.median(np.diff(pk)) / fs))


def method_list() -> list[tuple[str, str, str]]:
    """(method_name, channel, kind)"""
    m = [(f"welch_{ch}", ch, "welch") for ch in C.ALL_CHANNELS]
    m += [(f"welch_env_{ch}", ch, "welch_env") for ch in ENV_BANDS]
    m += [(f"peaks_{ch}", ch, "peaks") for ch in C.PPG_CHANNELS]
    return m


def signal_predictions(W: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predictions for every recording (whole record) and every window, all methods."""
    methods = method_list()
    rec_rows, win_rows = [], []
    for rid, g in W.groupby("record_id", sort=False):
        sig, _ = sio.load_record(rid)
        proc = {}
        for name, ch, kind in methods:
            key = (ch, kind == "welch_env")
            if key not in proc:
                proc[key] = preprocess(sig[ch], ENV_BANDS[ch] if kind == "welch_env" else None)
        rr = {"record_id": rid}
        for name, ch, kind in methods:
            x = proc[(ch, kind == "welch_env")]
            rr[name] = peakcount_hr(x) if kind == "peaks" else welch_hr(x)
        rec_rows.append(rr)
        for _, w in g.iterrows():
            a, b = w.start_sample // DS, w.end_sample // DS
            wr = {"window_id": w.window_id}
            for name, ch, kind in methods:
                seg = proc[(ch, kind == "welch_env")][a:b]
                wr[name] = peakcount_hr(seg) if kind == "peaks" else welch_hr(seg)
            win_rows.append(wr)
    return pd.DataFrame(rec_rows), pd.DataFrame(win_rows)


def loso_mean_predictions(df: pd.DataFrame, level: str, splits: dict, y: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index, columns=["pred_mean", "pred_status_mean"], dtype=float)
    for f in splits["levels"][level]["loso"]:
        te = df.subject.isin(f["test_subjects"]).to_numpy()
        tr = ~te
        out.loc[te, "pred_mean"] = df.loc[tr, y].mean()
        sm = df.loc[tr].groupby("status", observed=True)[y].mean()
        out.loc[te, "pred_status_mean"] = df.loc[te, "status"].map(sm).astype(float).to_numpy()
    return out


def score(df: pd.DataFrame, y: str, pred_cols: dict[str, str], level: str) -> list[dict]:
    rows = []
    for method, col in pred_cols.items():
        m = regression_metrics(df[y], df[col])
        for st in ["B", "A"]:
            s = df.status == st
            m[f"mae_{st}"] = regression_metrics(df.loc[s, y], df.loc[s, col])["mae"]
        ch = method.split("_", 1)[1].replace("env_", "") if method.startswith(("welch", "peaks")) else "-"
        rows.append({"level": level, "method": method, "channel": ch, "sensor": C.SENSOR_OF.get(ch, "-"), **m})
    return rows


def main() -> None:
    splits = sp.load()
    L = pd.read_parquet(C.LABELS_RECORDING)
    W = pd.read_parquet(C.PROCESSED / "labels_win10s5.parquet")
    W = W[W.valid].reset_index(drop=True)
    recP, winP = signal_predictions(W)
    recP.to_csv(C.INTERIM / "baseline_signal_preds_recording.csv", index=False)
    winP.to_csv(C.INTERIM / "baseline_signal_preds_win10s5.csv", index=False)

    rec = L.merge(recP, on="record_id")
    rec[["pred_mean", "pred_status_mean"]] = loso_mean_predictions(rec, "recording", splits, "median_hr")
    win = W.merge(winP, on="window_id")
    win[["pred_mean", "pred_status_mean"]] = loso_mean_predictions(win, "window_win10s5", splits, "label_hr")

    sig_methods = {name: name for name, _, _ in method_list()}
    preds = {"mean_train": "pred_mean", "status_mean_train": "pred_status_mean", **sig_methods}
    rows = score(rec, "median_hr", preds, "recording") + score(win, "label_hr", preds, "window_10s")
    B = pd.DataFrame(rows)
    B.to_csv(C.TABLES / "baselines.csv", index=False)
    log.info("\n%s", B[["level", "method", "n", "coverage", "mae", "rmse", "r2", "pearson_r", "ba_bias",
                        "mae_B", "mae_A"]].round(2).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
