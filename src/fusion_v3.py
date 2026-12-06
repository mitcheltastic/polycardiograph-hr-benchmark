"""Feature v3 quality-aware fusion (Phase 3b).

Row-wise, label-free (computed with the design matrix):
  fus3__qw_median          weighted median of all HR candidates of the included channels,
                           channel weight = spec_conc x acf_height (NaN -> 0)
  fus3__dis__<a>__<b>      |primary HR of channel a - primary HR of channel b| for every channel pair
  fus3__dis_max/_mean      max / mean pairwise disagreement
  Primary candidate per sensor (development decision from Phase 3a QA on the full data):
  PPG/ECG peak count, ACC/PCG ACF.
Fold-fitted (sklearn transformer inside the Pipeline, thresholds learned on the TRAINING fold only):
  QualityGatedMedian       median of HR candidates over channels whose spec_conc >= that channel's
                           25th percentile in the training data (all channels if none qualifies)
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config as C

ALL_CANDS = ["welch_hr", "harmsum_hr", "harmprod_hr", "acf_hr", "peakcount_hr"]
PRIMARY = {"ppg": "peakcount_hr", "ecg": "peakcount_hr", "acc": "acf_hr", "pcg": "acf_hr"}


def cand_cols(D_cols, ch) -> list[str]:
    return [f"{ch}__hr__{k}" for k in ALL_CANDS if f"{ch}__hr__{k}" in D_cols]


def _weighted_median(V: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Row-wise weighted median ignoring NaN values / zero weights."""
    out = np.full(len(V), np.nan)
    for i in range(len(V)):
        v, w = V[i], W[i]
        m = np.isfinite(v) & (w > 0)
        if not m.any():
            m = np.isfinite(v)
            if not m.any():
                continue
            out[i] = np.median(v[m])
            continue
        o = np.argsort(v[m])
        vs, cw = v[m][o], np.cumsum(w[m][o])
        out[i] = vs[np.searchsorted(cw, 0.5 * cw[-1])]
    return out


def fusion_v3_extra(D: pd.DataFrame, chs: list[str]) -> pd.DataFrame:
    vals, wts = [], []
    for ch in chs:
        cc = cand_cols(D.columns, ch)
        w = (D[f"{ch}__quality__spec_conc"].fillna(0) * D[f"{ch}__quality__acf_height"].fillna(0)).clip(lower=0)
        vals.append(D[cc].to_numpy(float))
        wts.append(np.repeat(w.to_numpy(float)[:, None], len(cc), axis=1))
    out = {"fus3__qw_median": _weighted_median(np.concatenate(vals, 1), np.concatenate(wts, 1))}
    prim = {ch: D[f"{ch}__hr__{PRIMARY[C.SENSOR_OF[ch]]}"].to_numpy(float) for ch in chs}
    if len(chs) >= 2:
        dis = []
        for a, b in itertools.combinations(chs, 2):
            d = np.abs(prim[a] - prim[b])
            out[f"fus3__dis__{a}__{b}"] = d
            dis.append(d)
        Dm = np.vstack(dis).T
        with np.errstate(all="ignore"):
            out["fus3__dis_max"] = np.nanmax(np.where(np.isfinite(Dm), Dm, -np.inf), axis=1)
            out["fus3__dis_max"][~np.isfinite(out["fus3__dis_max"])] = np.nan
            out["fus3__dis_mean"] = np.nanmean(Dm, axis=1)
    return pd.DataFrame(out, index=D.index)


def qspec_for(X: pd.DataFrame, chs: list[str]) -> dict | None:
    """Column positions for QualityGatedMedian (None if the needed columns are absent)."""
    try:
        conc = [X.columns.get_loc(f"{ch}__quality__spec_conc") for ch in chs]
        cands = [[X.columns.get_loc(c) for c in cand_cols(X.columns, ch)] for ch in chs]
    except KeyError:
        return None
    return {"conc_idx": conc, "cand_idx": cands}


class QualityGatedMedian(BaseEstimator, TransformerMixin):
    """Appends one column: median HR over channels passing a per-channel spec_conc threshold that is
    fitted (25th percentile) on the training rows only."""

    def __init__(self, conc_idx=None, cand_idx=None, q: float = 25.0):
        self.conc_idx = conc_idx
        self.cand_idx = cand_idx
        self.q = q

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.thr_ = np.array([np.nanpercentile(X[:, c], self.q) for c in self.conc_idx])
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        kmax = max(len(c) for c in self.cand_idx)
        V = np.full((len(X), len(self.cand_idx), kmax), np.nan)
        for j, cc in enumerate(self.cand_idx):
            V[:, j, :len(cc)] = X[:, cc]
        ok = X[:, self.conc_idx] >= self.thr_[None, :]
        Vg = np.where(ok[:, :, None], V, np.nan).reshape(len(X), -1)
        Va = V.reshape(len(X), -1)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                g = np.nanmedian(Vg, axis=1)
                a = np.nanmedian(Va, axis=1)
        return np.column_stack([X, np.where(np.isfinite(g), g, a)])
