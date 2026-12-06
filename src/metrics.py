"""Single source of truth for evaluation metrics (HR regression, bpm)."""
from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE, R2, MAPE (%), Pearson r, Bland-Altman bias and 95% limits of agreement.

    Differences are pred - true. NaN predictions are excluded and reported via `coverage`.
    """
    y = np.asarray(y_true, float)
    p = np.asarray(y_pred, float)
    ok = np.isfinite(y) & np.isfinite(p)
    n_all = int(np.isfinite(y).sum())
    y, p = y[ok], p[ok]
    out = {"n": int(ok.sum()), "coverage": ok.sum() / n_all if n_all else np.nan}
    if len(y) < 2:
        return {**out, **dict.fromkeys(["mae", "rmse", "r2", "mape", "pearson_r", "ba_bias", "ba_loa_low",
                                         "ba_loa_high"], np.nan)}
    d = p - y
    sst = np.sum((y - y.mean()) ** 2)
    sd = d.std(ddof=1)
    out.update(
        mae=float(np.mean(np.abs(d))),
        rmse=float(np.sqrt(np.mean(d ** 2))),
        r2=float(1 - np.sum(d ** 2) / sst) if sst > 0 else np.nan,
        mape=float(np.mean(np.abs(d) / np.abs(y)) * 100),
        pearson_r=float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else np.nan,
        ba_bias=float(d.mean()),
        ba_loa_low=float(d.mean() - 1.96 * sd),
        ba_loa_high=float(d.mean() + 1.96 * sd),
    )
    return out


def _selftest() -> None:
    y = np.array([60.0, 80.0, 100.0, 120.0])
    m = regression_metrics(y, y + 2)
    assert abs(m["mae"] - 2) < 1e-12 and abs(m["ba_bias"] - 2) < 1e-12 and abs(m["pearson_r"] - 1) < 1e-12
    m = regression_metrics(y, np.array([60, np.nan, 100, 120.0]))
    assert m["n"] == 3 and abs(m["coverage"] - 0.75) < 1e-12
    m = regression_metrics(y, np.full(4, y.mean()))
    assert abs(m["r2"]) < 1e-12 and np.isnan(m["pearson_r"])


_selftest()
