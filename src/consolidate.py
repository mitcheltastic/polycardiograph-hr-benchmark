"""Consolidation for Phase 4 (dashboard): all_runs.csv, per_subject_all.csv, headline.json,
00_admin/results_dictionary.md."""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import config as C
from . import engine as E
from .experiments import PRED_DIR, REGISTRY

log = logging.getLogger(__name__)
T = C.TABLES
METRIC_MAP = {"win_mae": "window_mae", "win_rmse": "window_rmse", "win_r2": "window_r2", "win_mape": "window_mape",
              "win_pearson_r": "window_pearson_r", "win_ba_bias": "ba_bias", "win_ba_loa_low": "ba_loa_low",
              "win_ba_loa_high": "ba_loa_high", "win_coverage": "coverage", "win_n": "n_windows",
              "rec_mae": "recording_mae", "rec_rmse": "recording_rmse", "rec_r": "recording_pearson_r"}
BAND = ["mae_hr_le90", "mae_hr_90_110", "mae_hr_110_130", "mae_hr_130_150", "mae_hr_gt150"]
COLS = ["run_id", "phase", "block", "track", "feature_version", "unit_cfg", "channels", "n_channels", "families", "ctx",
        "method", "model", "approach", "tuned", "cv_scheme", "nested", "selection_nested", "inner_cv",
        *METRIC_MAP.values(), *BAND, "mae_B", "mae_A", "frac_err_gt5", "frac_err_gt10", "n_features", "time_s",
        "has_oof_predictions"]


def _approach(m: str) -> tuple[str, str]:
    if m.startswith("nml_"):
        return "no_ml", m
    for pre, ap in [("nestedA", "nested_selection_tuning"), ("tuned", "tuned"), ("gate", "gated"), ("stack", "stacking"),
                    ("ens", "ensemble"), ("resid", "residual")]:
        if m.startswith(pre):
            return ap, m.split(":", 1)[1]
    return ("dummy" if m == "Dummy" else "plain"), m


def tidy_registry() -> pd.DataFrame:
    R = pd.read_parquet(REGISTRY)
    p2 = R["phase"].isin(["pilot", "grid", "confirm"])
    R.loc[p2, "block"] = "p2_" + R.loc[p2, "phase"]
    R.loc[p2, "phase"] = "2"
    R.loc[p2, "feature_version"] = "p2-v1"
    R.loc[p2, "unit_cfg"] = "win10s5"
    R.loc[p2, "families"] = "all"
    R.loc[p2, "channels"] = R.loc[p2, "combo"].map(lambda c: "+".join(E.sensor_combo_channels(c)))
    R["n_channels"] = R["channels"].str.count(r"\+") + 1
    R["cv_scheme"] = R["scheme"]
    ap = R["method"].map(_approach)
    R["approach"] = ap.str[0]
    R["model"] = ap.str[1]
    R["tuned"] = R["approach"].isin(["tuned", "nested_selection_tuning"])
    R["selection_nested"] = R["approach"] == "nested_selection_tuning"
    R["nested"] = R["approach"].isin(["tuned", "nested_selection_tuning", "gated", "stacking"])
    k_from_method = R["method"].str.extract(r"x(\d)\]", expand=False)          # tuned[15x3] / optuna15x3]
    k_col = R["inner_k"] if "inner_k" in R else pd.Series(np.nan, index=R.index)
    st3b = T / "phase3b_state.json"
    if st3b.exists():   # Phase 3b gated runs were registered before inner_k was stored in the registry
        k_col = k_col.where(k_col.notna() | (R["phase"] != "3b"), json.loads(st3b.read_text()).get("inner_k"))
    k = k_from_method.where(k_from_method.notna(), k_col.map(lambda v: None if pd.isna(v) else str(int(v))))
    k = k.fillna("5")                                                           # Phase 3a stacking used GroupKFold(5)
    R["inner_cv"] = np.where(R["nested"], "GroupKFold(" + k.astype(str) + ")", "")
    R = R.rename(columns=METRIC_MAP)
    R["has_oof_predictions"] = R["run_id"].map(lambda r: (PRED_DIR / f"{r}.parquet").exists())
    for c in COLS:
        if c not in R:
            R[c] = np.nan
    return R[COLS]


def phase1_rows() -> pd.DataFrame:
    B = pd.read_csv(T / "baselines.csv")
    rows = []
    for r in B.itertuples():
        sig = r.method not in ("mean_train", "status_mean_train")
        rows.append({"run_id": f"p1:{r.level}:{r.method}", "phase": "1", "block": "p1_baselines",
                     "track": "with_ecg" if str(r.channel).startswith("ecg") else ("-" if not sig else "ecg_free"),
                     "feature_version": "-", "unit_cfg": "recording" if r.level == "recording" else "win10s5",
                     "channels": r.channel if sig else "-", "n_channels": 1 if sig else 0, "families": "-", "ctx": False,
                     "method": r.method, "model": r.method, "approach": "no_ml" if sig else "baseline", "tuned": False,
                     "cv_scheme": "loso" if not sig else "none (no fitting)", "nested": False, "selection_nested": False,
                     "inner_cv": "", "window_mae": r.mae, "window_rmse": r.rmse, "window_r2": r.r2, "window_mape": r.mape,
                     "window_pearson_r": r.pearson_r, "ba_bias": r.ba_bias, "ba_loa_low": r.ba_loa_low,
                     "ba_loa_high": r.ba_loa_high, "coverage": r.coverage, "n_windows": r.n,
                     "mae_B": r.mae_B, "mae_A": r.mae_A, "has_oof_predictions": False})
    return pd.DataFrame(rows)


def per_subject_all(runs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for rid in runs.loc[runs.has_oof_predictions == True, "run_id"]:  # noqa: E712
        P = pd.read_parquet(PRED_DIR / f"{rid}.parquet", columns=["subject", "y", "pred"])
        e = P.pred - P.y
        g = pd.DataFrame({"subject": P.subject, "ae": e.abs(), "se": e ** 2, "e": e}).groupby("subject")
        S = pd.DataFrame({"n_windows": g.size(), "mae": g.ae.mean(), "rmse": np.sqrt(g.se.mean()), "bias": g.e.mean(),
                          "max_abs_err": g.ae.max()}).reset_index()
        S.insert(0, "run_id", rid)
        out.append(S)
    return pd.concat(out, ignore_index=True)


def headline() -> dict:
    B = pd.read_csv(T / "phase3b_bootstrap_ci.csv").set_index("config")
    H = pd.read_csv(T / "phase3b_headline_tests.csv")
    s3b = json.loads((T / "phase3b_state.json").read_text())
    R = pd.read_parquet(REGISTRY)

    def entry(cfg_label):
        if cfg_label not in B.index:
            return None
        b = B.loc[cfg_label]
        r = R[R.run_id == b.run_id].iloc[0] if (R.run_id == b.run_id).any() else None
        d = {"run_id": b.run_id, "window_mae": b.mae, "window_mae_ci95": [b.mae_lo, b.mae_hi], "window_rmse": b.rmse,
             "window_rmse_ci95": [b.rmse_lo, b.rmse_hi]}
        if r is not None:
            d.update({"channels": r.channels, "method": r.method, "cv_scheme": r.scheme, "feature_version": r.feature_version,
                      "ba_bias": r.win_ba_bias, "ba_loa": [r.win_ba_loa_low, r.win_ba_loa_high], "recording_mae": r.rec_mae,
                      "recording_rmse": r.rec_rmse, "mae_hr_le90": r.mae_hr_le90, "mae_hr_gt150": r.mae_hr_gt150})
        return d

    trackB = B[B.group == "track B"].sort_values("mae")
    out = {"generated": pd.Timestamp.now().isoformat(timespec="seconds"),
           "ecg_free_headline_nested": entry("Nested headline (track A)"),
           "with_ecg_reference_nested": entry("Nested with-ECG reference"),
           "with_ecg_reference_note": None if "Nested with-ECG reference" in B.index else
           "Nested with-ECG run skipped (over runtime budget); best non-nested with-ECG (Phase 3a, LOSO): "
           "ecg_V3+ecg_V4+ppg_car660+pcg LightGBM, MAE 0.538, RMSE 1.17",
           "best_tuned_trackB": entry(trackB.index[0]) | {"label": trackB.index[0]},
           "references": {k: entry(k) for k in ["Phase 2 best (v1 PPG+ACC ET)", "Phase 3a best (v2 b660+acc+pcg ET)",
                                                 "No-ML best (P2 PPG best single)"]},
           "comparisons": H.to_dict("records"),
           "protocol": {"outer_cv": "LOSO (32 subjects)", "inner_cv": f"GroupKFold({s3b['inner_k']})",
                        "optuna_trials": s3b["n_trials"], "fallbacks_applied": s3b["fallback_level"],
                        "feature_version": s3b["feature_version"], "window": "10 s, step 5 s"}}
    (T / "headline.json").write_text(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return out


DICT_MD = """# Results data dictionary (Phase 4 dashboard inputs)

All files live in `05_results/tables/`. Units: bpm unless stated. Errors are prediction − label.

## all_runs.csv: one row per evaluated configuration (all phases)

| Column | Meaning |
|---|---|
| run_id | Registry hash (12 hex) linking to `04_experiments/predictions/<run_id>.parquet`; Phase 1 baselines use `p1:<level>:<method>` |
| phase | `1` baselines · `2` sensor-level search · `3a` · `3b` |
| block | Pipeline block that produced the run (e.g. `p2_grid`, `b3_screen`, `b4_trackB`, `b3_nestedA`) |
| track | `ecg_free` (no ECG channel used) or `with_ecg` |
| feature_version | `p2-v1` (Phase 2), `p2-v2` (ACF highest peak, harmonic product), `p3-v3` (sensor-specific candidates + quality-aware fusion) |
| unit_cfg | Prediction unit: `win10s5` (10-s windows, 5-s step), `win8s4`, `recording` (whole recording, official median HR) |
| channels | `+`-joined canonical channels (ppg_car660/880, ppg_bra660/880, acc_z, pcg, ecg_I/II/V3/V4) |
| n_channels | Number of channels |
| families | Feature families used (`all` or subset of hr, quality, stat, ibi); fusion features are always included |
| ctx | Context block (status, age, sex, BMI) included |
| method | Full method string (e.g. `ExtraTrees`, `tuned[15x3]:LightGBM`, `gate:ExtraTrees\\|Huber`, `nestedA[...]`) |
| model | Base learner name |
| approach | plain · tuned · nested_selection_tuning · gated · stacking · ensemble · residual · no_ml · baseline · dummy |
| tuned | Hyper-parameters tuned with Optuna inside each outer training fold |
| cv_scheme | Outer evaluation: `loso` (leave-one-subject-out), `groupkfold5` (screening only), `none (no fitting)` |
| nested | Some selection (hyper-parameters, gate thresholds, meta-learner) was learned on inner CV inside the outer fold |
| selection_nested | The channel subset itself was selected inside each outer fold (track A headline) |
| inner_cv | Inner CV scheme where applicable |
| window_mae / window_rmse / window_r2 / window_mape / window_pearson_r | Metrics over all evaluated windows (`src/metrics.py`) |
| ba_bias, ba_loa_low, ba_loa_high | Bland–Altman mean difference and 95% limits of agreement |
| coverage | Fraction of windows with a finite prediction |
| n_windows | Number of evaluated windows (or recordings for `unit_cfg = recording`) |
| recording_mae / recording_rmse / recording_pearson_r | Mean of window predictions per recording vs the official Demographics median HR |
| mae_hr_le90 … mae_hr_gt150 | Window MAE by label-HR band (≤90, 90–110, 110–130, 130–150, >150) |
| mae_B, mae_A | Window MAE before (B) / after (A) running |
| frac_err_gt5, frac_err_gt10 | Fraction of windows with \\|error\\| > 5 / > 10 bpm |
| n_features | Number of model input columns |
| time_s | Approximate wall time (sum of fold fit times / workers) |
| has_oof_predictions | Out-of-fold predictions file exists |

## per_subject_all.csv: long format, one row per (run, subject)

| Column | Meaning |
|---|---|
| run_id | As above |
| subject | Subject number (1–32) |
| n_windows | Windows of that subject |
| mae, rmse, bias, max_abs_err | Subject-level errors (window level) |

## headline.json

- `ecg_free_headline_nested`: track A, fully nested (channel subset + hyper-parameters chosen inside each outer LOSO fold). The unbiased thesis number, with bootstrap 95% CIs (subjects resampled, 2000 reps).
- `with_ecg_reference_nested` / `with_ecg_reference_note`: upper-bound reference.
- `best_tuned_trackB`: best tuned model on the fixed subset b660+acc+pcg (subset chosen on the same data, so optimistic).
- `references`: Phase 2 best, Phase 3a best, best no-ML.
- `comparisons`: paired Wilcoxon signed-rank tests on per-subject MAE (Holm-corrected).
- `protocol`: CV schemes, Optuna trials, runtime fallbacks applied.

## Other Phase 3b tables

`phase3b_trackB_leaderboard.csv`, `phase3b_bootstrap_ci.csv`, `phase3b_headline_tests.csv`, `phase3b_stats_*`,
`phase3b_b3_nestedA_folds.csv` (per outer fold: chosen subset, params, inner MAE), `phase3b_gated.csv`,
`phase3b_v3_recheck.csv`, `phase3b_sensitivity*.{json,csv}`, `phase3b_subject9.csv`, `phase3b_runtime_estimate.csv`,
`phase3b_state.json`.
"""


def main() -> None:
    runs = pd.concat([tidy_registry(), phase1_rows()], ignore_index=True)
    runs.to_csv(T / "all_runs.csv", index=False)
    log.info("all_runs.csv: %d rows (%s)", len(runs), runs.phase.value_counts().to_dict())
    ps = per_subject_all(runs)
    ps.to_csv(T / "per_subject_all.csv", index=False)
    log.info("per_subject_all.csv: %d rows, %d runs", len(ps), ps.run_id.nunique())
    h = headline()
    log.info("headline: %s", json.dumps(h["ecg_free_headline_nested"], default=str)[:400])
    (C.ADMIN / "results_dictionary.md").write_text(DICT_MD, encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
