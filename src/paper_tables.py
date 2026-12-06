"""Phase 4: paper-ready tables T1-T7 -> 05_results/tables/paper_tables.xlsx + CSV + Markdown
(06_reports/tables/). Read-only over existing results; nothing is re-estimated."""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import config as C

log = logging.getLogger(__name__)
T = C.TABLES
MD_DIR = C.REPORTS / "tables"
SHORT = {"ppg_car660": "c660", "ppg_car880": "c880", "ppg_bra660": "b660", "ppg_bra880": "b880", "acc_z": "acc",
         "pcg": "pcg", "ecg_I": "I", "ecg_II": "II", "ecg_V3": "V3", "ecg_V4": "V4"}


def short(ch):
    return "+".join(SHORT.get(c, c) for c in str(ch).split("+"))


def sensors(ch):
    out = []
    for c in str(ch).split("+"):
        k = {"ecg": "ECG", "ppg": "PPG", "acc": "ACC", "pcg": "PCG"}[c.split("_")[0]]
        if k not in out:
            out.append(k)
    return "+".join(out)


def ci(lo, hi, d=2):
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def pfmt(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "–"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def load():
    return {"runs": pd.read_csv(T / "all_runs.csv"), "boot": pd.read_csv(T / "phase3b_bootstrap_ci.csv"),
            "tests": pd.read_csv(T / "phase3b_headline_tests.csv"), "head": json.loads((T / "headline.json").read_text()),
            "trackB": pd.read_csv(T / "phase3b_trackB_leaderboard.csv"), "wil": pd.read_csv(T / "phase3b_stats_wilcoxon_holm_trackB.csv"),
            "fried": json.loads((T / "phase3b_stats_friedman_trackB.json").read_text()),
            "folds": pd.read_csv(T / "phase3b_b3_nestedA_folds.csv"), "marg": pd.read_csv(T / "phase3a_channel_marginal.csv"),
            "sens": json.loads((T / "phase3b_sensitivity.json").read_text()), "s3b": json.loads((T / "phase3b_state.json").read_text())}


# ============================================================================ tables
def t1(d):
    s = d["s3b"]
    rows = [("Dataset", "SensSmartTech v1.0.0 (PhysioNet, DOI 10.13026/fy9p-n277), CC BY 4.0"),
            ("Subjects / recordings", "32 healthy volunteers (18 F / 14 M) / 338 × 30 s recordings (96 before, 242 after treadmill running)"),
            ("Sensors (canonical channels)", "ECG I, II, V3, V4 (500 Hz); PPG carotid & brachial at 660/880 nm (100 Hz; header wavelength tags swapped, corrected); PCG (1 kHz); SCG z-axis accelerometer (≈505 Hz); WFDB copies on a common 1 kHz axis"),
            ("Reference (label)", "60 / median RR of ECG R peaks (8–23 Hz Elgendi, leads I/II/V3, majority vote); reproduces the official median HR with MAE 0.19 bpm"),
            ("Analysis unit", "10-s windows, 5-s step (1690 windows; label HR 55–181 bpm); sensitivity: 8-s/4-s windows (2365), whole recordings (338)"),
            ("Features", "Per channel and window: HR candidates (Welch, spectral peaks, harmonic, ACF, peak count), quality indices, statistics, inter-beat; label-free fusion across channels; versions v1 → v2 → v3 (sensor-specific candidates + quality-aware fusion)"),
            ("Tracks", "ECG-free (PPG/PCG/SCG only; primary) and with-ECG (upper-bound reference)"),
            ("Outer evaluation", "Leave-one-subject-out (32 folds); GroupKFold(5) only for screening (confirmed by LOSO)"),
            ("Nested headline protocol", f"Inside each outer fold: channel subset chosen among 63 (ExtraTrees-200, inner GroupKFold({s['inner_k']})), ExtraTrees tuned by Optuna TPE ({s['n_trials']} trials, median pruner), refit"),
            ("Models compared", "No-ML fusion (median, quality-weighted, in-fold best single); Ridge, Lasso, ElasticNet, Huber, SVR, KNN, RandomForest, ExtraTrees, HistGB, XGBoost, LightGBM, CatBoost, MLP; residual, ensemble, stacking, gated ET|Huber"),
            ("Metrics", "MAE, RMSE, R², MAPE, Pearson r, Bland–Altman bias and 95% LoA (window level); recording-level MAE/RMSE (mean of window predictions vs official median HR); MAE by HR band and activity status; tail fractions"),
            ("Statistics", "Per-subject MAE (N = 32): Friedman + Nemenyi CD, Wilcoxon signed-rank with Holm correction; bootstrap 95% CIs (2000 subject resamples)"),
            ("Software / seed", "Python 3.12, scikit-learn 1.9, XGBoost 3.4, LightGBM 4.7, CatBoost 1.2 (GPU), Optuna 5.1, NeuroKit2 0.3, wfdb 6.1; seed 42")]
    return pd.DataFrame(rows, columns=["Item", "Description"]), \
        f"Runtime fallbacks applied in Phase 3b (pre-approved): {s['fallback_level']}. All numbers are LOSO unless stated."


def t2(d):
    B = d["boot"].set_index("config")
    R = d["runs"].set_index("run_id")
    tests = d["tests"]

    def test_vs_head(label_b):
        r = tests[(tests.a == "Nested headline (track A)") & (tests.b == label_b)]
        return (pfmt(r.p_holm.iloc[0]), f"{int(32 - r.subjects_a_better.iloc[0])}/32") if len(r) else ("–", "–")

    spec = [("Unbiased (nested)", "ECG-free headline: nested subset selection + tuned ExtraTrees (v3)", "Nested headline (track A)", None),
            ("Optimistic", "Gated ExtraTrees|Huber, b660+acc+pcg (v3)", "Gated ET|Huber", None),
            ("Optimistic", "Tuned RandomForest, b660+acc+pcg (v3; best mean rank in track B)", "RandomForest (tuned)", "Track-B best: RandomForest (tuned)"),
            ("Optimistic", "Phase 3a best: ExtraTrees, b660+acc+pcg (v2)", "Phase 3a best (v2 b660+acc+pcg ET)", "Phase 3a best (v2 b660+acc+pcg ET)"),
            ("Optimistic", "Phase 2 best: ExtraTrees, PPG+ACC (v1)", "Phase 2 best (v1 PPG+ACC ET)", "Phase 2 best (v1 PPG+ACC ET)"),
            ("Optimistic", "Best no-ML: in-fold best single PPG candidate (v1)", "No-ML best (P2 PPG best single)", "No-ML best (P2 PPG best single)")]
    rows = []
    for badge, desc, key, tkey in spec:
        b = B.loc[key]
        r = R.loc[b.run_id]
        p, worse = test_vs_head(tkey) if tkey else ("–", "–")
        rows.append({"Trust": badge, "Configuration": desc, "Window MAE": b.mae, "MAE 95% CI": ci(b.mae_lo, b.mae_hi),
                     "Window RMSE": b.rmse, "RMSE 95% CI": ci(b.rmse_lo, b.rmse_hi), "Bias": r.ba_bias,
                     "LoA low": r.ba_loa_low, "LoA high": r.ba_loa_high, "Recording MAE": r.recording_mae,
                     "Recording RMSE": r.recording_rmse, "p vs headline (Holm)": p, "Subjects better than headline": worse})
    we = d["runs"][(d["runs"].track == "with_ecg") & (d["runs"].cv_scheme == "loso") & (d["runs"].unit_cfg == "win10s5")].sort_values("window_mae").iloc[0]
    rows.append({"Trust": "Reference (with ECG)", "Configuration": f"With-ECG best (non-nested): {short(we.channels)} · LightGBM (v2)",
                 "Window MAE": we.window_mae, "MAE 95% CI": "–", "Window RMSE": we.window_rmse, "RMSE 95% CI": "–", "Bias": we.ba_bias,
                 "LoA low": we.ba_loa_low, "LoA high": we.ba_loa_high, "Recording MAE": we.recording_mae,
                 "Recording RMSE": we.recording_rmse, "p vs headline (Holm)": "–", "Subjects better than headline": "–"})
    note = ("Window level, LOSO (32 subjects). 95% CIs: bootstrap over subjects (2000 reps). p: paired Wilcoxon signed-rank on per-subject MAE, "
            "Holm-corrected across the 6 Phase 3b comparisons. 'Optimistic' = some design choices were made on the same data. "
            "The nested with-ECG reference was not run (estimated 4.6 h, over budget).")
    return pd.DataFrame(rows), note


def t3(d):
    R = d["runs"]
    P = R[(R.phase.astype(str) == "2") & (R.cv_scheme == "loso")].copy()
    P["Sensors"] = P.channels.map(sensors)
    rows = []
    for combo, g in P.groupby("Sensors"):
        m = g[g.approach == "plain"].sort_values("window_mae").iloc[0]
        n = g[g.approach == "no_ml"].sort_values("window_mae").iloc[0]
        rows.append({"Track": "with ECG" if "ECG" in combo else "ECG-free", "Sensors": combo, "n channels": int(m.n_channels),
                     "Best model": m.model + (" + ctx" if bool(m.ctx) else ""), "Window MAE": m.window_mae, "Window RMSE": m.window_rmse,
                     "R²": m.window_r2, "Recording MAE": m.recording_mae, "Recording RMSE": m.recording_rmse,
                     "MAE ≤90 bpm": m.mae_hr_le90, "MAE >150 bpm": m.mae_hr_gt150, "Best no-ML MAE": n.window_mae})
    D = pd.DataFrame(rows)
    D = D.sort_values(["Track", "Window MAE"], ascending=[False, True])
    note = "Phase 2 sensor-level search, feature v1, 10-s windows, LOSO; best of 13 models (with or without the context block) per combination. Optimistic (subset chosen on the same data)."
    return D, note


def t4(d):
    L = d["trackB"].set_index("run_id")
    B = d["boot"][d["boot"].group == "track B"].set_index("run_id")
    W = d["wil"].set_index("other")
    ranks = d["fried"]["mean_ranks"]
    best = d["fried"]["best_by_rank"]
    rows = []
    for rid, b in B.sort_values("mae").iterrows():
        r = L.loc[rid]
        lab = b.config
        rows.append({"Model": lab, "Window MAE": b.mae, "MAE 95% CI": ci(b.mae_lo, b.mae_hi), "Window RMSE": b.rmse,
                     "Recording MAE": r.rec_mae, "Recording RMSE": r.rec_rmse, "MAE ≤90 bpm": r.mae_hr_le90, "MAE >150 bpm": r.mae_hr_gt150,
                     "|error|>10 bpm": r.frac_err_gt10, "Mean rank": ranks.get(lab, np.nan),
                     "p vs best rank (Holm)": "best" if lab == best else pfmt(W.p_holm.get(lab, np.nan))})
    f = d["fried"]
    note = (f"Track B: fixed subset b660+acc+pcg (feature v3), outer LOSO, Optuna {d['s3b']['n_trials']} trials with inner GroupKFold({d['s3b']['inner_k']}). "
            f"Friedman χ² = {f['chi2']:.1f}, p = {f['p']:.1e}, Nemenyi CD = {f['nemenyi_cd']:.2f} (k = {f['k']}, N = 32). "
            "Optimistic for all models equally (subset chosen on the same data); the nested headline (T2) is the unbiased number.")
    return pd.DataFrame(rows), note


def t5(d):
    F = d["folds"]
    M = d["marg"]
    rows = []
    for ch in C.PPG_CHANNELS + ["acc_z", "pcg"] + C.ECG_CHANNELS:
        free = M[(M.track == "ecg_free") & (M.model == "mean_of_models") & (M.channel == ch)]
        we = M[(M.track == "with_ecg") & (M.model == "LightGBM") & (M.channel == ch)]
        sel = int(F.subset.str.split("+").map(lambda l: ch in l).sum()) if not ch.startswith("ecg") else None
        rows.append({"Channel": ch, "Short": SHORT[ch], "Nested selection (of 32 folds)": sel if sel is not None else "n/a",
                     "Δ MAE ECG-free subsets": free.delta_with_minus_without.iloc[0] if len(free) else np.nan,
                     "Δ MAE with-ECG subsets": we.delta_with_minus_without.iloc[0] if len(we) else np.nan})
    note = ("Nested selection: how often the channel was in the subset chosen inside each outer LOSO fold (track A, ECG-free pool). "
            "Δ MAE: mean screening MAE (GroupKFold(5), feature v2) of subsets containing the channel minus those without it; "
            "negative = the channel helps. ECG-free: mean over ExtraTrees/LightGBM/Huber over 63 subsets; with-ECG: LightGBM over 960 subsets.")
    return pd.DataFrame(rows), note


def _run(R, **kw):
    q = R
    for k, v in kw.items():
        q = q[q[k] == v]
    return q


def t6(d):
    R = d["runs"]
    L = R[(R.cv_scheme == "loso") & (R.unit_cfg == "win10s5")]
    P2A = "ppg_car660+ppg_car880+ppg_bra660+ppg_bra880+acc_z"
    P2AP = P2A + "+pcg"
    FIX = "ppg_bra660+acc_z+pcg"

    def g(ch, model, fv=None, approach="plain", ctx=False, families="all", phase=None):
        q = L[(L.channels == ch) & (L.model == model) & (L.approach == approach) & (L.ctx.astype(bool) == ctx)]
        if fv:
            q = q[q.feature_version == fv]
        if families is not None:
            q = q[q.families.fillna("all") == families]
        if phase:
            q = q[q.phase.astype(str) == phase]
        return q.sort_values("window_mae").iloc[0]

    rows = []

    def add(approach, config, base_lab, base, new, verdict):
        rows.append({"Approach": approach, "Configuration": config, "Compared with": base_lab, "Baseline MAE": base.window_mae,
                     "Baseline RMSE": base.window_rmse, "Approach MAE": new.window_mae, "Approach RMSE": new.window_rmse,
                     "Δ MAE": new.window_mae - base.window_mae, "Verdict": verdict})

    add("Feature v1 → v2 (ACF highest peak, harmonic product)", "PPG+ACC+PCG · ExtraTrees", "v1", g(P2AP, "ExtraTrees", "p2-v1"),
        g(P2AP, "ExtraTrees", "p2-v2"), "kept")
    add("Feature v2 → v3 (sensor-specific candidates, quality-aware fusion)", "b660+acc+pcg · ExtraTrees", "v2", g(FIX, "ExtraTrees", "p2-v2"),
        g(FIX, "ExtraTrees", "p3-v3"), "kept")
    add("Feature v2 → v3", "all 6 ECG-free · ExtraTrees", "v2", g(P2AP, "ExtraTrees", "p2-v2"), g(P2AP, "ExtraTrees", "p3-v3"), "kept")
    for m in ["ExtraTrees", "LightGBM", "Huber"]:
        add("Residual learning (target = label − fused median)", f"PPG+ACC+PCG · {m} (v2)", f"plain {m}", g(P2AP, m, "p2-v2"),
            g(P2AP, m, "p2-v2", approach="residual"), "rejected" if m != "Huber" else "no effect")
    add("Mean ensemble ExtraTrees + Huber", "PPG+ACC+PCG (v2)", "plain ExtraTrees", g(P2AP, "ExtraTrees", "p2-v2"),
        _run(L, channels=P2AP, approach="ensemble").iloc[0], "rejected")
    add("Nested stacking (ET, LGBM, Huber, Ridge → non-negative Ridge)", "PPG+ACC+PCG (v2)", "plain ExtraTrees", g(P2AP, "ExtraTrees", "p2-v2"),
        _run(L, channels=P2AP, approach="stacking").iloc[0], "rejected")
    add("Gated ExtraTrees|Huber (thresholds on inner CV)", "b660+acc+pcg (v3)", "plain ExtraTrees", g(FIX, "ExtraTrees", "p3-v3"),
        _run(L, channels=FIX, approach="gated").iloc[0], "best fixed-subset model")
    fam = L[(L.channels == FIX) & (L.feature_version == "p2-v2") & (L.model == "ExtraTrees") & (L.approach == "plain")]
    fam = fam[fam.families.fillna("all") != "all"].sort_values("window_mae").iloc[0]
    add(f"Feature-family subset (best: {fam.families}; post hoc)", "b660+acc+pcg · ExtraTrees (v2)", "all families", g(FIX, "ExtraTrees", "p2-v2"),
        fam, "not significant (Friedman p = 0.38)")
    add("Hyper-parameter tuning (Optuna)", "b660+acc+pcg · ExtraTrees (v3)", "default ExtraTrees", g(FIX, "ExtraTrees", "p3-v3"),
        _run(L, channels=FIX, approach="tuned", model="ExtraTrees").iloc[0], "small gain")
    add("Context block (status, age, sex, BMI)", "PPG+ACC · ExtraTrees (v1)", "without ctx", g(P2A, "ExtraTrees", "p2-v1", phase="2"),
        g(P2A, "ExtraTrees", "p2-v1", ctx=True, phase="2"), "no effect (median Δ +0.004 over all models)")
    note = "All LOSO, 10-s windows. Δ MAE < 0 = improvement. Feature-version and approach decisions were taken on the same data (development decisions)."
    return pd.DataFrame(rows), note


def t7(d):
    R = d["runs"]
    rows = []
    b5 = R[(R.block == "b5_settings")]
    for r in b5[b5.unit_cfg == "win8s4"].itertuples():
        w10 = R[(R.channels == r.channels) & (R.model == r.model) & (R.feature_version == r.feature_version) & (R.families == r.families)
                & (R.unit_cfg == "win10s5") & (R.cv_scheme == "loso") & (R.approach == r.approach)].iloc[0]
        rc = b5[(b5.unit_cfg == "recording") & (b5.families == r.families)].iloc[0]
        rows.append({"Comparison": "Window length & unit (Phase 3a)", "Configuration": f"b660+acc+pcg · ExtraTrees [{r.families}] (v2)",
                     "10-s windows: window MAE": w10.window_mae, "10-s windows: recording MAE": w10.recording_mae,
                     "8-s windows: window MAE": r.window_mae, "8-s windows: recording MAE": r.recording_mae,
                     "Whole-recording model: MAE": rc.window_mae, "p (Wilcoxon)": "–"})
    s = d["sens"]
    rows.append({"Comparison": "Window length (Phase 3b, tuned)", "Configuration": f"b660+acc+pcg · {s['model']} tuned (v3)",
                 "10-s windows: window MAE": R[R.run_id == d["s3b"]["trackB_best_run"]].window_mae.iloc[0],
                 "10-s windows: recording MAE": s["rec_mae_win10"],
                 "8-s windows: window MAE": R[R.run_id == d["s3b"]["win8_run"]].window_mae.iloc[0],
                 "8-s windows: recording MAE": s["rec_mae_win8"], "Whole-recording model: MAE": np.nan,
                 "p (Wilcoxon)": f"{s['wilcoxon_p']:.2f} (per-subject recording MAE; 8-s better in {s['subjects_win8_better']}/32)"})
    note = ("Recording MAE = mean of window predictions per recording vs the official median HR. Whole-recording model = features computed on the "
            "full 30-s recording, 338 rows. Conclusion: keep 10-s windows; aggregating window predictions beats modelling whole recordings.")
    return pd.DataFrame(rows), note


# ============================================================================ writers
def to_md(df: pd.DataFrame, title: str, note: str) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
        return str(v).replace("|", "\\|")
    lines = [f"## {title}", "", "| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines + ["", f"*Note.* {note}", ""])


def write_xlsx(tables: list[tuple[str, str, pd.DataFrame, str]]) -> None:
    wb = Workbook()
    wb.remove(wb.active)
    hdr_fill = PatternFill("solid", fgColor="EEF5FE")
    thin = Side(style="thin", color="C2C2C2")
    for sheet, title, df, note in tables:
        ws = wb.create_sheet(sheet)
        ws["A1"] = title
        ws["A1"].font = Font(bold=True, size=12)
        for j, c in enumerate(df.columns, 1):
            cell = ws.cell(row=3, column=j, value=c)
            cell.font = Font(bold=True)
            cell.fill = hdr_fill
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = Border(bottom=thin)
        for i, row in enumerate(df.itertuples(index=False), 4):
            for j, v in enumerate(row, 1):
                if isinstance(v, (float, np.floating)) and np.isnan(v):
                    v = "–"
                cell = ws.cell(row=i, column=j, value=v.item() if hasattr(v, "item") else v)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if isinstance(v, (float, np.floating)):
                    cell.number_format = "0.000" if abs(v) < 10 else "0.00"
        nr = 4 + len(df) + 1
        ws.cell(row=nr, column=1, value=f"Note. {note}").font = Font(italic=True, size=9)
        ws.merge_cells(start_row=nr, start_column=1, end_row=nr, end_column=max(2, len(df.columns)))
        ws.cell(row=nr, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[nr].height = 48
        for j, c in enumerate(df.columns, 1):
            width = max([len(str(c))] + [len(f"{v:.3f}" if isinstance(v, float) else str(v)) for v in df.iloc[:, j - 1]])
            ws.column_dimensions[get_column_letter(j)].width = min(max(10, width + 2), 70)
        ws.freeze_panes = "A4"
    wb.save(T / "paper_tables.xlsx")


def main() -> None:
    d = load()
    specs = [("T1", "Table 1. Dataset and protocol summary", t1), ("T2", "Table 2. Headline result and references", t2),
             ("T3", "Table 3. Sensor-combination results (best model per combination)", t3),
             ("T4", "Table 4. Tuned model comparison (track B)", t4),
             ("T5", "Table 5. Channel selection frequency and marginal contributions", t5),
             ("T6", "Table 6. Approaches tried", t6), ("T7", "Table 7. Sensitivity: window length and prediction unit", t7)]
    out, md = [], ["# Paper tables", "", "*Generated by `src/paper_tables.py` from `05_results/tables/`. Numbers rounded for display.*", ""]
    MD_DIR.mkdir(parents=True, exist_ok=True)
    for sheet, title, fn in specs:
        df, note = fn(d)
        out.append((sheet, title, df, note))
        df.to_csv(MD_DIR / f"{sheet}.csv", index=False)
        (MD_DIR / f"{sheet}.md").write_text(to_md(df, title, note), encoding="utf-8")
        md.append(to_md(df, title, note))
        log.info("%s: %d rows", sheet, len(df))
    write_xlsx(out)
    (MD_DIR / "ALL_TABLES.md").write_text("\n".join(md), encoding="utf-8")
    log.info("paper_tables.xlsx written")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
