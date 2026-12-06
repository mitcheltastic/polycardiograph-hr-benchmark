"""Phase 4: self-contained offline dashboard (07_dashboard/index.html).

All data is embedded as JSON and plotly.js is inlined, so the file opens without internet.
Results are only READ here (all_runs.csv, per_subject_all.csv, headline.json, phase tables, OOF
predictions); nothing is recomputed except presentation-level summaries (e.g. % within +-5 bpm).
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline as po

from . import config as C
from .experiments import PRED_DIR

log = logging.getLogger(__name__)
T = C.TABLES
OUT = C.WORKSPACE / "07_dashboard"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"
BADGE = {"unbiased": ("Unbiased (nested)", SLOT[0]), "optimistic": ("Optimistic (design chosen on same data)", SLOT[1]),
         "reference": ("Reference (with ECG)", GRAY)}
SHORT = {"ppg_car660": "c660", "ppg_car880": "c880", "ppg_bra660": "b660", "ppg_bra880": "b880", "acc_z": "acc",
         "pcg": "pcg", "ecg_I": "I", "ecg_II": "II", "ecg_V3": "V3", "ecg_V4": "V4"}
BANDS = ["mae_hr_le90", "mae_hr_90_110", "mae_hr_110_130", "mae_hr_130_150", "mae_hr_gt150"]
BAND_LAB = ["≤90", "90–110", "110–130", "130–150", ">150"]


def short(ch: str) -> str:
    return "+".join(SHORT.get(c, c) for c in str(ch).split("+"))


def sensors_of(ch: str) -> str:
    s = []
    for c in str(ch).split("+"):
        k = {"ecg": "ECG", "ppg": "PPG", "acc": "ACC", "pcg": "PCG"}.get(c.split("_")[0], c)
        if k not in s:
            s.append(k)
    return "+".join(s)


def layout(**kw) -> dict:
    base = dict(template="plotly_white", font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=12, color=INK),
                colorway=SLOT, margin=dict(l=60, r=30, t=30, b=50), hoverlabel=dict(font_size=12),
                xaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False), yaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False),
                legend=dict(orientation="h", y=-0.18, x=0, font=dict(color=INK2)), paper_bgcolor="white", plot_bgcolor="white")
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return base


def figjson(fig: go.Figure) -> dict:
    return json.loads(fig.to_json())


def preds(run_id: str) -> pd.DataFrame:
    return pd.read_parquet(PRED_DIR / f"{run_id}.parquet")


# ============================================================================ data
def load_inputs() -> dict:
    d = {"runs": pd.read_csv(T / "all_runs.csv"), "ps": pd.read_csv(T / "per_subject_all.csv"),
         "head": json.loads((T / "headline.json").read_text()), "boot": pd.read_csv(T / "phase3b_bootstrap_ci.csv"),
         "wil": pd.read_csv(T / "phase3b_stats_wilcoxon_holm_trackB.csv"),
         "friedB": json.loads((T / "phase3b_stats_friedman_trackB.json").read_text()),
         "marg": pd.read_csv(T / "phase3a_channel_marginal.csv"), "chan": pd.read_csv(T / "phase3a_channel_leaderboard.csv"),
         "folds": pd.read_csv(T / "phase3b_b3_nestedA_folds.csv"), "fam": pd.read_csv(T / "phase3a_family_ablation.csv"),
         "s9": pd.read_csv(T / "phase3b_subject9.csv"), "trackB": pd.read_csv(T / "phase3b_trackB_leaderboard.csv")}
    return d


def key_runs(d) -> dict[str, dict]:
    """Label -> {run_id, badge}. Phase bests, no-ML references, headline, track B (top 15), with-ECG reference."""
    B = d["boot"]
    keys = {}
    ref = B[B.group == "reference"].set_index("config")
    keys["Nested headline (ECG-free)"] = {"run_id": ref.loc["Nested headline (track A)", "run_id"], "badge": "unbiased"}
    keys["Phase 3a best (v2 ET b660+acc+pcg)"] = {"run_id": ref.loc["Phase 3a best (v2 b660+acc+pcg ET)", "run_id"], "badge": "optimistic"}
    keys["Phase 2 best (v1 ET PPG+ACC)"] = {"run_id": ref.loc["Phase 2 best (v1 PPG+ACC ET)", "run_id"], "badge": "optimistic"}
    keys["No-ML best (PPG best single, P2)"] = {"run_id": ref.loc["No-ML best (P2 PPG best single)", "run_id"], "badge": "optimistic"}
    tb = B[B.group == "track B"].sort_values("mae").head(15)
    for r in tb.itertuples():
        keys[f"{r.config} [fixed b660+acc+pcg]"] = {"run_id": r.run_id, "badge": "optimistic"}
    R = d["runs"]
    we = R[(R.track == "with_ecg") & (R.cv_scheme == "loso") & (R.unit_cfg == "win10s5")].sort_values("window_mae").iloc[0]
    keys[f"With-ECG best ({short(we.channels)} {we.model})"] = {"run_id": we.run_id, "badge": "reference"}
    return keys


# ============================================================================ figures
def fig_journey(d, keys) -> dict:
    R = d["runs"].set_index("run_id")
    H = d["head"]
    B = d["boot"].set_index("config")
    stages = [("No-ML best", "No-ML best (P2 PPG best single)", "optimistic"),
              ("Phase 2 best", "Phase 2 best (v1 PPG+ACC ET)", "optimistic"),
              ("Phase 3a best", "Phase 3a best (v2 b660+acc+pcg ET)", "optimistic"),
              ("Phase 3b best tuned", B[B.group == "track B"].sort_values("mae").index[0], "optimistic"),
              ("Phase 3b nested headline", "Nested headline (track A)", "unbiased")]
    x = [f"{s[0]}<br><span style='font-size:10px'>{BADGE[s[2]][0].split(' (')[0]}</span>" for s in stages]
    mae = [B.loc[s[1], "mae"] for s in stages]
    lo = [B.loc[s[1], "mae"] - B.loc[s[1], "mae_lo"] for s in stages]
    hi = [B.loc[s[1], "mae_hi"] - B.loc[s[1], "mae"] for s in stages]
    rmse = [B.loc[s[1], "rmse"] for s in stages]
    col = [BADGE[s[2]][1] for s in stages]
    fig = go.Figure()
    fig.add_bar(x=x, y=mae, marker_color=col, name="Window MAE (bar, 95% CI)",
                error_y=dict(type="data", symmetric=False, array=hi, arrayminus=lo, color=INK, thickness=1),
                text=[f"{v:.2f}" for v in mae], textposition="inside", insidetextanchor="start",
                textfont=dict(color="white", size=12),
                hovertemplate="%{x}<br>MAE %{y:.3f} bpm<extra></extra>")
    fig.add_scatter(x=x, y=rmse, mode="markers+text", marker=dict(symbol="diamond", size=11, color=INK), name="Window RMSE",
                    text=[f"{v:.2f}" for v in rmse], textposition="middle right", hovertemplate="%{x}<br>RMSE %{y:.2f} bpm<extra></extra>")
    we = d["runs"][d["runs"].run_id == [v["run_id"] for k, v in keys.items() if v["badge"] == "reference"][0]].iloc[0]
    for val in (we.window_mae, we.window_rmse):
        fig.add_hline(y=val, line_dash="dash", line_color=GRAY)
    fig.add_scatter(x=[None], y=[None], mode="lines", line=dict(color=GRAY, dash="dash"),
                    name=f"With-ECG reference (MAE {we.window_mae:.2f}, RMSE {we.window_rmse:.2f})")
    fig.update_layout(layout(yaxis=dict(title="bpm (window level, LOSO)", rangemode="tozero"), height=420, bargap=0.45))
    return figjson(fig)


def fig_agreement_summary(d) -> dict:
    R = d["runs"].set_index("run_id")
    B = d["boot"].set_index("config")
    rows = [("Nested headline", "Nested headline (track A)", "unbiased"), ("Phase 2 best", "Phase 2 best (v1 PPG+ACC ET)", "optimistic"),
            ("No-ML best", "No-ML best (P2 PPG best single)", "optimistic")]
    fig = go.Figure()
    fig.add_vrect(x0=-5, x1=5, fillcolor=SLOT[2], opacity=0.10, line_width=0)
    for i, (lab, cfg, bd) in enumerate(rows):
        P = preds(B.loc[cfg, "run_id"])
        e = P.pred - P.y
        bias, sd = e.mean(), e.std(ddof=1)
        within = float((e.abs() <= 5).mean() * 100)
        y = [f"{lab}<br><span style='font-size:10px'>{BADGE[bd][0].split(' (')[0]}</span>"] * 2
        fig.add_scatter(x=[bias - 1.96 * sd, bias + 1.96 * sd], y=y, mode="lines+markers", line=dict(color=BADGE[bd][1], width=4),
                        marker=dict(symbol="line-ns-open", size=14, color=BADGE[bd][1]), showlegend=False,
                        hovertemplate=f"{lab}: 95% LoA %{{x:.2f}} bpm<extra></extra>")
        fig.add_scatter(x=[bias], y=y[:1], mode="markers+text", marker=dict(size=11, color=INK), showlegend=False,
                        text=[f"bias {bias:+.2f} · LoA [{bias - 1.96 * sd:.1f}, {bias + 1.96 * sd:.1f}] · {within:.1f}% within ±5"],
                        textposition="top center", textfont=dict(size=10, color=INK2),
                        hovertemplate=f"{lab}: bias %{{x:.2f}} bpm; {within:.1f}% of windows within ±5 bpm<extra></extra>")
    fig.update_layout(layout(xaxis=dict(title="Prediction − reference (bpm) · shaded zone = ±5 bpm accuracy criterion", range=[-13, 13]),
                             height=320, margin=dict(l=150)))
    return figjson(fig)


def fig_heatmap(d) -> dict:
    R = d["runs"]
    G = R[(R.phase.astype(str) == "2") & (R.cv_scheme == "loso") & (~R.ctx.astype(bool))].copy()
    G["combo"] = G.channels.map(sensors_of)
    order_m = ["nml_best_single", "nml_median", "nml_qweighted", "Dummy", "Ridge", "Lasso", "ElasticNet", "Huber", "SVR", "KNN",
               "RandomForest", "ExtraTrees", "HistGB", "XGBoost", "LightGBM", "CatBoost", "MLP"]
    M = G.pivot_table(index="combo", columns="method", values="window_mae").reindex(columns=order_m)
    M = M.loc[sorted(M.index, key=lambda c: ("ECG" in c, c.count("+"), c))]
    z = np.log10(M.values)
    fig = go.Figure(go.Heatmap(z=z, x=[m.replace("nml_", "No-ML ") for m in M.columns], y=list(M.index), customdata=M.values,
                               colorscale=[[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]],
                               text=np.vectorize(lambda v: f"{v:.2f}")(M.values), texttemplate="%{text}", textfont=dict(size=9),
                               hovertemplate="%{y} · %{x}<br>window MAE %{customdata:.3f} bpm<extra></extra>",
                               colorbar=dict(title="MAE (log)", tickvals=[np.log10(v) for v in [0.5, 1, 2, 5, 10]],
                                             ticktext=["0.5", "1", "2", "5", "10"])))
    fig.update_layout(layout(height=520, margin=dict(l=130, b=110), xaxis=dict(tickangle=-40)))
    return figjson(fig)


def fig_marginal(d, track) -> dict:
    M = d["marg"]
    S = M[(M.track == track) & (M.model == ("mean_of_models" if track == "ecg_free" else "LightGBM"))].sort_values("delta_with_minus_without")
    fig = go.Figure(go.Bar(x=[SHORT[c] for c in S.channel], y=S.delta_with_minus_without, marker_color=SLOT[0] if track == "ecg_free" else SLOT[1],
                           hovertemplate="%{x}: Δ MAE %{y:+.3f} bpm<extra></extra>"))
    fig.add_hline(y=0, line_color=INK)
    fig.update_layout(layout(height=300, yaxis=dict(title="MAE with − without (bpm)")))
    return figjson(fig)


def fig_subsets(d) -> dict:
    L = d["chan"]
    S = L[(L.track == "ecg_free") & (L.scheme == "groupkfold5")]
    B = S.loc[S.groupby("channels").win_mae.idxmin()].sort_values("win_mae", ascending=False)
    Cf = L[(L.track == "ecg_free") & (L.scheme == "loso")].set_index(["channels", "method"]).win_mae
    y = [short(c) for c in B.channels]
    fig = go.Figure()
    fig.add_scatter(x=B.win_rmse, y=y, mode="markers", marker=dict(symbol="diamond", size=7, color=INK), name="RMSE (screen)",
                    hovertemplate="%{y}<br>RMSE %{x:.2f}<extra></extra>")
    fig.add_scatter(x=B.win_mae, y=y, mode="markers", marker=dict(size=9, color=SLOT[0]), name="MAE (screen, best of ET/LGBM/Huber)",
                    customdata=B.method, hovertemplate="%{y}<br>MAE %{x:.3f} · %{customdata}<extra></extra>")
    conf = [(Cf.get((r.channels, r.method)), short(r.channels)) for r in B.itertuples() if (r.channels, r.method) in Cf.index]
    fig.add_scatter(x=[c[0] for c in conf], y=[c[1] for c in conf], mode="markers", name="LOSO-confirmed MAE",
                    marker=dict(symbol="line-ns-open", size=14, color=SLOT[1], line=dict(width=3)),
                    hovertemplate="%{y}<br>LOSO MAE %{x:.3f}<extra></extra>")
    fig.update_layout(layout(height=1100, margin=dict(l=170), xaxis=dict(type="log", title="bpm (window level)",
                                                                        tickvals=[0.8, 1, 1.5, 2, 3, 5, 8]),
                             yaxis=dict(tickfont=dict(size=10)), legend=dict(y=1.02, orientation="h")))
    return figjson(fig)


def fig_selection(d) -> dict:
    F = d["folds"]
    chans = ["ppg_car660", "ppg_car880", "ppg_bra660", "ppg_bra880", "acc_z", "pcg"]
    cnt = [int(F.subset.str.split("+").map(lambda l, c=c: c in l).sum()) for c in chans]
    fig = go.Figure(go.Bar(x=[SHORT[c] for c in chans], y=cnt, marker_color=SLOT[0], text=[f"{c}/{len(F)}" for c in cnt],
                           textposition="outside", hovertemplate="%{x} chosen in %{y} of 32 outer folds<extra></extra>"))
    fig.update_layout(layout(height=300, yaxis=dict(title="Outer folds (of 32)", range=[0, 36])))
    return figjson(fig)


def fig_tuned(d) -> dict:
    B = d["boot"][d["boot"].group == "track B"].sort_values("mae", ascending=True)
    W = d["wil"].set_index("other")
    best = d["friedB"]["best_by_rank"]
    lab = []
    for c in B.config:
        sig = c != best and bool(W["significant_0.05"].get(c, False))
        lab.append(f"{c}{' *' if sig else ''}{' (best rank)' if c == best else ''}")
    col = [SLOT[1] if c.startswith("Gated") else (GRAY if c.startswith("No-ML") else SLOT[0]) for c in B.config]
    head = d["boot"][d["boot"].config == "Nested headline (track A)"].iloc[0]
    fig = go.Figure()
    fig.add_bar(y=lab, x=B.mae, orientation="h", marker_color=col, name="MAE (bar, bootstrap 95% CI)",
                error_x=dict(type="data", symmetric=False, array=B.mae_hi - B.mae, arrayminus=B.mae - B.mae_lo, color=INK, thickness=1),
                hovertemplate="%{y}<br>MAE %{x:.3f}<extra></extra>")
    fig.add_scatter(y=lab, x=B.rmse, mode="markers", marker=dict(symbol="diamond", size=9, color=INK), name="RMSE",
                    hovertemplate="%{y}<br>RMSE %{x:.2f}<extra></extra>")
    fig.add_vline(x=head.mae, line_dash="dash", line_color=SLOT[2], annotation_text=f"Nested headline MAE {head.mae:.2f} (unbiased)",
                  annotation_font_size=10, annotation_font_color=INK2)
    fig.update_layout(layout(height=560, margin=dict(l=260), xaxis=dict(type="log", title="bpm (window level, LOSO)",
                                                                       tickvals=[0.5, 0.75, 1, 1.5, 2, 3, 5, 8]),
                             yaxis=dict(autorange="reversed")))
    return figjson(fig)


def fig_bands(d, keys) -> dict:
    R = d["runs"].set_index("run_id")
    sel = [("Nested headline (ECG-free)", SLOT[0], "solid"), ("Gated ET|Huber [fixed b660+acc+pcg]", SLOT[1], "solid"),
           ("RandomForest (tuned) [fixed b660+acc+pcg]", SLOT[2], "solid"), ("XGBoost (tuned) [fixed b660+acc+pcg]", SLOT[3], "solid"),
           ("Phase 2 best (v1 ET PPG+ACC)", SLOT[4], "dot"), ("No-ML best (PPG best single, P2)", GRAY, "dash")]
    fig = go.Figure()
    for lab, c, dash in sel:
        if lab not in keys:
            continue
        r = R.loc[keys[lab]["run_id"]]
        fig.add_scatter(x=BAND_LAB, y=[r[b] for b in BANDS], mode="lines+markers", name=f"{lab} · {BADGE[keys[lab]['badge']][0].split(' (')[0]}",
                        line=dict(color=c, width=2.5, dash=dash), marker=dict(size=8),
                        hovertemplate=f"{lab}<br>%{{x}} bpm: MAE %{{y:.2f}}<extra></extra>")
    fig.update_layout(layout(height=420, xaxis=dict(title="Reference HR band (bpm)"), yaxis=dict(title="Window MAE (bpm)", rangemode="tozero"),
                             legend=dict(y=-0.3)))
    return figjson(fig)


def fig_family(d) -> dict:
    F = d["fam"]
    fig = go.Figure()
    for (chs, c) in zip(F.channels.unique(), [SLOT[0], SLOT[2]]):
        S = F[F.channels == chs].sort_values("win_mae")
        order = F[F.channels == F.channels.unique()[0]].sort_values("win_mae").families.tolist()
        S = S.set_index("families").reindex(order).reset_index()
        fig.add_bar(y=S.families.str.replace("+", " + "), x=S.win_mae, name=short(chs), marker_color=c, orientation="h",
                    hovertemplate=f"{short(chs)} · %{{y}}<br>MAE %{{x:.3f}}<extra></extra>")
    fig.update_layout(layout(height=560, barmode="group", xaxis=dict(title="Window MAE (bpm, LOSO, ExtraTrees)", range=[0.7, 1.1]),
                             yaxis=dict(autorange="reversed"), margin=dict(l=170)))
    return figjson(fig)


def fig_subjects(d, keys) -> dict:
    ps = d["ps"]
    sel = ["Nested headline (ECG-free)", "Gated ET|Huber [fixed b660+acc+pcg]", "RandomForest (tuned) [fixed b660+acc+pcg]",
           "Phase 3a best (v2 ET b660+acc+pcg)", "Phase 2 best (v1 ET PPG+ACC)", "No-ML best (PPG best single, P2)"]
    fig = go.Figure()
    rng = np.random.default_rng(0)
    for i, lab in enumerate(sel):
        S = ps[ps.run_id == keys[lab]["run_id"]]
        x = i + rng.uniform(-0.15, 0.15, len(S))
        c = [SLOT[1] if s == 9 else BADGE[keys[lab]["badge"]][1] for s in S.subject]
        fig.add_scatter(x=x, y=S.mae, mode="markers", marker=dict(size=[11 if s == 9 else 7 for s in S.subject], color=c,
                        line=dict(width=1, color="white")), customdata=np.stack([S.subject, S.rmse, S.bias], -1),
                        hovertemplate=f"{lab}<br>subject %{{customdata[0]}}: MAE %{{y:.2f}}, RMSE %{{customdata[1]:.2f}}, bias %{{customdata[2]:+.2f}}<extra></extra>",
                        showlegend=False)
        fig.add_scatter(x=[i - 0.28, i + 0.28], y=[S.mae.median()] * 2, mode="lines", line=dict(color=INK, width=3), showlegend=False,
                        hoverinfo="skip")
    fig.update_layout(layout(height=440, yaxis=dict(type="log", title="Per-subject MAE (bpm, log)", tickvals=[0.2, 0.5, 1, 2, 5, 10]),
                             xaxis=dict(tickvals=list(range(len(sel))), ticktext=[s.replace(" [fixed b660+acc+pcg]", "<br>[fixed subset]")
                                                                                 .replace(" (", "<br>(") for s in sel], tickfont=dict(size=10)),
                             margin=dict(b=90)))
    return figjson(fig)


def fig_error_hist(d, keys) -> dict:
    fig = go.Figure()
    fig.add_vrect(x0=-5, x1=5, fillcolor=SLOT[2], opacity=0.08, line_width=0)
    for lab, c in [("Nested headline (ECG-free)", SLOT[0]), ("Phase 2 best (v1 ET PPG+ACC)", SLOT[4]), ("No-ML best (PPG best single, P2)", GRAY)]:
        P = preds(keys[lab]["run_id"])
        e = (P.pred - P.y).clip(-20, 20).round(2)
        fig.add_histogram(x=e, name=lab, marker_color=c, opacity=0.55, xbins=dict(start=-20, end=20, size=0.5),
                          histnorm="percent", hovertemplate=f"{lab}<br>error %{{x}} bpm: %{{y:.1f}}% of windows<extra></extra>")
    fig.update_layout(layout(height=380, barmode="overlay", xaxis=dict(title="Prediction − reference (bpm; clipped at ±20)"),
                             yaxis=dict(title="% of windows", type="log"), legend=dict(y=-0.25)))
    return figjson(fig)


def fig_ba(d, keys) -> tuple[dict, dict, dict]:
    P = preds(keys["Nested headline (ECG-free)"]["run_id"])
    m, e = (P.pred + P.y) / 2, P.pred - P.y
    bias, sd = float(e.mean()), float(e.std(ddof=1))
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    stats = {"bias": bias, "lo": lo, "hi": hi, "within5": float((e.abs() <= 5).mean() * 100), "n": int(len(P))}
    fig = go.Figure()
    fig.add_hrect(y0=-5, y1=5, fillcolor=SLOT[2], opacity=0.08, line_width=0)
    fig.add_scatter(x=m.round(2), y=e.round(2), mode="markers", marker=dict(size=5, color=SLOT[0], opacity=0.55),
                    customdata=np.stack([P.subject, P.y.round(1), P.pred.round(1)], -1),
                    hovertemplate="subject %{customdata[0]}<br>reference %{customdata[1]} · predicted %{customdata[2]} bpm<br>difference %{y:+.2f}<extra></extra>",
                    name="windows")
    for v, lab, dash in [(bias, f"bias {bias:+.2f}", "solid"), (hi, f"+LoA {hi:+.2f}", "dash"), (lo, f"−LoA {lo:+.2f}", "dash")]:
        fig.add_hline(y=v, line_dash=dash, line_color=INK, annotation_text=lab, annotation_position="right", annotation_font_size=10)
    fig.update_layout(layout(height=440, xaxis=dict(title="Mean of prediction and reference (bpm)"), yaxis=dict(title="Prediction − reference (bpm)"),
                             showlegend=False, margin=dict(r=90)))
    fig2 = go.Figure()
    lim = [50, 185]
    fig2.add_scatter(x=lim + lim[::-1], y=[lim[0] - 5, lim[1] - 5, lim[1] + 5, lim[0] + 5], fill="toself", fillcolor="rgba(0,184,148,0.10)",
                     line=dict(width=0), hoverinfo="skip", name="±5 bpm")
    fig2.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=INK, dash="dash", width=1), name="identity", hoverinfo="skip")
    fig2.add_scatter(x=P.y.round(2), y=P.pred.round(2), mode="markers", marker=dict(size=5, color=SLOT[0], opacity=0.5), name="windows",
                     customdata=P.subject, hovertemplate="subject %{customdata}<br>reference %{x:.1f} · predicted %{y:.1f} bpm<extra></extra>")
    fig2.update_layout(layout(height=440, xaxis=dict(title="Reference HR (ECG, bpm)", range=lim), yaxis=dict(title="Predicted HR (ECG-free, bpm)", range=lim)))
    return figjson(fig), figjson(fig2), stats


# ============================================================================ runs table data
def runs_records(d) -> list[dict]:
    R = d["runs"].copy()
    R["badge"] = np.where(R.track == "with_ecg", "reference", np.where(R.selection_nested.astype(bool), "unbiased", "optimistic"))
    R["sensors"] = R.channels.map(sensors_of)
    R["ch"] = R.channels.map(short)
    keep = ["run_id", "badge", "phase", "track", "sensors", "ch", "model", "approach", "feature_version", "unit_cfg", "cv_scheme",
            "nested", "tuned", "families", "ctx", "window_mae", "window_rmse", "window_r2", "ba_bias", "ba_loa_low", "ba_loa_high",
            "recording_mae", "recording_rmse", *BANDS, "mae_B", "mae_A", "frac_err_gt5", "frac_err_gt10", "n_features"]
    R = R[keep]
    for c in R.select_dtypes("number").columns:
        R[c] = R[c].round(4)
    R["phase"] = R.phase.astype(str)
    return json.loads(R.to_json(orient="records"))


# ============================================================================ HTML
def build() -> dict:
    d = load_inputs()
    keys = key_runs(d)
    H = d["head"]
    hd = H["ecg_free_headline_nested"]
    ba, pvr, bastats = fig_ba(d, keys)
    figs = {"journey": fig_journey(d, keys), "agree": fig_agreement_summary(d), "heat": fig_heatmap(d),
            "marg_free": fig_marginal(d, "ecg_free"), "marg_ecg": fig_marginal(d, "with_ecg"), "subsets": fig_subsets(d),
            "select": fig_selection(d), "tuned": fig_tuned(d), "bands": fig_bands(d, keys), "family": fig_family(d),
            "subjects": fig_subjects(d, keys), "errhist": fig_error_hist(d, keys), "ba": ba, "pvr": pvr}
    comps = {c["b"]: c for c in H["comparisons"] if c["a"].startswith("Nested")}
    p2 = comps.get("Phase 2 best (v1 PPG+ACC ET)", {})
    nml = comps.get("No-ML best (P2 PPG best single)", {})
    s9 = d["s9"].set_index("config")
    data = {"runs": runs_records(d), "figs": figs, "keys": keys,
            "head": {"mae": hd["window_mae"], "mae_ci": hd["window_mae_ci95"], "rmse": hd["window_rmse"], "rmse_ci": hd["window_rmse_ci95"],
                     "bias": bastats["bias"], "lo": bastats["lo"], "hi": bastats["hi"], "within5": bastats["within5"],
                     "rec_mae": hd["recording_mae"], "rec_rmse": hd["recording_rmse"], "n_windows": bastats["n"], "n_subjects": 32,
                     "p_p2": p2.get("p_holm"), "better_p2": p2.get("subjects_a_better"), "p_nml": nml.get("p_holm"),
                     "better_nml": nml.get("subjects_a_better")},
            "s9": {"plain": float(s9.loc["[fusion feature] fused median (all candidates)", "subject9_mae"]),
                   "qw": float(s9.loc["[fusion feature] fus3 quality-weighted median", "subject9_mae"]),
                   "nested": float(s9.loc["Nested headline (v3)", "subject9_mae"]),
                   "xgb": float(s9.loc["XGBoost (tuned) (v3)", "subject9_mae"])},
            "proto": H["protocol"], "withecg_note": H.get("with_ecg_reference_note")}
    blob = json.dumps(data, separators=(",", ":"), default=float).replace("</", "<\\/")
    html = TEMPLATE.replace("/*PLOTLYJS*/", po.get_plotlyjs()).replace("/*DATA*/", blob)
    OUT.mkdir(exist_ok=True)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    size = (OUT / "index.html").stat().st_size
    log.info("dashboard written: %s (%.2f MB, %d runs, %d figures)", OUT / "index.html", size / 1e6, len(data["runs"]), len(figs))
    return {"size_mb": size / 1e6}


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Polycardiograph HR Benchmark — results dashboard</title>
<style>
:root{--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--bg:#f9f9f9;--surface:#fff;--blue:#257de0;--orange:#f47230;--aqua:#00b894;--gray:#8a8a8a}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg);font-size:14px;line-height:1.45}
header{background:var(--surface);border-bottom:1px solid var(--grid);padding:14px 24px}
header h1{font-size:19px;margin:0 0 2px}header p{margin:0;color:var(--ink2);font-size:13px}
nav{display:flex;gap:4px;padding:0 24px;background:var(--surface);border-bottom:1px solid var(--grid);position:sticky;top:0;z-index:5;flex-wrap:wrap}
nav button{border:0;background:none;padding:11px 14px;font:inherit;color:var(--ink2);cursor:pointer;border-bottom:3px solid transparent}
nav button.active{color:var(--ink);border-bottom-color:var(--blue);font-weight:600}nav button:hover{color:var(--ink)}
main{max-width:1280px;margin:0 auto;padding:20px 24px 60px}section{display:none}section.active{display:block}
.card{background:var(--surface);border:1px solid var(--grid);border-radius:10px;padding:16px 18px;margin-bottom:18px}
.card h2{font-size:16px;margin:0 0 4px}.card h3{font-size:14px;margin:0 0 4px}
.how{color:var(--ink2);font-size:12.5px;margin:6px 0 0}.how b{color:var(--ink)}
.grid{display:grid;gap:18px}.g2{grid-template-columns:1fr 1fr}.g3{grid-template-columns:repeat(3,1fr)}.g6{grid-template-columns:repeat(6,1fr)}
@media(max-width:1000px){.g2,.g3{grid-template-columns:1fr}.g6{grid-template-columns:repeat(2,1fr)}}
.kpi{background:var(--surface);border:1px solid var(--grid);border-radius:10px;padding:12px 14px}
.kpi .v{font-size:26px;font-weight:600}.kpi .l{color:var(--ink2);font-size:12px}.kpi .s{color:var(--ink2);font-size:11.5px;margin-top:2px}
.badge{display:inline-block;font-size:10.5px;font-weight:600;padding:1px 7px;border-radius:999px;border:1.5px solid;white-space:nowrap;vertical-align:middle;margin:2px 0}
.badge.unbiased{color:#1757ac;border-color:var(--blue);background:#eef5fe}.badge.optimistic{color:#a1441a;border-color:var(--orange);background:#fef3ec}
.badge.reference{color:#444;border-color:var(--gray);background:#f2f2f2}
.lead{font-size:16px;margin:4px 0 0}
.filters{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:end;margin-bottom:10px}.filters label{font-size:12px;color:var(--ink2);display:flex;flex-direction:column;gap:3px}
select,input[type=text]{font:inherit;font-size:13px;padding:5px 7px;border:1px solid var(--axis);border-radius:6px;background:#fff;min-width:120px}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:5px 7px;border-bottom:1px solid var(--grid);text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#fff;cursor:pointer;color:var(--ink2);font-weight:600}
th:hover{color:var(--ink)}td.num{text-align:right}.tablewrap{max-height:520px;overflow:auto;border:1px solid var(--grid);border-radius:8px}
.small{font-size:12px;color:var(--ink2)}dl{margin:0}dt{font-weight:600;margin-top:10px}dd{margin:2px 0 0 0;color:#333}
ul{margin:6px 0 0 18px;padding:0}li{margin:3px 0}
.pipe{width:100%;height:auto}.legendrow{display:flex;gap:10px;flex-wrap:wrap;margin-top:6px}
</style></head><body>
<header><h1>Polycardiograph HR Benchmark: heart-rate estimation from synchronous ECG, PPG, PCG and SCG</h1>
<p>SensSmartTech database (PhysioNet) · 32 subjects · 338 recordings · results of Phases 1–3b · every number is badged:
<span class="badge unbiased">Unbiased (nested)</span> <span class="badge optimistic">Optimistic (design chosen on same data)</span> <span class="badge reference">Reference (with ECG)</span></p></header>
<nav id="tabs"></nav>
<main>
<section id="overview">
 <div class="card"><h2>Main finding <span class="badge unbiased">Unbiased (nested)</span></h2><p class="lead" id="finding"></p></div>
 <div class="grid g6" id="kpis"></div>
 <div class="card" style="margin-top:18px"><h2>How the best ECG-free result improved, stage by stage</h2><div id="f_journey"></div>
  <p class="how"><b>How to read this:</b> each bar is the typical error (MAE) of the best ECG-free method at that stage (shorter is better, whiskers = 95% range over subjects); black diamonds are RMSE, which punishes large misses; dashed grey lines show what is possible when ECG itself is used.</p></div>
 <div class="card"><h2>Agreement with the ECG reference</h2><div id="f_agree"></div>
  <p class="how"><b>How to read this:</b> the dot is the average difference from the ECG reference (bias) and the line spans where 95% of window errors fall; the shaded zone is a common ±5 bpm accuracy criterion — a line fully inside it means 95% of readings are within 5 bpm.</p></div>
</section>
<section id="explore">
 <div class="card"><h2>Explore all runs</h2><p class="small">All 1752 evaluated configurations from every phase. Filter, then click a column header to sort. Badges tell you how much to trust a number.</p>
 <div class="filters" id="filters"></div>
 <div class="small" id="count"></div>
 <div class="tablewrap"><table id="runtable"><thead></thead><tbody></tbody></table></div>
 <p class="how"><b>How to read this:</b> each row is one model trained and tested without ever seeing the test subject; MAE and RMSE are in beats per minute (lower is better). Only the first 300 matching rows are shown — narrow the filters or sort to find more.</p></div>
 <div class="card"><h2>Typical error vs large-miss error for the filtered runs</h2><div id="f_scatter"></div>
  <p class="how"><b>How to read this:</b> every point is one run; further left = smaller typical error, lower = fewer large misses, so the best runs sit in the bottom-left corner. Hover a point to see its configuration.</p></div>
</section>
<section id="sensors">
 <div class="card"><h2>Sensor combination × method (Phase 2, feature v1) <span class="badge optimistic">Optimistic</span></h2><div id="f_heat"></div>
  <p class="how"><b>How to read this:</b> each cell is the typical error of one method using one set of sensors; darker = larger error. The top block never uses ECG; the bottom block does (and is near-trivial because the reference heart rate comes from ECG).</p></div>
 <div class="grid g2">
  <div class="card"><h3>What each ECG-free channel adds <span class="badge optimistic">Optimistic</span></h3><div id="f_marg_free"></div>
   <p class="how"><b>How to read this:</b> bars below zero mean that adding the channel lowers the error on average across all channel combinations; PCG and the accelerometer help most, 880 nm PPG slightly hurts.</p></div>
  <div class="card"><h3>What each channel adds when ECG is allowed <span class="badge reference">Reference (with ECG)</span></h3><div id="f_marg_ecg"></div>
   <p class="how"><b>How to read this:</b> same idea for combinations containing ECG; chest leads V3 and V4 help, limb leads I and II hurt.</p></div>
 </div>
 <div class="grid g2">
  <div class="card"><h3>All 63 ECG-free channel subsets, ranked <span class="badge optimistic">Optimistic</span></h3><div id="f_subsets"></div>
   <p class="how"><b>How to read this:</b> each row is a channel subset; blue dot = typical error, black diamond = large-miss error, orange tick = error confirmed with the stricter leave-one-subject-out test. Best subsets are at the top.</p></div>
  <div class="card"><h3>Which channels the unbiased (nested) procedure picked <span class="badge unbiased">Unbiased (nested)</span></h3><div id="f_select"></div>
   <p class="how"><b>How to read this:</b> the nested procedure chose its own channels 32 times, each time without the test subject; tall bars = channels chosen almost every time, i.e. a stable, trustworthy choice.</p></div>
 </div>
</section>
<section id="models">
 <div class="card"><h2>Tuned models on the fixed channel subset b660+acc+pcg <span class="badge optimistic">Optimistic</span></h2><div id="f_tuned"></div>
  <p class="how"><b>How to read this:</b> bars show typical error with a 95% range; a * marks models significantly worse than the best-ranked one; the green dashed line is the unbiased nested result, which is statistically as good as the best of these.</p></div>
 <div class="card"><h2>Error by heart-rate band</h2><div id="f_bands"></div>
  <p class="how"><b>How to read this:</b> each line shows how the typical error changes from rest (left) to high heart rate after running (right); flat, low lines are best. Simple signal processing (grey) fails badly above 150 bpm.</p></div>
 <div class="card"><h2>Feature-family ablation (ExtraTrees, LOSO) <span class="badge optimistic">Optimistic</span></h2><div id="f_family"></div>
  <p class="how"><b>How to read this:</b> each bar keeps only some feature groups (the fused heart-rate estimates are always kept); bars of nearly equal height mean the extra feature groups add little.</p></div>
</section>
<section id="subjects">
 <div class="card"><h2>Error per subject for key runs</h2><div id="f_subjects"></div>
  <p class="how"><b>How to read this:</b> each dot is one person's typical error; the black line is the median person; the larger orange dot is subject 9, the hardest case. Hover a dot for details.</p></div>
 <div class="card"><h2>The subject-9 story</h2><p id="s9"></p></div>
 <div class="card"><h2>Distribution of window errors</h2><div id="f_errhist"></div>
  <p class="how"><b>How to read this:</b> the height shows what share of 10-second windows had a given error (log scale); a tall, narrow peak at zero with thin tails is best, and the shaded zone marks ±5 bpm.</p></div>
</section>
<section id="agreement">
 <div class="card"><h2>Bland–Altman plot, nested ECG-free headline <span class="badge unbiased">Unbiased (nested)</span></h2><div id="f_ba"></div>
  <p class="how"><b>How to read this:</b> each dot is one 10-second window; height = how far the prediction was from the ECG reference; the solid line is the average offset, dashed lines bound 95% of errors, and the shaded band is ±5 bpm.</p></div>
 <div class="card"><h2>Predicted vs reference heart rate <span class="badge unbiased">Unbiased (nested)</span></h2><div id="f_pvr"></div>
  <p class="how"><b>How to read this:</b> perfect predictions lie on the dashed diagonal; the shaded band is within ±5 bpm of the reference. Points far from the band are the rare large misses.</p></div>
</section>
<section id="methods">
 <div class="card"><h2>Pipeline</h2>
 <svg class="pipe" viewBox="0 0 1180 150" role="img" aria-label="Pipeline: data, windows, features, models, evaluation">
  <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#666"/></marker></defs>
  <g font-family="system-ui,Segoe UI,sans-serif" font-size="13">
  <g><rect x="10" y="25" width="200" height="100" rx="10" fill="#eef5fe" stroke="#257de0"/><text x="110" y="55" text-anchor="middle" font-weight="600">1. Data</text><text x="110" y="78" text-anchor="middle" fill="#444">ECG · PPG ×4 · PCG · SCG</text><text x="110" y="98" text-anchor="middle" fill="#444">32 subjects, 338 × 30 s</text></g>
  <g><rect x="250" y="25" width="200" height="100" rx="10" fill="#eef5fe" stroke="#257de0"/><text x="350" y="55" text-anchor="middle" font-weight="600">2. Windows</text><text x="350" y="78" text-anchor="middle" fill="#444">10 s, step 5 s (1690)</text><text x="350" y="98" text-anchor="middle" fill="#444">label = ECG median RR</text></g>
  <g><rect x="490" y="25" width="200" height="100" rx="10" fill="#eef5fe" stroke="#257de0"/><text x="590" y="55" text-anchor="middle" font-weight="600">3. Features</text><text x="590" y="78" text-anchor="middle" fill="#444">per channel, per window</text><text x="590" y="98" text-anchor="middle" fill="#444">HR estimates + quality</text></g>
  <g><rect x="730" y="25" width="200" height="100" rx="10" fill="#eef5fe" stroke="#257de0"/><text x="830" y="55" text-anchor="middle" font-weight="600">4. Models</text><text x="830" y="78" text-anchor="middle" fill="#444">no-ML fusion · 12 learners</text><text x="830" y="98" text-anchor="middle" fill="#444">gated · stacked · tuned</text></g>
  <g><rect x="970" y="25" width="200" height="100" rx="10" fill="#fef3ec" stroke="#f47230"/><text x="1070" y="55" text-anchor="middle" font-weight="600">5. Evaluation</text><text x="1070" y="78" text-anchor="middle" fill="#444">leave-one-subject-out</text><text x="1070" y="98" text-anchor="middle" fill="#444">nested selection + tuning</text></g>
  <g stroke="#666" stroke-width="2" marker-end="url(#ar)"><line x1="212" y1="75" x2="246" y2="75"/><line x1="452" y1="75" x2="486" y2="75"/><line x1="692" y1="75" x2="726" y2="75"/><line x1="932" y1="75" x2="966" y2="75"/></g>
  </g></svg>
 <p class="how"><b>How to read this:</b> signals are cut into 10-second windows, each channel is summarised into features, models combine them, and every score comes from people the model never saw during training.</p></div>
 <div class="grid g2">
 <div class="card"><h2>Glossary</h2><dl>
  <dt>MAE (mean absolute error)</dt><dd>The average size of the error, in beats per minute. 0.8 bpm means predictions are typically 0.8 bpm away from the ECG reference.</dd>
  <dt>RMSE (root-mean-square error)</dt><dd>Like MAE but squares errors first, so a few large misses raise it a lot. A big gap between RMSE and MAE means rare but large errors.</dd>
  <dt>R² (coefficient of determination)</dt><dd>Share of the heart-rate variation explained by the model; 1 is perfect, 0 is no better than always guessing the average.</dd>
  <dt>Bias and limits of agreement (LoA)</dt><dd>From a Bland–Altman analysis: bias is the average over- or under-estimate; 95% of individual errors fall between the two limits.</dd>
  <dt>LOSO (leave-one-subject-out)</dt><dd>Train on 31 people, test on the 32nd, repeat for everyone. Scores therefore reflect performance on new people.</dd>
  <dt>Nested cross-validation</dt><dd>All choices (which channels, which settings) are made inside each training split using only training people, so the test person never influences any choice. This gives the unbiased headline.</dd>
  <dt>Optimistic</dt><dd>The model was tested fairly, but some design choices (e.g. which channels) were picked after looking at results on the same 32 people, so the score may be slightly flattering.</dd>
  <dt>ECG-free track</dt><dd>Models that never see ECG. The reference heart rate is computed from ECG, so ECG-based models are near-trivial; the ECG-free result is the interesting one.</dd>
  <dt>PPG / PCG / SCG</dt><dd>Light-based pulse sensor (carotid and brachial, 660 and 880 nm) / heart-sound microphone / chest accelerometer (seismocardiogram).</dd>
 </dl></div>
 <div class="card"><h2>Limitations</h2><ul>
  <li><b>Design decisions on the same data.</b> Feature versions and some settings were chosen while looking at results from these 32 people; the nested headline protects channel and setting choices, but only an external test set removes all doubt.</li>
  <li><b>Only 32 subjects.</b> Confidence ranges are wide and many models cannot be told apart statistically; one subject (9) dominates the largest errors.</li>
  <li><b>Reference comes from ECG.</b> ECG-free models learn to imitate an ECG-derived heart rate; ECG-based results are an upper bound, not a fair competitor.</li>
  <li><b>Reduced tuning budget.</b> Inner 3-fold splits and 15 search trials per model (pre-approved runtime fallbacks).</li>
  <li id="ecgnote"></li></ul>
  <h2 style="margin-top:14px">Data and citation</h2>
  <p class="small">SensSmartTech database v1.0.0, PhysioNet, DOI <a href="https://doi.org/10.13026/fy9p-n277">10.13026/fy9p-n277</a> (CC BY 4.0).
  Lazović A., Atanasoski V., Tadić P., Djordjević N., Tiosavljević M., Ivanović M. D., Hadžievski L., Ristić A., Vukčević V., Petrović J.
  <i>Synchronous post-exercise electrocardiogram, phonocardiogram, photoplethysmograms and seismocardiogram.</i> Scientific Data 12, 1452 (2025).
  Goldberger A. et al. <i>PhysioBank, PhysioToolkit, and PhysioNet.</i> Circulation 101(23):e215–e220 (2000).</p>
  <p class="small" id="proto"></p></div>
 </div>
</section>
</main>
<script>/*PLOTLYJS*/</script>
<script>
window.__errors=[];window.addEventListener('error',e=>{window.__errors.push(String(e.message));document.body.dataset.status='errors';});
const D=/*DATA*/;
const TABS=[["overview","Overview"],["explore","Explore all runs"],["sensors","Sensors"],["models","Models"],["subjects","Subjects"],["agreement","Agreement"],["methods","Methods & glossary"]];
const FIGS={overview:["journey","agree"],sensors:["heat","marg_free","marg_ecg","subsets","select"],models:["tuned","bands","family"],subjects:["subjects","errhist"],agreement:["ba","pvr"]};
const CFG={displaylogo:false,responsive:true,modeBarButtonsToRemove:["lasso2d","select2d"]};
const drawn=new Set();
function badge(k){const t={unbiased:"Unbiased (nested)",optimistic:"Optimistic",reference:"Reference (with ECG)"}[k];return `<span class="badge ${k}">${t}</span>`;}
function draw(tab){(FIGS[tab]||[]).forEach(id=>{if(drawn.has(id))return;const f=D.figs[id];Plotly.newPlot("f_"+id,f.data,f.layout,CFG);drawn.add(id);});
 if(tab==="explore"&&!drawn.has("explore")){initExplore();drawn.add("explore");}}
function show(tab){document.querySelectorAll("section").forEach(s=>s.classList.toggle("active",s.id===tab));
 document.querySelectorAll("nav button").forEach(b=>b.classList.toggle("active",b.dataset.t===tab));draw(tab);
 (FIGS[tab]||[]).forEach(id=>{const el=document.getElementById("f_"+id);if(el&&el.data)Plotly.Plots.resize(el);});
 if(location.hash!=="#"+tab)history.replaceState(null,"","#"+tab);}
const nav=document.getElementById("tabs");TABS.forEach(([id,l])=>{const b=document.createElement("button");b.textContent=l;b.dataset.t=id;b.onclick=()=>show(id);nav.appendChild(b);});
// ---------- overview
const h=D.head;const f2=x=>Number(x).toFixed(2);
document.getElementById("finding").innerHTML=`Without using ECG, heart rate estimated from the pulse (PPG), heart-sound (PCG) and chest-vibration (SCG) sensors is typically within <b>${f2(h.mae)} bpm</b> of the ECG reference in new people (95% range ${f2(h.mae_ci[0])}–${f2(h.mae_ci[1])}), and <b>${h.within5.toFixed(1)}%</b> of 10-second readings are within ±5 bpm — about ${Math.round((1-h.mae/1.124)*100)}% better than the Phase 2 result (better in ${h.better_p2} of 32 people) and half the error of simple signal processing.`;
const K=[["Window MAE",f2(h.mae)+" bpm",`95% CI ${f2(h.mae_ci[0])}–${f2(h.mae_ci[1])}`],["Window RMSE",f2(h.rmse)+" bpm",`95% CI ${f2(h.rmse_ci[0])}–${f2(h.rmse_ci[1])}`],
 ["Limits of agreement",`${f2(h.lo)} to +${f2(h.hi)}`,`bias ${h.bias>=0?"+":""}${f2(h.bias)} bpm`],["Recording MAE",f2(h.rec_mae)+" bpm",`RMSE ${f2(h.rec_rmse)} bpm`],
 ["Subjects",String(h.n_subjects),"leave-one-subject-out"],["Windows",String(h.n_windows),"10 s, step 5 s"]];
document.getElementById("kpis").innerHTML=K.map(k=>`<div class="kpi"><div class="l">${k[0]}</div><div class="v">${k[1]}</div><div class="s">${k[2]}</div>${badge("unbiased")}</div>`).join("");
// ---------- subjects text
const s=D.s9;document.getElementById("s9").innerHTML=`Subject 9 is the hardest case: their heart-sound (PCG) signal was unusually poor (signal-to-noise 1.2 dB vs a typical 3.1 dB), and because PCG is normally the most useful ECG-free channel, models trusted it and over-estimated heart rate. A quality-aware fusion feature added in feature version 3 fixes this on its own (error ${f2(s.qw)} bpm vs ${f2(s.plain)} bpm for a plain average of the channel estimates). The learned models only partly use that feature, so subject 9 still has an error of about ${f2(s.xgb)}–${f2(s.nested)} bpm while the median person is around 0.6 bpm. ${badge("optimistic")}`;
document.getElementById("ecgnote").innerHTML=`<b>No nested with-ECG reference.</b> ${D.withecg_note||""}`;
const P=D.proto;document.getElementById("proto").textContent=`Protocol: outer ${P.outer_cv}; inner ${P.inner_cv}; Optuna ${P.optuna_trials} trials; fallbacks applied: ${P.fallbacks_applied}; features ${P.feature_version}; windows ${P.window}.`;
// ---------- explore
const COLS=[["badge","Trust",0],["phase","Phase",0],["track","Track",0],["sensors","Sensors",0],["ch","Channels",0],["model","Model",0],["approach","Approach",0],["feature_version","Features",0],["unit_cfg","Unit",0],["cv_scheme","CV",0],["window_mae","MAE",1],["window_rmse","RMSE",1]];
const METRICS={window_mae:"Window MAE",window_rmse:"Window RMSE",window_r2:"Window R²",recording_mae:"Recording MAE",recording_rmse:"Recording RMSE",mae_hr_le90:"MAE ≤90 bpm",mae_hr_gt150:"MAE >150 bpm",mae_B:"MAE before running",mae_A:"MAE after running",frac_err_gt10:"Share |error|>10",ba_bias:"Bias"};
let sortKey="window_mae",sortAsc=true;
function uniq(k){return [...new Set(D.runs.map(r=>String(r[k])))].sort();}
function initExplore(){const F=document.getElementById("filters");
 const sel=(id,lab,opts)=>`<label>${lab}<select id="${id}"><option value="">All</option>${opts.map(o=>`<option>${o}</option>`).join("")}</select></label>`;
 F.innerHTML=sel("f_track","Track",uniq("track"))+sel("f_phase","Phase",uniq("phase"))+sel("f_sensors","Sensors",uniq("sensors"))+sel("f_model","Model",uniq("model"))+
  sel("f_fv","Feature version",uniq("feature_version"))+sel("f_cv","CV scheme",uniq("cv_scheme"))+sel("f_badge","Trust badge",["unbiased","optimistic","reference"])+
  `<label>Channels contain<input type="text" id="f_ch" placeholder="e.g. pcg"></label><label>Flags<select id="f_flag"><option value="">Any</option><option value="nested">Nested only</option><option value="tuned">Tuned only</option></select></label>`+
  `<label>Extra metric<select id="f_metric">${Object.entries(METRICS).map(([k,v])=>`<option value="${k}">${v}</option>`).join("")}</select></label>`;
 F.querySelectorAll("select,input").forEach(e=>e.addEventListener("input",render));render();}
function filtered(){const g=id=>document.getElementById(id).value;const ch=g("f_ch").toLowerCase();
 return D.runs.filter(r=>(!g("f_track")||r.track===g("f_track"))&&(!g("f_phase")||r.phase===g("f_phase"))&&(!g("f_sensors")||r.sensors===g("f_sensors"))&&
  (!g("f_model")||r.model===g("f_model"))&&(!g("f_fv")||r.feature_version===g("f_fv"))&&(!g("f_cv")||r.cv_scheme===g("f_cv"))&&(!g("f_badge")||r.badge===g("f_badge"))&&
  (!ch||String(r.ch).toLowerCase().includes(ch))&&(g("f_flag")!=="nested"||r.nested)&&(g("f_flag")!=="tuned"||r.tuned));}
function render(){const m=document.getElementById("f_metric").value;const cols=[...COLS,[m,METRICS[m],1]];
 let rows=filtered();rows.sort((a,b)=>{const x=a[sortKey],y=b[sortKey];if(x==null)return 1;if(y==null)return -1;return (x<y?-1:x>y?1:0)*(sortAsc?1:-1);});
 document.getElementById("count").textContent=`${rows.length} matching runs (showing ${Math.min(rows.length,300)}) · sorted by ${sortKey} ${sortAsc?"ascending":"descending"}`;
 const th=document.querySelector("#runtable thead");th.innerHTML="<tr>"+cols.map(c=>`<th data-k="${c[0]}">${c[1]}${sortKey===c[0]?(sortAsc?" ▲":" ▼"):""}</th>`).join("")+"</tr>";
 th.querySelectorAll("th").forEach(t=>t.onclick=()=>{const k=t.dataset.k;if(sortKey===k)sortAsc=!sortAsc;else{sortKey=k;sortAsc=true;}render();});
 document.querySelector("#runtable tbody").innerHTML=rows.slice(0,300).map(r=>"<tr>"+cols.map(c=>c[0]==="badge"?`<td>${badge(r.badge)}</td>`:
  (c[2]?`<td class="num">${r[c[0]]==null?"–":Number(r[c[0]]).toFixed(c[0].startsWith("frac")?3:3)}</td>`:`<td>${r[c[0]]==null?"":r[c[0]]}</td>`)).join("")+"</tr>").join("");
 const tr=t=>rows.filter(r=>r.track===t);const col={ecg_free:"#257de0",with_ecg:"#8a8a8a","-":"#f47230"};
 const traces=["ecg_free","with_ecg","-"].map(t=>{const R=tr(t).filter(r=>r.window_mae!=null&&r.window_rmse!=null);return {type:"scattergl",mode:"markers",name:t==="ecg_free"?"ECG-free":t==="with_ecg"?"With ECG (reference)":"Baselines",
  x:R.map(r=>r.window_mae),y:R.map(r=>r.window_rmse),marker:{size:6,color:col[t],opacity:0.6},
  text:R.map(r=>`${r.ch} · ${r.model} · ${r.approach}<br>phase ${r.phase} · ${r.feature_version} · ${r.cv_scheme}<br>MAE ${Number(r.window_mae).toFixed(3)} · RMSE ${Number(r.window_rmse).toFixed(2)}`),hovertemplate:"%{text}<extra></extra>"};}).filter(t=>t.x.length);
 Plotly.react("f_scatter",traces,{template:"plotly_white",height:440,font:{family:"system-ui,Segoe UI,sans-serif",size:12},margin:{l:60,r:20,t:20,b:50},
  xaxis:{type:"log",title:"Window MAE (bpm, log)",gridcolor:"#e7e7e7"},yaxis:{type:"log",title:"Window RMSE (bpm, log)",gridcolor:"#e7e7e7"},legend:{orientation:"h",y:-0.18}},CFG);}
// ---------- start
const start=(location.hash||"#overview").slice(1);show(TABS.some(t=>t[0]===start)?start:"overview");
setTimeout(()=>{if(!window.__errors.length)document.body.dataset.status="ok";},1500);
</script></body></html>
"""


def main() -> None:
    r = build()
    log.info("size %.2f MB", r["size_mb"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
