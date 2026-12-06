"""Phase 2 figures (PNG 200 dpi + SVG) from the leaderboard and OOF predictions.

Palette: validated reference categorical slots in fixed order (blue, orange, aqua, yellow,
magenta, green); sequential = single blue ramp; ink/grid per the reference chrome.
"""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from . import config as C  # noqa: E402
from .experiments import LEADERBOARD, MODEL_NAMES, NML_METHODS, PRED_DIR  # noqa: E402

log = logging.getLogger(__name__)

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TRACK_COLOR = {"ecg_free": SLOT[0], "with_ecg": SLOT[1]}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
NEUTRAL = "#8a8a8a"
METHOD_ORDER = NML_METHODS + MODEL_NAMES
METHOD_LABEL = {"nml_best_single": "No-ML best\nsingle", "nml_median": "No-ML\nmedian",
                "nml_qweighted": "No-ML\nq-weighted"}
BAND_LABELS = ["≤90", "90–110", "110–130", "130–150", ">150"]
BAND_COLS = ["mae_hr_le90", "mae_hr_90_110", "mae_hr_110_130", "mae_hr_130_150", "mae_hr_gt150"]


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "legend.labelcolor": INK2, "figure.facecolor": "white", "axes.facecolor": "white",
        "svg.fonttype": "none"})


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(C.FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info("figure %s", name)


def _combo_order(L):
    def key(c):
        return (("ECG" in c), len(c.split("+")), c)
    return sorted(L.combo.unique(), key=key)


def _grid_scheme():
    p = C.TABLES / "phase2_timing_decision.json"
    return json.loads(p.read_text())["screen_scheme"] if p.exists() else "loso"


def fig_heatmap(L, scheme):
    G = L[(L.scheme == scheme) & (~L.ctx)]
    M = G.pivot_table(index="combo", columns="method", values="win_mae").reindex(index=_combo_order(G),
                                                                                columns=METHOD_ORDER)
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    norm = LogNorm(vmin=max(0.2, np.nanmin(M.values)), vmax=np.nanmax(M.values))
    im = ax.imshow(M.values, cmap=cmap, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if np.isfinite(v):
                dark = norm(v) > 0.55
                ax.text(j, i, f"{v:.2f}" if v < 10 else f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if dark else INK)
    best = np.nanargmin(M.values, axis=1)
    for i, j in enumerate(best):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2))
    ax.set_xticks(range(M.shape[1]), [METHOD_LABEL.get(m, m) for m in M.columns], rotation=45, ha="right")
    ax.set_yticks(range(M.shape[0]), M.index)
    n_free = sum("ECG" not in c for c in M.index)
    ax.axhline(n_free - 0.5, color=INK, lw=1.5)
    ax.axvline(len(NML_METHODS) - 0.5, color="white", lw=3)
    for y0, y1, lab in [(0, n_free - 1, "ECG-free"), (n_free, M.shape[0] - 1, "With ECG")]:
        ax.annotate(lab, xy=(-0.16, 1 - (y0 + y1 + 1) / 2 / M.shape[0]), xycoords="axes fraction",
                    rotation=90, va="center", ha="center", color=INK, fontweight="semibold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Window MAE (bpm, log scale)", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(f"Window MAE by sensor combination and method (win10s5, no ctx, CV = {scheme.upper()}); "
                 "box = best per row", pad=10)
    _save(fig, "phase2_heatmap_combo_method")


def best_per_combo(L, scheme, ctx=False, models_only=True):
    G = L[(L.scheme == scheme) & (L.ctx == ctx)]
    if models_only:
        G = G[G.kind == "model"]
    return G.loc[G.groupby("combo").win_mae.idxmin()]


def fig_best_bars(L, scheme):
    B = best_per_combo(L, scheme)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [7, 8]})
    for ax, tr in zip(axes, ["ecg_free", "with_ecg"]):
        S = B[B.track == tr].sort_values("win_mae", ascending=False)
        y = np.arange(len(S))
        ax.barh(y, S.win_mae, height=0.62, color=TRACK_COLOR[tr], label="MAE")
        ax.scatter(S.win_rmse, y, marker="D", s=26, color=INK, zorder=3, label="RMSE")
        for yi, (m, r, meth) in enumerate(zip(S.win_mae, S.win_rmse, S.method)):
            ax.annotate(f"{m:.2f} / {r:.2f}  {meth}", xy=(max(m, r), yi), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y, S.combo)
        ax.set_xlim(0, B.win_rmse.max() * 1.55)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_xlabel("bpm (window level)")
        ax.set_title("ECG-free" if tr == "ecg_free" else "With ECG")
        ax.tick_params(axis="y", length=0)
    axes[1].legend(loc="upper right")
    fig.suptitle(f"Best model per sensor combination: MAE (bar) and RMSE (diamond), no ctx, CV = {scheme.upper()}",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    _save(fig, "phase2_best_per_combo")


def _pred(run_id):
    return pd.read_parquet(PRED_DIR / f"{run_id}.parquet")


def fig_bland_altman(L):
    Lo = L[(L.scheme == "loso") & (L.kind == "model")]
    picks = [Lo[Lo.track == t].sort_values("win_mae").iloc[0] for t in ["ecg_free", "with_ecg"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, r in zip(axes, picks):
        P = _pred(r.run_id)
        mean = (P.pred + P.y) / 2
        d = P.pred - P.y
        bias, sd = d.mean(), d.std(ddof=1)
        ax.scatter(mean, d, s=9, color=TRACK_COLOR[r.track], alpha=0.55, linewidths=0)
        lines = [(bias + 1.96 * sd, "--", f"+LoA {bias + 1.96 * sd:+.2f}", "bottom"),
                 (bias, "-", f"bias {bias:+.2f}", "center"),
                 (bias - 1.96 * sd, "--", f"−LoA {bias - 1.96 * sd:+.2f}", "top")]
        for v, ls, lab, va in lines:
            ax.axhline(v, color=INK, ls=ls, lw=1)
            ax.annotate(lab, xy=(1.0, v), xycoords=("axes fraction", "data"), xytext=(3, 0),
                        textcoords="offset points", va=va, ha="left", fontsize=7.5, color=INK,
                        annotation_clip=False)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("Mean of prediction and label (bpm)")
        ax.set_title(f"{'ECG-free' if r.track == 'ecg_free' else 'With ECG'}: {r.combo}, "
                     f"{r.method}{' + ctx' if r.ctx else ''}\nMAE {r.win_mae:.2f}, n = {len(P)} windows (LOSO)",
                     fontsize=9.5)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Prediction − label (bpm)")
    lim = max(abs(np.percentile(np.r_[axes[0].get_ylim(), axes[1].get_ylim()], [0, 100])))
    axes[0].set_ylim(-lim, lim)
    fig.tight_layout()
    _save(fig, "phase2_bland_altman_best")


def fig_hr_bands(L):
    Lo = L[(L.scheme == "loso") & (L.track == "ecg_free")]
    top = Lo[Lo.kind == "model"].sort_values("win_mae").head(5)
    ref = Lo[Lo.kind == "no_ml"].sort_values("win_mae").iloc[0]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(BAND_COLS))
    for i, r in enumerate(top.itertuples()):
        lab = f"{r.combo} · {r.method}{' + ctx' if r.ctx else ''} (MAE {r.win_mae:.2f})"
        ax.plot(x, [getattr(r, c) for c in BAND_COLS], color=SLOT[i], lw=2, marker="o", ms=5, label=lab)
    ax.plot(x, [ref[c] for c in BAND_COLS], color=NEUTRAL, lw=2, ls="--", marker="s", ms=5,
            label=f"Best no-ML: {ref.combo} · {ref.method} (MAE {ref.win_mae:.2f})")
    W = pd.read_parquet(C.PROCESSED / "labels_win10s5.parquet")
    n = pd.cut(W.label_hr, [-np.inf, 90, 110, 130, 150, np.inf]).value_counts().sort_index().to_numpy()
    ax.set_xticks(x, [f"{b}\n(n={k})" for b, k in zip(BAND_LABELS, n)])
    ax.set_xlabel("Label HR band (bpm)")
    ax.set_ylabel("Window MAE (bpm)")
    ax.set_ylim(0, None)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("MAE by HR band: top-5 ECG-free models vs best no-ML reference (LOSO)")
    _save(fig, "phase2_mae_by_hr_band")


def fig_ctx_effect(L, scheme):
    G = L[(L.scheme == scheme) & (L.kind == "model")]
    P = G.pivot_table(index=["combo", "method"], columns="ctx", values="win_mae").dropna()
    P.columns = ["no_ctx", "ctx"]
    P["delta"] = P.ctx - P.no_ctx
    P = P.reset_index()
    best = P.loc[P.groupby("combo").no_ctx.idxmin()].set_index("combo")
    med = P.groupby("combo").delta.median()
    order = [c for c in _combo_order(G)][::-1]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    y = np.arange(len(order))
    cols = [TRACK_COLOR["with_ecg" if "ECG" in c else "ecg_free"] for c in order]
    ax.barh(y, best.loc[order, "delta"], color=cols, height=0.6)
    ax.scatter(med.loc[order], y, marker="o", s=22, facecolor="white", edgecolor=INK, zorder=3,
               label="median Δ across 13 models")
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y, [f"{c}  ({best.loc[c, 'method']})" for c in order])
    ax.set_xlabel("Δ window MAE with ctx − without (bpm); < 0 = ctx helps")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    h = [Patch(color=TRACK_COLOR["ecg_free"], label="best model, ECG-free"),
         Patch(color=TRACK_COLOR["with_ecg"], label="best model, with ECG")]
    ax.legend(handles=h + [ax.collections[0]], fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.set_title(f"Effect of the context block (status, age, sex, BMI), CV = {scheme.upper()}")
    ax.tick_params(axis="y", length=0)
    _save(fig, "phase2_ctx_effect")


def main() -> None:
    _style()
    L = pd.read_csv(LEADERBOARD)
    scheme = _grid_scheme()
    fig_heatmap(L, scheme)
    fig_best_bars(L, scheme)
    fig_bland_altman(L)
    fig_hr_bands(L)
    fig_ctx_effect(L, scheme)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
