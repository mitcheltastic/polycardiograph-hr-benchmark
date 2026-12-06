"""Phase 3b figures (same style/palette as Phases 2-3a)."""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from .figures_phase2 import AXIS, INK, INK2, NEUTRAL, SLOT, TRACK_COLOR, _save, _style  # noqa: E402
from .figures_phase3a import SHORT, short  # noqa: E402
from .stats import preds  # noqa: E402

log = logging.getLogger(__name__)
T = C.TABLES
BAND_COLS = ["mae_hr_le90", "mae_hr_90_110", "mae_hr_110_130", "mae_hr_130_150", "mae_hr_gt150"]
BAND_LAB = ["≤90", "90–110", "110–130", "130–150", ">150"]


def _grid(ax, axis="x"):
    getattr(ax, f"{axis}axis").grid(True)
    ax.set_axisbelow(True)


def fig_selection_freq():
    F = pd.read_csv(T / "phase3b_b3_nestedA_folds.csv")
    n = len(F)
    chans = ["ppg_car660", "ppg_car880", "ppg_bra660", "ppg_bra880", "acc_z", "pcg"]
    freq = {c: F.subset.str.split("+").map(lambda l, c=c: c in l).sum() for c in chans}
    top = F.subset.value_counts().head(5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [6, 7]})
    ax = axes[0]
    x = np.arange(len(chans))
    ax.bar(x, [freq[c] for c in chans], color=SLOT[0], width=0.65)
    for xi, c in zip(x, chans):
        ax.text(xi, freq[c] + 0.4, f"{freq[c]}/{n}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [SHORT[c] for c in chans])
    ax.set_ylim(0, n + 3)
    ax.set_ylabel(f"Outer folds selecting the channel (of {n})")
    ax.set_title("Channel selection frequency", fontsize=10)
    _grid(ax, "y")
    ax = axes[1]
    y = np.arange(len(top))[::-1]
    ax.barh(y, top.values, color=SLOT[2], height=0.6)
    ax.set_yticks(y, [short(s) for s in top.index])
    for yi, v in zip(y, top.values):
        ax.text(v + 0.2, yi, str(v), va="center", fontsize=8, color=INK2)
    ax.set_xlabel("Outer folds")
    ax.set_title("Most frequently selected subsets", fontsize=10)
    _grid(ax)
    fig.suptitle("Nested track A: channel-subset selection inside each outer LOSO fold (inner GroupKFold, ExtraTrees)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    _save(fig, "phase3b_nested_selection_frequency")


def fig_tuned():
    B = pd.read_csv(T / "phase3b_bootstrap_ci.csv")
    L = pd.read_csv(T / "phase3b_trackB_leaderboard.csv")
    S = B[B.group == "track B"].merge(L[["run_id", "approach_kind"]] if "approach_kind" in L else L[["run_id"]], on="run_id")
    S = S.sort_values("mae", ascending=False)
    head = B[B.config == "Nested headline (track A)"]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    y = np.arange(len(S))
    col = [SLOT[1] if c.startswith("Gated") else (NEUTRAL if c.startswith("No-ML") else SLOT[0]) for c in S.config]
    ax.barh(y, S.mae, color=col, height=0.62)
    ax.errorbar(S.mae, y, xerr=[S.mae - S.mae_lo, S.mae_hi - S.mae], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    ax.scatter(S.rmse, y, marker="D", s=22, color=INK, zorder=3, label="RMSE")
    if len(head):
        ax.axvline(head.mae.iloc[0], color=SLOT[2], ls="--", lw=1.4, label=f"Nested headline MAE {head.mae.iloc[0]:.2f}")
    ax.set_yticks(y, S.config)
    ax.set_xscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 5, 8]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("bpm (window level, LOSO; bars = MAE with bootstrap 95% CI, log scale)")
    _grid(ax)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Track B: tuned models on the fixed subset b660+acc+pcg (feature v3)")
    _save(fig, "phase3b_tuned_model_comparison")


def fig_cd():
    J = json.loads((T / "phase3b_stats_friedman_trackB.json").read_text())
    W = pd.read_csv(T / "phase3b_stats_wilcoxon_holm_trackB.csv").set_index("other")
    ranks = pd.Series(J["mean_ranks"]).sort_values()
    k, cd = J["k"], J["nemenyi_cd"]
    fig, ax = plt.subplots(figsize=(11, 0.42 * k + 2.2))
    ax.set_xlim(1, k)
    ax.set_ylim(0, k + 2)
    ax.invert_xaxis()
    ax.hlines(k + 1, 1, k, color=INK, lw=1)
    for r in range(1, k + 1):
        ax.vlines(r, k + 1, k + 1.15, color=INK, lw=1)
        ax.text(r, k + 1.3, str(r), ha="center", fontsize=8, color=INK2)
    for i, (lab, rk) in enumerate(ranks.items()):
        yy = k - i
        sig = bool(W["significant_0.05"].get(lab, False))
        c = SLOT[1] if sig else SLOT[0]
        ax.plot([rk, rk], [k + 1, yy], color=c, lw=1)
        ax.plot(rk, yy, "o", color=c, ms=4)
        ax.text(rk, yy, f"  {lab}  ({rk:.2f}){'  *' if sig else ''}", va="center", ha="left", fontsize=7.5, color=INK)
    ax.plot([ranks.iloc[0], ranks.iloc[0] + cd], [k + 1.7, k + 1.7], color=SLOT[2], lw=3)
    ax.text(ranks.iloc[0] + cd / 2, k + 1.85, f"Nemenyi CD = {cd:.2f}", ha="center", fontsize=8, color=INK)
    ax.axis("off")
    ax.set_title(f"Track B critical-difference diagram (per-subject MAE, N = {J['N_subjects']}); Friedman χ² = {J['chi2']:.1f}, "
                 f"p = {J['p']:.2g}.  * / orange = differs from best (Wilcoxon, Holm p < 0.05)", fontsize=9.5, loc="left")
    _save(fig, "phase3b_cd_diagram_trackB")


def fig_gated():
    G = pd.read_csv(T / "phase3b_gated.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = np.arange(len(BAND_COLS))
    for ax, chs in zip(axes, ["ppg_bra660+acc_z+pcg", "ppg_car660+acc_z+pcg"]):
        S = G[G.channels == chs].set_index("method")
        for (m, lab), c, mk in zip([("ExtraTrees", "ExtraTrees"), ("Huber", "Huber"), ("gate:ExtraTrees|Huber", "Gated ET|Huber")],
                                   [SLOT[0], SLOT[3], SLOT[1]], ["o", "s", "D"]):
            ax.plot(x, S.loc[m, BAND_COLS].to_numpy(float), color=c, marker=mk, lw=2, ms=5,
                    label=f"{lab} (MAE {S.loc[m, 'win_mae']:.3f})")
        ax.set_xticks(x, BAND_LAB)
        ax.set_xlabel("Label HR band (bpm)")
        ax.set_title(short(chs), fontsize=10)
        ax.legend(fontsize=7.5, loc="upper center")
        _grid(ax, "y")
    axes[0].set_ylabel("Window MAE (bpm, LOSO)")
    fig.suptitle("Gated model: Huber when the ExtraTrees prediction is outside [t_low, t_high] (thresholds from inner CV)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    _save(fig, "phase3b_gated_by_hr_band")


def fig_win8_vs_win10():
    P = pd.read_csv(T / "phase3b_sensitivity_persubject_recmae.csv", index_col=0)
    J = json.loads((T / "phase3b_sensitivity.json").read_text())
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for s_, r in P.iterrows():
        better = r.win8s4 < r.win10s5
        ax.plot([0, 1], [r.win10s5, r.win8s4], color=SLOT[0] if better else NEUTRAL, lw=1, alpha=0.7, marker="o", ms=3)
    ax.plot([0, 1], [P.win10s5.median(), P.win8s4.median()], color=INK, lw=2.5, marker="s", ms=6, label="median")
    ax.set_xticks([0, 1], ["10-s windows", "8-s windows"])
    ax.set_yscale("log")
    yt = [0.2, 0.5, 1, 2, 5]
    ax.set_yticks(yt, [f"{t:g}" for t in yt])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Per-subject recording-level MAE (bpm, log)")
    ax.set_xlim(-0.3, 1.3)
    _grid(ax, "y")
    ax.plot([], [], color=SLOT[0], label=f"8-s better ({J['subjects_win8_better']}/32)")
    ax.plot([], [], color=NEUTRAL, label="10-s better")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    ax.set_title(f"{J['model']} (tuned): recording MAE {J['rec_mae_win10']:.2f} → {J['rec_mae_win8']:.2f}; "
                 f"Wilcoxon p = {J['wilcoxon_p']:.2g}", fontsize=9.5)
    _save(fig, "phase3b_win8_vs_win10_recording")


def fig_ba_headline():
    H = json.loads((T / "headline.json").read_text())["ecg_free_headline_nested"]
    if not H:
        return
    P = preds(H["run_id"])
    mean, d = (P.pred + P.y) / 2, P.pred - P.y
    bias, sd = d.mean(), d.std(ddof=1)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.scatter(mean, d, s=9, color=TRACK_COLOR["ecg_free"], alpha=0.55, linewidths=0)
    for v, ls, lab, va in [(bias + 1.96 * sd, "--", f"+LoA {bias + 1.96 * sd:+.2f}", "bottom"), (bias, "-", f"bias {bias:+.2f}", "center"),
                           (bias - 1.96 * sd, "--", f"−LoA {bias - 1.96 * sd:+.2f}", "top")]:
        ax.axhline(v, color=INK, ls=ls, lw=1)
        ax.annotate(lab, xy=(1.0, v), xycoords=("axes fraction", "data"), xytext=(3, 0), textcoords="offset points",
                    va=va, ha="left", fontsize=7.5, color=INK, annotation_clip=False)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("Mean of prediction and label (bpm)")
    ax.set_ylabel("Prediction − label (bpm)")
    _grid(ax, "y")
    ax.set_title(f"Nested ECG-free headline (track A, outer LOSO): MAE {H['window_mae']:.2f} "
                 f"[{H['window_mae_ci95'][0]:.2f}, {H['window_mae_ci95'][1]:.2f}], n = {len(P)} windows", fontsize=10)
    _save(fig, "phase3b_bland_altman_nested_headline")


def main() -> None:
    _style()
    for f in [fig_selection_freq, fig_tuned, fig_cd, fig_gated, fig_win8_vs_win10, fig_ba_headline]:
        f()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
