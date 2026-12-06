"""Phase 3a figures (same style/palette as Phase 2)."""
from __future__ import annotations

import json
import logging

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from .figures_phase2 import AXIS, GRID, INK, INK2, NEUTRAL, SLOT, TRACK_COLOR, _save, _style  # noqa: E402

log = logging.getLogger(__name__)
T = C.TABLES
SHORT = {"ppg_car660": "c660", "ppg_car880": "c880", "ppg_bra660": "b660", "ppg_bra880": "b880", "acc_z": "acc",
         "pcg": "pcg", "ecg_I": "I", "ecg_II": "II", "ecg_V3": "V3", "ecg_V4": "V4"}
P2_BEST = (1.124, 2.950)


def short(chs: str) -> str:
    return "+".join(SHORT[c] for c in chs.split("+"))


def _grid(ax, axis="x"):
    getattr(ax, f"{axis}axis").grid(True)
    ax.set_axisbelow(True)


def fig_v1v2():
    V = pd.read_csv(T / "phase3a_v1_vs_v2_candidates.csv")
    V = V[V.unit == "win10s5"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, cand, title in zip(axes, ["acf", "harmonic"], ["ACF HR (v1 first peak → v2 highest peak ≥ 0.3)",
                                                           "Harmonic HR (v1 sum → v2 product spectrum)"]):
        S = V[V.candidate == cand].set_index("channel").reindex(C.ALL_CHANNELS)
        x = np.arange(len(S))
        ax.bar(x - 0.2, S.v1_mae, 0.38, color=SLOT[0], label="v1")
        ax.bar(x + 0.2, S.v2_mae, 0.38, color=SLOT[1], label="v2")
        ax.set_yscale("log")
        ax.set_xticks(x, [SHORT[c] for c in S.index])
        ax.set_title(title, fontsize=10)
        _grid(ax, "y")
    axes[0].set_ylabel("Candidate MAE vs label (bpm, log)")
    axes[1].legend(loc="upper right")
    fig.suptitle("Feature v1 vs v2: HR-candidate accuracy per channel (win10s5)", x=0.01, ha="left",
                 fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    _save(fig, "phase3a_v1_vs_v2_candidates")


def fig_approaches():
    A = pd.read_csv(T / "phase3a_approaches.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    order = ["ExtraTrees", "LightGBM", "Huber", "Ridge", "resid:ExtraTrees", "resid:LightGBM", "resid:Huber",
             "ens:ExtraTrees+Huber", "stack:ExtraTrees+LightGBM+Huber+Ridge"]
    labels = ["ExtraTrees", "LightGBM", "Huber", "Ridge", "Residual · ET", "Residual · LGBM", "Residual · Huber",
              "Ensemble ET+Huber", "Stacking (nested)"]
    for ax, chs, title in zip(axes, ["ppg_car660+ppg_car880+ppg_bra660+ppg_bra880+acc_z",
                                     "ppg_car660+ppg_car880+ppg_bra660+ppg_bra880+acc_z+pcg"], ["PPG+ACC", "PPG+ACC+PCG"]):
        S = A[A.channels == chs].set_index("method").reindex(order)
        y = np.arange(len(order))[::-1]
        ax.scatter(S.win_mae, y, s=40, color=SLOT[0], zorder=3, label="MAE (all windows)")
        ax.scatter(S.mae_hr_le90, y, s=40, marker="o", facecolor="white", edgecolor=SLOT[1], lw=1.6, zorder=3,
                   label="MAE (label ≤ 90 bpm)")
        ax.scatter(S.win_rmse, y, s=30, marker="D", color=INK, zorder=3, label="RMSE")
        ax.axvline(P2_BEST[0], color=NEUTRAL, ls="--", lw=1, label="Phase 2 best MAE (1.12)")
        ax.set_yticks(y, labels)
        ax.set_title(f"{title} (feature {A.feature_version.iloc[0][-2:]}, LOSO)", fontsize=10)
        ax.set_xlabel("bpm (window level)")
        _grid(ax)
    axes[1].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("New approaches vs plain models: residual learning, ensemble, nested stacking", x=0.01, ha="left",
                 fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    _save(fig, "phase3a_approaches")


def fig_channel_subsets():
    L = pd.read_csv(T / "phase3a_channel_leaderboard.csv")
    S = L[(L.track == "ecg_free") & (L.scheme == "groupkfold5")]
    B = S.loc[S.groupby("channels").win_mae.idxmin()].sort_values("win_mae")
    Cf = L[(L.track == "ecg_free") & (L.scheme == "loso")].set_index(["channels", "method"])
    fig, ax = plt.subplots(figsize=(8.5, 13))
    y = np.arange(len(B))[::-1]
    mcol = {"ExtraTrees": SLOT[0], "LightGBM": SLOT[2], "Huber": SLOT[3]}
    for m, c in mcol.items():
        k = B.method == m
        ax.scatter(B.win_mae[k], y[k.to_numpy()], s=26, color=c, zorder=3, label=f"MAE · best model = {m}")
    ax.scatter(B.win_rmse, y, s=16, marker="D", color=INK, zorder=2, label="RMSE")
    for yi, r in zip(y, B.itertuples()):
        if (r.channels, r.method) in Cf.index:
            v = Cf.loc[(r.channels, r.method), "win_mae"]
            ax.scatter(v, yi, s=60, marker="|", color=SLOT[1], zorder=4)
    ax.scatter([], [], marker="|", s=60, color=SLOT[1], label="LOSO-confirmed MAE")
    ax.set_yticks(y, [short(c) for c in B.channels], fontsize=7)
    ax.set_xlabel("bpm (window level; GroupKFold(5) screen)")
    ax.set_xscale("log")
    ticks = [0.8, 1, 1.5, 2, 3, 4, 6, 8]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    _grid(ax)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_title("All 63 ECG-free channel subsets, best of ExtraTrees / LightGBM / Huber")
    ax.set_ylim(-1, len(B))
    _save(fig, "phase3a_channel_subsets_ranked")


def fig_marginal():
    M = pd.read_csv(T / "phase3a_channel_marginal.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [6, 10]})
    for ax, trk, model, title in [(axes[0], "ecg_free", "mean_of_models", "ECG-free subsets (mean of 3 models)"),
                                  (axes[1], "with_ecg", "LightGBM", "With-ECG subsets (LightGBM)")]:
        S = M[(M.track == trk) & (M.model == model)].sort_values("delta_with_minus_without")
        x = np.arange(len(S))
        ax.bar(x, S.delta_with_minus_without, color=TRACK_COLOR[trk], width=0.65)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(x, [SHORT[c] for c in S.channel])
        ax.set_ylabel("Mean MAE with − without channel (bpm)")
        ax.set_title(title, fontsize=10)
        _grid(ax, "y")
    fig.suptitle("Marginal contribution of each channel (< 0 = including the channel lowers MAE; GroupKFold(5) screen)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    _save(fig, "phase3a_channel_marginal")


def fig_family():
    F = pd.read_csv(T / "phase3a_family_ablation.csv")
    sets = F.channels.unique()
    fig, axes = plt.subplots(1, len(sets), figsize=(5.6 * len(sets), 5), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, chs in zip(axes, sets):
        S = F[F.channels == chs].sort_values("win_mae", ascending=False)
        y = np.arange(len(S))
        ax.barh(y, S.win_mae, color=SLOT[0], height=0.62)
        ax.scatter(S.win_rmse, y, marker="D", s=20, color=INK, zorder=3, label="RMSE")
        ax.set_yticks(y, [f.replace("+", " + ") for f in S.families])
        ax.set_xlabel("bpm (window level, LOSO, ExtraTrees)")
        ax.set_title(short(chs), fontsize=10)
        _grid(ax)
    axes[-1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.08), fontsize=7.5)
    fig.suptitle("Feature-family ablation (fusion features always included): MAE bars, RMSE diamonds", x=0.01,
                 ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    _save(fig, "phase3a_family_ablation")


def fig_cd(tag="distinct"):
    J = json.loads((T / f"phase3a_stats_friedman_{tag}.json").read_text())
    W = pd.read_csv(T / f"phase3a_stats_wilcoxon_holm_{tag}.csv")
    ranks = pd.Series(J["mean_ranks"]).sort_values()
    k, cd = J["k"], J["nemenyi_cd"]
    fig, ax = plt.subplots(figsize=(11, 0.45 * k + 2.2))
    ax.set_xlim(1, k)
    ax.set_ylim(0, k + 2)
    ax.invert_xaxis()
    ax.hlines(k + 1, 1, k, color=INK, lw=1)
    for r in range(1, k + 1):
        ax.vlines(r, k + 1, k + 1.15, color=INK, lw=1)
        ax.text(r, k + 1.3, str(r), ha="center", fontsize=8, color=INK2)
    for i, (lab, rk) in enumerate(ranks.items()):
        yy = k - i
        ax.plot([rk, rk], [k + 1, yy], color=SLOT[0], lw=1)
        sig = W.set_index("other").get("significant_0.05", pd.Series(dtype=bool)).get(lab, False)
        ax.text(rk, yy, f"  {lab}  ({rk:.2f}){'  *' if sig else ''}", va="center", ha="left",
                fontsize=7.5, color=INK)
        ax.plot(rk, yy, "o", color=SLOT[0], ms=4)
    ax.plot([ranks.iloc[0], ranks.iloc[0] + cd], [k + 1.7, k + 1.7], color=SLOT[1], lw=3)
    ax.text(ranks.iloc[0] + cd / 2, k + 1.85, f"Nemenyi CD = {cd:.2f}", ha="center", fontsize=8, color=INK)
    ax.axis("off")
    ax.set_title(f"Critical-difference diagram ({tag}), top-{k} ECG-free configurations (per-subject MAE, N = {J['N_subjects']}); "
                 f"Friedman χ² = {J['chi2']:.1f}, p = {J['p']:.2g}.  * = differs from best (Wilcoxon, Holm p < 0.05)",
                 fontsize=9.5, loc="left")
    _save(fig, f"phase3a_cd_diagram_{tag}")


def fig_strip():
    M = pd.read_csv(T / "phase3a_stats_persubject_mae_distinct.csv", index_col=0)
    cols = list(M.columns[:5])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    rng = np.random.default_rng(0)
    for i, c in enumerate(cols):
        v = M[c]
        x = i + rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(x, v, s=16, color=SLOT[0], alpha=0.6, linewidths=0)
        ax.hlines(v.median(), i - 0.25, i + 0.25, color=INK, lw=2)
        if 9 in M.index:
            j = list(M.index).index(9)
            ax.scatter(x[j], v.loc[9], s=46, facecolor="none", edgecolor=SLOT[1], lw=1.6, zorder=4)
    ax.scatter([], [], s=46, facecolor="none", edgecolor=SLOT[1], lw=1.6, label="subject 9")
    ax.plot([], [], color=INK, lw=2, label="median across subjects")

    def lab(c):
        v, rest = c.split(" ", 1)
        chs, meth = rest.split(" · ")
        return f"{short(chs)}\n{meth} ({v})"
    ax.set_xticks(range(len(cols)), [lab(c) for c in cols], fontsize=7.5)
    ax.set_yscale("log")
    yt = [0.3, 0.5, 1, 2, 3, 5]
    ax.set_yticks(yt, [f"{t:g}" for t in yt])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Per-subject MAE (bpm, log)")
    _grid(ax, "y")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_title("Per-subject MAE, top-5 distinct ECG-free configurations (LOSO, win10s5, all feature families)")
    _save(fig, "phase3a_per_subject_strip")


def main() -> None:
    _style()
    for f in [fig_v1v2, fig_approaches, fig_channel_subsets, fig_marginal, fig_family, fig_strip]:
        f()
    fig_cd("distinct")
    fig_cd("top10")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
