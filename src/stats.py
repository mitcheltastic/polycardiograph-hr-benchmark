"""Statistics and error analysis on per-subject errors (Phase 3a, step 6).

Unit of analysis = subject (n = 32): per-subject MAE from the OOF window predictions of each
configuration. Friedman test + Nemenyi critical difference (Demsar 2006), Wilcoxon signed-rank
best-vs-each with Holm correction, subject-level bootstrap (2000 reps) CIs for MAE/RMSE.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy import stats as st
from statsmodels.stats.multitest import multipletests

from . import config as C
from . import engine as E
from .experiments import PRED_DIR
from .phase3a import unified_loso_free

log = logging.getLogger(__name__)
T = C.TABLES
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}  # Nemenyi q_0.05
N_BOOT = 2000


def preds(run_id: str) -> pd.DataFrame:
    return pd.read_parquet(PRED_DIR / f"{run_id}.parquet")


def per_subject(P: pd.DataFrame) -> pd.DataFrame:
    e = P.pred - P.y
    return pd.DataFrame({"subject": P.subject, "ae": e.abs(), "se": e ** 2, "e": e}).groupby("subject").agg(
        n=("ae", "size"), mae=("ae", "mean"), sae=("ae", "sum"), sse=("se", "sum"), bias=("e", "mean"))


def bootstrap_ci(P: pd.DataFrame, rng) -> dict:
    S = per_subject(P)
    m = len(S)
    W = rng.multinomial(m, np.full(m, 1 / m), size=N_BOOT)          # subject resampling weights
    n = W @ S.n.to_numpy()
    mae = (W @ S.sae.to_numpy()) / n
    rmse = np.sqrt((W @ S.sse.to_numpy()) / n)
    e = P.pred - P.y
    return {"mae": float(e.abs().mean()), "mae_lo": float(np.percentile(mae, 2.5)), "mae_hi": float(np.percentile(mae, 97.5)),
            "rmse": float(np.sqrt((e ** 2).mean())), "rmse_lo": float(np.percentile(rmse, 2.5)),
            "rmse_hi": float(np.percentile(rmse, 97.5))}


def rank_tests(sel: pd.DataFrame, tag: str) -> dict:
    """Friedman + Nemenyi CD + Wilcoxon(best-vs-each, Holm) on per-subject MAE of the given configs."""
    M = pd.DataFrame({r.label: per_subject(preds(r.run_id)).mae for r in sel.itertuples()})
    M.to_csv(T / f"phase3a_stats_persubject_mae_{tag}.csv")
    k, N = M.shape[1], M.shape[0]
    fr = st.friedmanchisquare(*[M[c] for c in M.columns])
    ranks = M.rank(axis=1, method="average").mean().sort_values()
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
    best = ranks.index[0]
    wrows = []
    for c in M.columns:
        if c == best:
            continue
        w = st.wilcoxon(M[best], M[c], zero_method="wilcox", alternative="two-sided")
        wrows.append({"best": best, "other": c, "median_diff": float((M[c] - M[best]).median()),
                      "mean_rank_other": float(ranks[c]), "W": float(w.statistic), "p_raw": float(w.pvalue)})
    Wt = pd.DataFrame(wrows)
    Wt["p_holm"] = multipletests(Wt.p_raw, method="holm")[1]
    Wt["significant_0.05"] = Wt.p_holm < 0.05
    Wt.to_csv(T / f"phase3a_stats_wilcoxon_holm_{tag}.csv", index=False)
    fried = {"set": tag, "k": k, "N_subjects": N, "chi2": float(fr.statistic), "p": float(fr.pvalue),
             "nemenyi_cd": float(cd), "q_0.05": Q05[k], "mean_ranks": ranks.round(3).to_dict(), "best_by_rank": best,
             "n_sig_vs_best": int(Wt["significant_0.05"].sum())}
    (T / f"phase3a_stats_friedman_{tag}.json").write_text(json.dumps(fried, indent=2, ensure_ascii=False))
    log.info("[%s] Friedman chi2=%.2f p=%.3g; CD=%.2f; significant vs best: %d/%d\nmean ranks:\n%s", tag,
             fr.statistic, fr.pvalue, cd, fried["n_sig_vs_best"], len(Wt), ranks.round(2).to_string())
    return fried


def main() -> None:
    U = unified_loso_free()
    models = U[U.kind == "model"].reset_index(drop=True)
    nml = U[U.kind == "no_ml"].iloc[0]
    # Phase 2 best = best feature-v1 model (the engine re-run of P2 PPG+ACC ExtraTrees is bit-identical to Phase 2)
    p2best = U[(U.kind == "model") & U.cfg.map(lambda c: c is not None and c["v"] == "p2-v1")].iloc[0]
    # (A) as specified: top-10 ECG-free configurations of all phases (incl. family-ablation variants)
    rank_tests(models.head(10), "top10")
    # (B) distinct configurations: unique (version, channels, method, ctx) with all feature families
    allfam = models[models.cfg.map(lambda c: c["families"] == "all")].copy()
    allfam["key"] = allfam.cfg.map(lambda c: (c["v"], tuple(c["channels"]), c["method"], c["ctx"]))
    rank_tests(allfam.drop_duplicates("key").head(10), "distinct")
    # headline paired tests (per-subject MAE), Holm across the three comparisons
    best = models.iloc[0]
    best_all = allfam.iloc[0]
    pairs = [(best, p2best), (best, nml), (best_all, p2best), (p2best, nml)]
    hrows = []
    for a, b in pairs:
        ma, mb = per_subject(preds(a.run_id)).mae, per_subject(preds(b.run_id)).mae
        w = st.wilcoxon(ma, mb)
        hrows.append({"a": a.label, "b": b.label, "median_subject_mae_a": float(ma.median()),
                      "median_subject_mae_b": float(mb.median()), "subjects_a_better": int((ma < mb).sum()),
                      "W": float(w.statistic), "p_raw": float(w.pvalue)})
    H = pd.DataFrame(hrows)
    H["p_holm"] = multipletests(H.p_raw, method="holm")[1]
    H.to_csv(T / "phase3a_stats_headline_tests.csv", index=False)
    log.info("headline tests:\n%s", H.round(4).to_string(index=False))
    # ---- bootstrap CIs (top 5 + best all-family + Phase 2 best + best no-ML)
    rng = np.random.default_rng(C.RANDOM_SEED)
    brows = []
    sel = list(zip(models.head(5).label, models.head(5).run_id)) + [(best_all.label, best_all.run_id),
                                                                   (p2best.label, p2best.run_id), (nml.label, nml.run_id)]
    for lab, rid in sel:
        brows.append({"config": lab, **bootstrap_ci(preds(rid), rng)})
    B = pd.DataFrame(brows).drop_duplicates("config")
    B.to_csv(T / "phase3a_bootstrap_ci.csv", index=False)
    log.info("bootstrap CIs:\n%s", B.round(3).to_string(index=False))
    # ---- per-subject table for the best configuration
    bestrow = models.iloc[0]
    P = preds(bestrow.run_id)
    S = per_subject(P)
    S["rmse"] = np.sqrt(S.sse / S.n)
    e = (P.pred - P.y).abs()
    S["max_abs_err"] = e.groupby(P.subject).max()
    S["frac_gt5"] = (e > 5).groupby(P.subject).mean()
    for stt in ["B", "A"]:
        m = P.status == stt
        S[f"mae_{stt}"] = e[m].groupby(P.subject[m]).mean()
    S["mae_best_noml"] = per_subject(preds(nml.run_id)).mae
    S["mae_phase2_best"] = per_subject(preds(p2best.run_id)).mae
    S = S.drop(columns=["sae", "sse"]).sort_values("mae", ascending=False)
    S.to_csv(T / "phase3a_per_subject_best.csv")
    log.info("per-subject (best %s), worst 6:\n%s", bestrow.label, S.head(6).round(2).to_string())
    subject9_note(bestrow)


def subject9_note(bestrow) -> None:
    D = E.load(bestrow.cfg["v"], "win10s5")
    s9 = D.subject == 9
    rows = []
    snr = pd.read_csv(C.INTERIM / "snr_per_record_channel.csv")
    snr["subject"] = snr.record_id.str.split("_").str[0].astype(int)
    for ch in C.ALL_CHANNELS + []:
        cands = [c for c in D.columns if c.startswith(f"{ch}__hr__") and c.endswith("_hr")]
        best_c = min(cands, key=lambda c: (D[c] - D.y).abs().mean())
        err = (D[best_c] - D.y).abs()
        sn = snr[snr.channel == ch]
        rows.append({"channel": ch, "best_candidate": best_c.split("__")[-1],
                     "mae_subject9": err[s9].mean(), "mae_others_median_subject": err[~s9].groupby(D.subject[~s9]).mean().median(),
                     "snr_db_subject9": sn[sn.subject == 9].snr_dbavg_db.mean(),
                     "snr_db_cohort_median": sn.groupby("subject").snr_dbavg_db.mean().median()})
    R = pd.DataFrame(rows)
    P = preds(bestrow.run_id)
    m9 = P.subject == 9
    e = (P.pred - P.y).abs()
    Q = pd.read_csv(C.QUALITY_FLAGS)
    q9 = Q[Q.subject == 9]
    note = {"best_config": bestrow.label, "n_windows": int(m9.sum()),
            "mae_subject9": float(e[m9].mean()), "mae_B": float(e[m9 & (P.status == "B")].mean()),
            "mae_A": float(e[m9 & (P.status == "A")].mean()), "n_B": int((m9 & (P.status == "B")).sum()),
            "n_A": int((m9 & (P.status == "A")).sum()), "hr_range": [float(P.y[m9].min()), float(P.y[m9].max())],
            "phase1_flags_any": int((q9.n_flags > 0).sum()), "n_records": int(len(q9))}
    R.to_csv(T / "phase3a_subject9_channels.csv", index=False)
    (T / "phase3a_subject9_note.json").write_text(json.dumps(note, indent=2))
    log.info("subject 9: %s\n%s", note, R.round(2).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
