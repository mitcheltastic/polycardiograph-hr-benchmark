"""Phase 3b statistics: track-B model comparison (Friedman/Nemenyi/Wilcoxon-Holm), bootstrap CIs,
headline paired tests, win8 vs win10 sensitivity, subject-9 re-check with feature v3."""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy import stats as st
from statsmodels.stats.multitest import multipletests

from . import config as C
from . import engine as E
from .experiments import LEADERBOARD
from .fusion_v3 import QualityGatedMedian, qspec_for
from .stats import bootstrap_ci, per_subject, preds

log = logging.getLogger(__name__)
T = C.TABLES
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
       12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544}
FIXED = "ppg_bra660+acc_z+pcg"


def reg() -> pd.DataFrame:
    return E.Engine(12, phase="3b").reg.df


def label(r) -> str:
    m = r.method
    if m.startswith("tuned"):
        return f"{m.split(':', 1)[1]} (tuned)"
    if m.startswith("gate"):
        return "Gated ET|Huber"
    if m.startswith("nml_"):
        return {"nml_best_single": "No-ML best single", "nml_median": "No-ML median", "nml_qweighted": "No-ML q-weighted"}[m]
    return f"{m} (default)"


def trackB_set(R: pd.DataFrame) -> pd.DataFrame:
    s = json.loads((T / "phase3b_state.json").read_text())
    v = s["feature_version"]
    B = R[(R.block == "b4_trackB")].copy()
    G = R[(R.block == "b2_gated") & (R.channels == FIXED) & R.method.str.startswith("gate")]
    U = R[(R.block == "b1_v3_recheck") & (R.channels == FIXED) & (R.feature_version == v)]
    S = pd.concat([B, G, U], ignore_index=True)
    S["label"] = [label(r) for r in S.itertuples()]
    return S.sort_values("win_mae").reset_index(drop=True)


def rank_tests(S: pd.DataFrame, tag: str) -> dict:
    M = pd.DataFrame({r.label: per_subject(preds(r.run_id)).mae for r in S.itertuples()})
    M.to_csv(T / f"phase3b_stats_persubject_mae_{tag}.csv")
    k, N = M.shape[1], M.shape[0]
    fr = st.friedmanchisquare(*[M[c] for c in M.columns])
    ranks = M.rank(axis=1).mean().sort_values()
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
    best = ranks.index[0]
    W = []
    for c in M.columns:
        if c != best:
            w = st.wilcoxon(M[best], M[c])
            W.append({"best": best, "other": c, "median_diff": float((M[c] - M[best]).median()),
                      "mean_rank_other": float(ranks[c]), "p_raw": float(w.pvalue)})
    W = pd.DataFrame(W)
    W["p_holm"] = multipletests(W.p_raw, method="holm")[1]
    W["significant_0.05"] = W.p_holm < 0.05
    W.to_csv(T / f"phase3b_stats_wilcoxon_holm_{tag}.csv", index=False)
    J = {"set": tag, "k": k, "N_subjects": N, "chi2": float(fr.statistic), "p": float(fr.pvalue), "nemenyi_cd": float(cd),
         "mean_ranks": ranks.round(3).to_dict(), "best_by_rank": best, "n_sig_vs_best": int(W["significant_0.05"].sum())}
    (T / f"phase3b_stats_friedman_{tag}.json").write_text(json.dumps(J, indent=2, ensure_ascii=False))
    log.info("[%s] Friedman chi2=%.1f p=%.2g CD=%.2f; sig vs best %d/%d\n%s", tag, fr.statistic, fr.pvalue, cd,
             J["n_sig_vs_best"], len(W), ranks.round(2).to_string())
    return J


def references(R: pd.DataFrame) -> dict[str, pd.Series]:
    p2 = pd.read_csv(LEADERBOARD)
    out = {}
    out["Phase 2 best (v1 PPG+ACC ET)"] = R[(R.channels == "ppg_car660+ppg_car880+ppg_bra660+ppg_bra880+acc_z")
                                            & (R.method == "ExtraTrees") & (R.feature_version == "p2-v1")
                                            & (R.scheme == "loso") & (R.unit_cfg == "win10s5")].iloc[0]
    out["Phase 3a best (v2 b660+acc+pcg ET)"] = R[(R.channels == FIXED) & (R.method == "ExtraTrees")
                                                  & (R.feature_version == "p2-v2") & (R.scheme == "loso")
                                                  & (R.unit_cfg == "win10s5") & (R.families == "all")].iloc[0]
    nml = p2[(p2.track == "ecg_free") & (p2.kind == "no_ml") & (p2.scheme == "loso")].sort_values("win_mae").iloc[0]
    out["No-ML best (P2 PPG best single)"] = pd.Series({"run_id": nml.run_id, "win_mae": nml.win_mae, "win_rmse": nml.win_rmse})
    nested = R[(R.block == "b3_nestedA")]
    if len(nested):
        out["Nested headline (track A)"] = nested.iloc[0]
    ne = R[(R.block == "b3_nestedA_ecg")]
    if len(ne):
        out["Nested with-ECG reference"] = ne.iloc[0]
    return out


def headline_tests(refs: dict, S: pd.DataFrame) -> pd.DataFrame:
    head = refs.get("Nested headline (track A)")
    bestB = S[S.method.str.startswith("tuned")].iloc[0]
    gated = S[S.method.str.startswith("gate")].iloc[0]
    pairs = []
    if head is not None:
        for k in ["Phase 2 best (v1 PPG+ACC ET)", "Phase 3a best (v2 b660+acc+pcg ET)", "No-ML best (P2 PPG best single)"]:
            pairs.append(("Nested headline (track A)", head.run_id, k, refs[k].run_id))
        pairs.append(("Nested headline (track A)", head.run_id, f"Track-B best: {label(bestB)}", bestB.run_id))
    pairs.append((f"Track-B best: {label(bestB)}", bestB.run_id, "Gated ET|Huber", gated.run_id))
    pairs.append(("Gated ET|Huber", gated.run_id, "Phase 3a best (v2 b660+acc+pcg ET)", refs["Phase 3a best (v2 b660+acc+pcg ET)"].run_id))
    rows = []
    for la, ra, lb, rb in pairs:
        a, b = per_subject(preds(ra)).mae, per_subject(preds(rb)).mae
        w = st.wilcoxon(a, b)
        rows.append({"a": la, "b": lb, "mae_a": float(preds(ra).pipe(lambda P: (P.pred - P.y).abs().mean())),
                     "mae_b": float(preds(rb).pipe(lambda P: (P.pred - P.y).abs().mean())),
                     "median_subject_mae_a": float(a.median()), "median_subject_mae_b": float(b.median()),
                     "subjects_a_better": int((a < b).sum()), "p_raw": float(w.pvalue)})
    H = pd.DataFrame(rows)
    H["p_holm"] = multipletests(H.p_raw, method="holm")[1]
    H.to_csv(T / "phase3b_headline_tests.csv", index=False)
    log.info("headline tests:\n%s", H.round(4).to_string(index=False))
    return H


def sensitivity() -> dict:
    s = json.loads((T / "phase3b_state.json").read_text())
    out = {}
    for tag, rid in [("win10s5", s["trackB_best_run"]), ("win8s4", s["win8_run"])]:
        P = preds(rid)
        L = pd.read_parquet(C.LABELS_RECORDING)[["record_id", "median_hr"]]
        rec = P.groupby(["subject", "record_id"]).pred.mean().reset_index().merge(L, on="record_id")
        rec["ae"] = (rec.pred - rec.median_hr).abs()
        out[tag] = rec.groupby("subject").ae.mean()
        out[tag + "_rec"] = rec
    a, b = out["win10s5"], out["win8s4"]
    w = st.wilcoxon(a, b)
    res = {"model": s["trackB_best_model"], "rec_mae_win10": float(out["win10s5_rec"].ae.mean()),
           "rec_mae_win8": float(out["win8s4_rec"].ae.mean()),
           "rec_rmse_win10": float(np.sqrt((out["win10s5_rec"].ae ** 2).mean())),
           "rec_rmse_win8": float(np.sqrt((out["win8s4_rec"].ae ** 2).mean())),
           "median_subject_rec_mae_win10": float(a.median()), "median_subject_rec_mae_win8": float(b.median()),
           "subjects_win8_better": int((b < a).sum()), "wilcoxon_p": float(w.pvalue)}
    pd.DataFrame({"win10s5": a, "win8s4": b}).to_csv(T / "phase3b_sensitivity_persubject_recmae.csv")
    (T / "phase3b_sensitivity.json").write_text(json.dumps(res, indent=2))
    log.info("sensitivity: %s", res)
    return res


def subject9(refs: dict, S: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cands = [("Phase 3a best (v2)", refs["Phase 3a best (v2 b660+acc+pcg ET)"].run_id)]
    for r in S.head(3).itertuples():
        cands.append((r.label + " (v3)", r.run_id))
    if "Nested headline (track A)" in refs:
        cands.append(("Nested headline (v3)", refs["Nested headline (track A)"].run_id))
    for lab, rid in cands:
        P = preds(rid)
        m = P.subject == 9
        e = (P.pred - P.y).abs()
        rows.append({"config": lab, "subject9_mae": float(e[m].mean()), "subject9_bias": float((P.pred - P.y)[m].mean()),
                     "others_median_subject_mae": float(e[~m].groupby(P.subject[~m]).mean().median())})
    # fusion-level check: does the quality-aware fusion reduce subject-9 error vs plain fused median?
    D = E.load("p3-v3", "win10s5")
    chs = FIXED.split("+")
    X = E.design(E.norm_cfg({"v": "p3-v3", "channels": chs, "method": "x"}), D)
    q = qspec_for(X, chs)
    m9 = (D.subject == 9).to_numpy()
    g = QualityGatedMedian(**q).fit(X.to_numpy(float)[~m9]).transform(X.to_numpy(float))[:, -1]
    for name, v in [("fused median (all candidates)", X["fus__all__median"].to_numpy()),
                    ("fus3 quality-weighted median", X["fus3__qw_median"].to_numpy()),
                    ("fold-gated median (fit on other subjects)", g)]:
        e = np.abs(v - D.y.to_numpy())
        rows.append({"config": f"[fusion feature] {name}", "subject9_mae": float(np.nanmean(e[m9])),
                     "subject9_bias": float(np.nanmean((v - D.y.to_numpy())[m9])),
                     "others_median_subject_mae": float(pd.Series(e[~m9]).groupby(D.subject[~m9].to_numpy()).mean().median())})
    R9 = pd.DataFrame(rows)
    R9.to_csv(T / "phase3b_subject9.csv", index=False)
    log.info("subject 9:\n%s", R9.round(3).to_string(index=False))
    return R9


def main() -> None:
    R = reg()
    S = trackB_set(R)
    rank_tests(S, "trackB")
    refs = references(R)
    rng = np.random.default_rng(C.RANDOM_SEED)
    B = []
    for r in S.itertuples():
        B.append({"config": r.label, "group": "track B", "run_id": r.run_id, **bootstrap_ci(preds(r.run_id), rng)})
    for k, r in refs.items():
        B.append({"config": k, "group": "reference", "run_id": r["run_id"], **bootstrap_ci(preds(r["run_id"]), rng)})
    Bt = pd.DataFrame(B)
    Bt.to_csv(T / "phase3b_bootstrap_ci.csv", index=False)
    log.info("bootstrap CIs:\n%s", Bt.drop(columns="run_id").round(3).to_string(index=False))
    headline_tests(refs, S)
    sensitivity()
    subject9(refs, S)
    S.drop(columns=["extra"], errors="ignore").to_csv(T / "phase3b_trackB_leaderboard.csv", index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
