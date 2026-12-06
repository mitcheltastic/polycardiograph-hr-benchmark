"""Feature QA: counts, NaN rates, constants, HR-candidate agreement with labels and with Phase 1."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C
from .features import feature_columns
from .metrics import regression_metrics

log = logging.getLogger(__name__)

HR_CANDS = ["welch_hr", "harmsum_hr", "acf_hr", "peakcount_hr"]
# Phase 1 baseline method -> equivalent Phase 2 feature (same signal definition)
PHASE1_EQUIV = {**{f"welch_{c}": f"{c}__hr__welch_hr" for c in C.PPG_CHANNELS},
                **{f"peaks_{c}": f"{c}__hr__peakcount_hr" for c in C.PPG_CHANNELS},
                "welch_env_pcg": "pcg__hr__welch_hr", "welch_env_acc_z": "acc_z__hr__welch_hr"}


def load_with_labels(cfg: str) -> pd.DataFrame:
    F = pd.read_parquet(C.FEATURES / f"features_{cfg}.parquet")
    if cfg == "recording":
        L = pd.read_parquet(C.LABELS_RECORDING)[["record_id", "median_hr", "status"]].rename(columns={"median_hr": "y"})
        return F.merge(L, on="record_id", validate="1:1")
    L = pd.read_parquet(C.PROCESSED / f"labels_{cfg}.parquet")[["window_id", "label_hr", "status"]]
    L = L.rename(columns={"window_id": "unit_id", "label_hr": "y"})
    return F.merge(L, on="unit_id", validate="1:1")


def run() -> dict[str, pd.DataFrame]:
    out = {}
    D = pd.read_csv(C.ADMIN / "feature_dictionary.csv")
    out["counts"] = D[D.family != "ctx"].pivot_table(index="channel", columns="family", values="name",
                                                     aggfunc="count", fill_value=0).reindex(C.ALL_CHANNELS)
    out["counts"]["total"] = out["counts"].sum(axis=1)
    nan_rows, const_rows, cand_rows, sp_rows = [], [], [], []
    for cfg in ["win10s5", "win8s4", "recording"]:
        T = load_with_labels(cfg)
        cols = feature_columns(T)
        nan = T[cols].isna().mean()
        for c, v in nan[nan > 0].items():
            nan_rows.append({"config": cfg, "feature": c, "nan_rate": v, "flag_gt5pct": v > 0.05})
        nun = T[cols].nunique(dropna=True)
        for c in nun[nun <= 1].index:
            const_rows.append({"config": cfg, "feature": c})
        for ch in C.ALL_CHANNELS:
            best = None
            for k in HR_CANDS + ["peak1_hr"]:
                col = f"{ch}__hr__{k}"
                m = regression_metrics(T["y"], T[col])
                rho = T[[col, "y"]].corr(method="spearman").iloc[0, 1]
                cand_rows.append({"config": cfg, "channel": ch, "candidate": k, "mae": m["mae"], "rmse": m["rmse"],
                                  "coverage": m["coverage"], "spearman": rho})
                if k in HR_CANDS and (best is None or abs(rho) > abs(best[1])):
                    best = (k, rho, m["mae"])
            sp_rows.append({"config": cfg, "channel": ch, "best_candidate": best[0], "abs_spearman": abs(best[1]),
                            "mae": best[2]})
    out["nan"] = pd.DataFrame(nan_rows)
    out["const"] = pd.DataFrame(const_rows, columns=["config", "feature"])
    out["candidates"] = pd.DataFrame(cand_rows)
    out["best_spearman"] = pd.DataFrame(sp_rows)
    # Phase 1 reproduction
    B = pd.read_csv(C.TABLES / "baselines.csv")
    cand = out["candidates"].assign(feature=lambda d: d.channel + "__hr__" + d.candidate)
    rep = []
    for p1, feat in PHASE1_EQUIV.items():
        for lvl, cfg in [("recording", "recording"), ("window_10s", "win10s5")]:
            b = B[(B.level == lvl) & (B.method == p1)].iloc[0]
            c = cand[(cand.config == cfg) & (cand.feature == feat)].iloc[0]
            rep.append({"phase1_method": p1, "phase2_feature": feat, "level": lvl, "phase1_mae": b["mae"],
                        "phase2_mae": c["mae"], "diff": c["mae"] - b["mae"], "phase1_rmse": b["rmse"],
                        "phase2_rmse": c["rmse"], "within_0.5bpm": abs(c["mae"] - b["mae"]) <= 0.5})
    out["phase1_repro"] = pd.DataFrame(rep)
    return out


def main() -> None:
    Q = run()
    for k, v in Q.items():
        v.to_csv(C.TABLES / f"phase2_featqa_{k}.csv", index=(k == "counts"))
    log.info("feature counts:\n%s", Q["counts"].to_string())
    n = Q["nan"]
    log.info("NaN>5%% features: %s", n[n.flag_gt5pct].groupby("config").size().to_dict())
    log.info("NaN>5%%:\n%s", n[n.flag_gt5pct].sort_values("nan_rate", ascending=False).head(25).to_string())
    log.info("constant columns: %s", Q["const"].groupby("config").size().to_dict())
    log.info("best HR candidate per channel (win10s5):\n%s",
             Q["best_spearman"][Q["best_spearman"].config == "win10s5"].round(3).to_string())
    log.info("Phase 1 reproduction:\n%s", Q["phase1_repro"].round(2).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
