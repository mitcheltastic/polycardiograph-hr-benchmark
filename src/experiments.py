"""Phase 2: sensor-level combination search (15 sensor subsets x ctx on/off x methods).

Main setting: win10s5 windows, target = window label (60/median RR), subject-grouped CV from
splits.json. Imputer + scaler are fitted INSIDE each training fold (sklearn Pipeline).
Every run is checkpointed in 04_experiments/registry.parquet (config hash) and its out-of-fold
predictions are saved to 04_experiments/predictions/<run_id>.parquet.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import time
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from . import config as C
from . import splits as sp
from .metrics import regression_metrics

log = logging.getLogger(__name__)

FEATURE_VERSION = "p2-v1"
CFG = "win10s5"
SENSORS = ["ecg", "ppg", "acc", "pcg"]
SENSOR_CHANNELS = {"ecg": C.ECG_CHANNELS, "ppg": C.PPG_CHANNELS, "acc": ["acc_z"], "pcg": ["pcg"]}
HR_CANDS = ["welch_hr", "harmsum_hr", "acf_hr", "peakcount_hr"]          # v1 names (Phase 2)
ALL_CANDS = ["welch_hr", "harmsum_hr", "harmprod_hr", "acf_hr", "peakcount_hr"]  # v1 or v2, discovered
MODEL_EXCLUDE = ["__perfusion_index"]      # DC removed at source -> degenerate (max ~1.9e4); kept in files only
EXP_DIR = C.EXPERIMENTS
PRED_DIR = EXP_DIR / "predictions"
REGISTRY = EXP_DIR / "registry.parquet"
LEADERBOARD = C.TABLES / "phase2_leaderboard.csv"
BUDGET_H = 3.0
NML_METHODS = ["nml_best_single", "nml_median", "nml_qweighted"]


# ============================================================================ combinations
def combinations() -> list[tuple[str, ...]]:
    return [c for k in range(1, 5) for c in itertools.combinations(SENSORS, k)]


def combo_name(c) -> str:
    return "+".join(s.upper() for s in c)


def track(c) -> str:
    return "with_ecg" if "ecg" in c else "ecg_free"


# ============================================================================ models
def make_model(name: str, n_jobs: int = 1):
    s = C.RANDOM_SEED
    scaled_y = lambda m: TransformedTargetRegressor(regressor=m, transformer=StandardScaler())  # noqa: E731
    models = {
        "Dummy": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1, max_iter=20000, tol=1e-3),
        "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=20000, tol=1e-3),
        "Huber": HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=2000),
        "SVR": scaled_y(SVR(kernel="rbf", C=3.0, epsilon=0.05, gamma="scale")),
        "KNN": KNeighborsRegressor(n_neighbors=10, weights="distance"),
        "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.33,
                                              random_state=s, n_jobs=n_jobs),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                          random_state=s, n_jobs=n_jobs),
        "HistGB": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                l2_regularization=1.0, random_state=s),
        "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                                colsample_bytree=0.5, tree_method="hist", random_state=s, n_jobs=n_jobs),
        "LightGBM": LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=15, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.5, min_child_samples=10,
                                  random_state=s, n_jobs=n_jobs, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05, random_seed=s,
                                      thread_count=n_jobs, verbose=0, allow_writing_files=False),
        "MLP": scaled_y(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
                                     max_iter=600, early_stopping=True, n_iter_no_change=20, random_state=s)),
    }
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("model", models[name])])


MODEL_NAMES = ["Dummy", "Ridge", "Lasso", "ElasticNet", "Huber", "SVR", "KNN", "RandomForest", "ExtraTrees",
               "HistGB", "XGBoost", "LightGBM", "CatBoost", "MLP"]


# ============================================================================ data
def load_data() -> pd.DataFrame:
    F = pd.read_parquet(C.FEATURES / f"features_{CFG}.parquet")
    L = pd.read_parquet(C.PROCESSED / f"labels_{CFG}.parquet")
    L = L[L.valid][["window_id", "label_hr", "status"]].rename(columns={"window_id": "unit_id", "label_hr": "y"})
    D = F.merge(L, on="unit_id", validate="1:1")
    R = pd.read_parquet(C.LABELS_RECORDING)[["record_id", "median_hr"]]
    D = D.merge(R, on="record_id", validate="m:1").reset_index(drop=True)
    num = D.select_dtypes("number").columns
    D[num] = D[num].replace([np.inf, -np.inf], np.nan)
    return D


def channels_of(combo) -> list[str]:
    return [ch for s in combo for ch in SENSOR_CHANNELS[s]]


def cands_present(D: pd.DataFrame, chs) -> list[str]:
    return [k for k in ALL_CANDS if all(f"{c}__hr__{k}" in D.columns for c in chs)]


def fusion_features(D: pd.DataFrame, combo) -> pd.DataFrame:
    """Row-wise (no fitting) fusion of HR candidates across the combination's channels only."""
    return fusion_from_channels(D, channels_of(combo))


def fusion_from_channels(D: pd.DataFrame, chs) -> pd.DataFrame:
    chs = list(chs)
    W = D[[f"{c}__quality__spec_conc" for c in chs]].to_numpy(float)
    out = {}
    allv = []
    cands = cands_present(D, chs)
    for k in cands:
        V = D[[f"{c}__hr__{k}" for c in chs]].to_numpy(float)
        allv.append(V)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(V, axis=1)
            out[f"fus__{k}__median"] = med
            out[f"fus__{k}__mad"] = np.nanmedian(np.abs(V - med[:, None]), axis=1)
            out[f"fus__{k}__min"] = np.nanmin(V, axis=1)
            out[f"fus__{k}__max"] = np.nanmax(V, axis=1)
            m = np.isfinite(V)
            out[f"fus__{k}__qwmean"] = np.nansum(np.where(m, V * W, 0), axis=1) / np.where(
                m, W, 0).sum(axis=1).clip(1e-12)
    A = np.concatenate(allv, axis=1)
    WA = np.tile(W, len(cands))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["fus__all__median"] = np.nanmedian(A, axis=1)
        m = np.isfinite(A)
        out["fus__all__qwmean"] = np.nansum(np.where(m, A * WA, 0), axis=1) / np.where(m, WA, 0).sum(axis=1).clip(1e-12)
    return pd.DataFrame(out, index=D.index)


def design_matrix(D: pd.DataFrame, combo, ctx: bool) -> pd.DataFrame:
    chs = channels_of(combo)
    cols = [c for c in D.columns if "__" in c and c.split("__")[0] in chs
            and not any(e in c for e in MODEL_EXCLUDE)]
    X = pd.concat([D[cols], fusion_features(D, combo)], axis=1)
    if ctx:
        X = pd.concat([X, D[[c for c in D.columns if c.startswith("ctx__")]]], axis=1)
    return X


# ============================================================================ runs
def run_id(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def folds_of(splits: dict, scheme: str, D: pd.DataFrame, level: str | None = None) -> np.ndarray:
    """Fold index (int) per row; test subjects from splits.json (default: window_win10s5 level)."""
    fl = splits["levels"][level or f"window_{CFG}"][scheme]
    fold = np.full(len(D), -1)
    for f in fl:
        fold[D.subject.isin(f["test_subjects"]).to_numpy()] = f["fold"]
    assert (fold >= 0).all()
    for f in fl:                                  # zero subject overlap, re-asserted at use time
        te = D.subject[fold == f["fold"]].unique()
        tr = D.subject[fold != f["fold"]].unique()
        assert not set(te) & set(tr)
    return fold


def _fit_fold(name: str, X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
        m = make_model(name, n_jobs=1)
        m.fit(X[tr], y[tr])
        return te, m.predict(X[te])


def predict_model(name, X: pd.DataFrame, y, fold, n_jobs=C.N_JOBS) -> np.ndarray:
    Xa = X.to_numpy(np.float64)
    pred = np.full(len(y), np.nan)
    ks = np.unique(fold)
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(name, Xa, y, np.where(fold != k)[0], np.where(fold == k)[0])
                                  for k in ks)
    for te, p in res:
        pred[te] = p
    return pred


def predict_nml(method: str, D: pd.DataFrame, combo, fold) -> np.ndarray:
    fus = fusion_features(D, combo)
    if method == "nml_median":
        return fus["fus__all__median"].to_numpy()
    if method == "nml_qweighted":
        return fus["fus__all__qwmean"].to_numpy()
    # best single-channel HR candidate, selected on the TRAINING fold only. NaN windows of a
    # candidate fall back to the fused median, and selection uses the training MAE of exactly that
    # candidate-with-fallback rule (v2; v1 used an ad-hoc NaN penalty that mis-selected).
    cands = [f"{c}__hr__{k}" for c in channels_of(combo) for k in HR_CANDS]
    y = D["y"].to_numpy()
    fb = fus["fus__all__median"].to_numpy()
    filled = {c: np.where(np.isfinite(D[c].to_numpy()), D[c].to_numpy(), fb) for c in cands}
    pred = np.full(len(D), np.nan)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        maes = {c: np.nanmean(np.abs(v[tr] - y[tr])) for c, v in filled.items()}
        best = min(maes, key=maes.get)
        pred[te] = filled[best][te]
    return pred


def bands_mae(y, p) -> dict:
    out = {}
    edges = [(-np.inf, 90), (90, 110), (110, 130), (130, 150), (150, np.inf)]
    for (a, b), lab in zip(edges, ["le90", "90_110", "110_130", "130_150", "gt150"]):
        m = (y > a) & (y <= b) if np.isfinite(a) else (y <= b)
        out[f"mae_hr_{lab}"] = float(np.nanmean(np.abs(p[m] - y[m]))) if m.any() else np.nan
    return out


def evaluate(D: pd.DataFrame, pred: np.ndarray) -> dict:
    y = D["y"].to_numpy()
    m = regression_metrics(y, pred)
    m = {f"win_{k}": v for k, v in m.items()}
    rec = pd.DataFrame({"record_id": D.record_id, "p": pred, "t": D.median_hr}).groupby("record_id").mean()
    rm = regression_metrics(rec.t, rec.p)
    m.update(rec_mae=rm["mae"], rec_rmse=rm["rmse"], rec_r=rm["pearson_r"])
    m.update(bands_mae(y, pred))
    for st in ["B", "A"]:
        s = (D.status == st).to_numpy()
        m[f"mae_{st}"] = float(np.nanmean(np.abs(pred[s] - y[s])))
    err = np.abs(pred - y)
    m["frac_err_gt5"] = float(np.nanmean(err > 5))
    m["frac_err_gt10"] = float(np.nanmean(err > 10))
    return m


class Registry:
    def __init__(self, path=REGISTRY):
        self.path = path
        self.df = pd.read_parquet(path) if path.exists() else pd.DataFrame()

    def done(self, rid: str) -> bool:
        return len(self.df) > 0 and rid in set(self.df.loc[self.df.status == "done", "run_id"])

    def add(self, row: dict) -> None:
        self.df = pd.concat([self.df[self.df.get("run_id", pd.Series(dtype=str)) != row["run_id"]]
                             if len(self.df) else self.df, pd.DataFrame([row])], ignore_index=True)
        tmp = self.path.with_suffix(".tmp.parquet")
        self.df.to_parquet(tmp, index=False)
        tmp.replace(self.path)


def run_one(reg: Registry, D, splits, combo, ctx: bool, method: str, scheme: str, phase: str) -> dict:
    cfg = {"v": FEATURE_VERSION, "cfg": CFG, "combo": list(combo), "ctx": ctx, "method": method, "scheme": scheme}
    rid = run_id(cfg)
    if reg.done(rid):
        return reg.df[reg.df.run_id == rid].iloc[0].to_dict()
    fold = folds_of(splits, scheme, D)
    t0 = time.time()
    if method in NML_METHODS:
        pred = predict_nml(method, D, combo, fold)
        n_feat = 0
    else:
        X = design_matrix(D, combo, ctx)
        n_feat = X.shape[1]
        pred = predict_model(method, X, D["y"].to_numpy(), fold)
    dt = time.time() - t0
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"unit_id": D.unit_id, "record_id": D.record_id, "subject": D.subject, "status": D.status,
                  "fold": fold, "y": D.y, "pred": pred}).to_parquet(PRED_DIR / f"{rid}.parquet", index=False)
    row = {"run_id": rid, "status": "done", "phase": phase, "combo": combo_name(combo), "track": track(combo),
           "n_sensors": len(combo), "ctx": ctx, "method": method, "scheme": scheme, "n_features": n_feat,
           "time_s": dt, "finished": pd.Timestamp.now().isoformat(timespec="seconds"), **evaluate(D, pred)}
    reg.add(row)
    log.info("[%s] %-14s ctx=%d %-15s %-11s MAE=%.3f RMSE=%.2f (%.1fs, %d feats)", phase, combo_name(combo),
             ctx, method, scheme, row["win_mae"], row["win_rmse"], dt, n_feat)
    return row


def all_methods():
    return NML_METHODS + MODEL_NAMES


def main() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    D = load_data()
    splits = sp.load()
    reg = Registry()
    log.info("data: %d windows, %d subjects; n_jobs=%d", len(D), D.subject.nunique(), C.N_JOBS)

    # ---- C5 timing pilot: PPG+ACC+PCG, no ctx, all methods, LOSO
    pilot = ("ppg", "acc", "pcg")
    prow = [run_one(reg, D, splits, pilot, False, m, "loso", "pilot") for m in all_methods()]
    P = pd.DataFrame(prow)[["method", "n_features", "time_s", "win_mae", "win_rmse"]]
    P.to_csv(C.TABLES / "phase2_timing_pilot.csv", index=False)
    combos = combinations()
    nf_pilot = P.n_features.max()
    nf_all = [design_matrix(D.head(5), c, ctx).shape[1] for c in combos for ctx in (False, True)]
    scale = np.mean(nf_all) / nf_pilot
    est_loso_h = (P.time_s.sum() * len(nf_all) * scale) / 3600
    log.info("pilot timing (s):\n%s", P.round(2).to_string())
    log.info("LOSO full-run estimate: %.2f h (%d configs x %d methods, feature scale %.2f)",
             est_loso_h, len(nf_all), len(P), scale)
    scheme = "loso" if est_loso_h <= BUDGET_H else "groupkfold5"
    json.dump({"est_loso_h": est_loso_h, "screen_scheme": scheme, "budget_h": BUDGET_H, "feature_scale": scale},
              open(C.TABLES / "phase2_timing_decision.json", "w"), indent=2)

    # ---- full grid with the chosen scheme
    for combo in combos:
        for ctx in (False, True):
            for m in all_methods():
                if m in NML_METHODS and ctx:
                    continue                      # no-ML references ignore ctx
                run_one(reg, D, splits, combo, ctx, m, scheme, "grid")

    # ---- if screened: re-run the top 5 per track (models only) with LOSO
    if scheme != "loso":
        R = reg.df[(reg.df.scheme == scheme) & (~reg.df.method.isin(NML_METHODS + ["Dummy"]))]
        top = R.sort_values("win_mae").groupby("track").head(5)
        for r in top.itertuples():
            combo = tuple(s.lower() for s in r.combo.split("+"))
            run_one(reg, D, splits, combo, bool(r.ctx), r.method, "loso", "confirm")
        for combo in combos:                      # no-ML references are cheap: LOSO for all
            for m in NML_METHODS:
                run_one(reg, D, splits, combo, False, m, "loso", "confirm")
    build_leaderboard(reg.df)


def build_leaderboard(R: pd.DataFrame) -> pd.DataFrame:
    R = R[R.status == "done"].copy()
    R["kind"] = np.where(R.method.isin(NML_METHODS), "no_ml", np.where(R.method == "Dummy", "dummy", "model"))
    cols = ["track", "combo", "n_sensors", "ctx", "method", "kind", "scheme", "win_mae", "win_rmse", "win_r2",
            "win_mape", "win_pearson_r", "win_ba_bias", "win_ba_loa_low", "win_ba_loa_high", "win_coverage",
            "rec_mae", "rec_rmse", "mae_hr_le90", "mae_hr_90_110", "mae_hr_110_130", "mae_hr_130_150",
            "mae_hr_gt150", "mae_B", "mae_A", "frac_err_gt5", "frac_err_gt10", "n_features", "time_s", "phase", "run_id"]
    L = R[cols].sort_values(["scheme", "win_mae"])
    L.to_csv(LEADERBOARD, index=False)
    log.info("leaderboard: %d runs -> %s", len(L), LEADERBOARD)
    return L


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
