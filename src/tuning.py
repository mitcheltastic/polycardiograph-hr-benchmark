"""Phase 3b: hyper-parameter search spaces, pipelines and nested outer-fold workers.

Everything that learns from data (quality-gate thresholds, imputer, scaler, model, Optuna search,
channel-subset choice) happens inside the outer training fold; the held-out subject is used only
for the final prediction. Inner CV = GroupKFold by subject.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import optuna
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from . import config as C
from .fusion_v3 import QualityGatedMedian, qspec_for

SEED = C.RANDOM_SEED
TUNED_MODELS = ["ExtraTrees", "RandomForest", "LightGBM", "XGBoost", "CatBoost", "HistGB", "Huber", "Ridge",
                "ElasticNet", "SVR", "KNN", "MLP"]
MLP_LAYERS = {"64": (64,), "128": (128,), "64-32": (64, 32), "128-64": (128, 64)}
DEPTHS = {"none": None, "8": 8, "12": 12, "16": 16, "24": 24, "32": 32}
CATBOOST_TASK = "CPU"           # GPU tested in Phase 3b block 0 (see report)
# selection-stage defaults (track A / with-ECG reference)
SELECT_PARAMS = {"ExtraTrees": {"n_estimators": 200},
                 "LightGBM": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 15, "subsample": 0.8,
                              "subsample_freq": 1, "colsample_bytree": 0.5, "min_child_samples": 10}}
# mid-range parameters used only for cost calibration
MID = {"ExtraTrees": {"n_estimators": 350, "max_features": 0.6, "min_samples_leaf": 3, "max_depth": None, "bootstrap": False},
       "RandomForest": {"n_estimators": 300, "max_features": 0.6, "min_samples_leaf": 3, "max_depth": None},
       "LightGBM": {"n_estimators": 450, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
                    "subsample": 0.75, "subsample_freq": 1, "colsample_bytree": 0.65, "reg_lambda": 0.1},
       "XGBoost": {"n_estimators": 450, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.75,
                   "colsample_bytree": 0.65, "min_child_weight": 3, "reg_lambda": 1.0},
       "CatBoost": {"iterations": 400, "depth": 6, "learning_rate": 0.06, "l2_leaf_reg": 3.0},
       "HistGB": {"max_iter": 350, "learning_rate": 0.06, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.1},
       "Huber": {"epsilon": 1.5, "alpha": 1e-3}, "Ridge": {"alpha": 1.0},
       "ElasticNet": {"alpha": 0.03, "l1_ratio": 0.5}, "SVR": {"C": 3.0, "epsilon": 0.1, "gamma": 0.003},
       "KNN": {"n_neighbors": 15, "weights": "distance", "p": 2},
       "MLP": {"hidden": "64-32", "alpha": 1e-3, "learning_rate_init": 1e-3}}


def suggest(t: optuna.Trial, name: str) -> dict:
    if name == "ExtraTrees":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 600, step=50),
                "max_features": t.suggest_float("max_features", 0.2, 1.0),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
                "max_depth": DEPTHS[t.suggest_categorical("max_depth", list(DEPTHS))],
                "bootstrap": t.suggest_categorical("bootstrap", [False, True])}
    if name == "RandomForest":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 500, step=50),
                "max_features": t.suggest_float("max_features", 0.2, 1.0),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
                "max_depth": DEPTHS[t.suggest_categorical("max_depth", list(DEPTHS))]}
    if name == "LightGBM":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": t.suggest_int("num_leaves", 7, 63),
                "min_child_samples": t.suggest_int("min_child_samples", 5, 50),
                "subsample": t.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "XGBoost":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": t.suggest_int("max_depth", 2, 8),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
                "min_child_weight": t.suggest_float("min_child_weight", 1, 10, log=True),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "CatBoost":
        return {"iterations": t.suggest_int("iterations", 200, 600, step=50),
                "depth": t.suggest_int("depth", 4, 8),
                "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 10, log=True)}
    if name == "HistGB":
        return {"max_iter": t.suggest_int("max_iter", 100, 600, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 40),
                "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10, log=True)}
    if name == "Huber":
        return {"epsilon": t.suggest_float("epsilon", 1.1, 2.0), "alpha": t.suggest_float("alpha", 1e-5, 1e-1, log=True)}
    if name == "Ridge":
        return {"alpha": t.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if name == "ElasticNet":
        return {"alpha": t.suggest_float("alpha", 1e-3, 1.0, log=True), "l1_ratio": t.suggest_float("l1_ratio", 0.05, 0.95)}
    if name == "SVR":
        return {"C": t.suggest_float("C", 0.1, 100, log=True), "epsilon": t.suggest_float("epsilon", 0.01, 0.5),
                "gamma": t.suggest_float("gamma", 1e-4, 1e-1, log=True)}
    if name == "KNN":
        return {"n_neighbors": t.suggest_int("n_neighbors", 3, 50), "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
                "p": t.suggest_categorical("p", [1, 2])}
    if name == "MLP":
        return {"hidden": t.suggest_categorical("hidden", list(MLP_LAYERS)),
                "alpha": t.suggest_float("alpha", 1e-5, 1e-1, log=True),
                "learning_rate_init": t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)}
    raise KeyError(name)


def estimator(name: str, p: dict):
    p = dict(p)
    if name == "ExtraTrees":
        return ExtraTreesRegressor(random_state=SEED, n_jobs=1, **p)
    if name == "RandomForest":
        return RandomForestRegressor(random_state=SEED, n_jobs=1, **p)
    if name == "LightGBM":
        return LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1, **p)
    if name == "XGBoost":
        return XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist", **p)
    if name == "CatBoost":
        kw = {"task_type": "GPU", "devices": "0"} if CATBOOST_TASK == "GPU" else {"thread_count": 1}
        return CatBoostRegressor(random_seed=SEED, verbose=0, allow_writing_files=False, **kw, **p)
    if name == "HistGB":
        return HistGradientBoostingRegressor(random_state=SEED, **p)
    if name == "Huber":
        return HuberRegressor(max_iter=2000, **p)
    if name == "Ridge":
        return Ridge(**p)
    if name == "ElasticNet":
        return ElasticNet(max_iter=20000, tol=1e-3, **p)
    if name == "SVR":
        return TransformedTargetRegressor(regressor=SVR(kernel="rbf", **p), transformer=StandardScaler())
    if name == "KNN":
        return KNeighborsRegressor(**p)
    if name == "MLP":
        layers = MLP_LAYERS[p.pop("hidden")]
        return TransformedTargetRegressor(regressor=MLPRegressor(hidden_layer_sizes=layers, max_iter=500, early_stopping=True,
                                                                 n_iter_no_change=20, random_state=SEED, **p),
                                          transformer=StandardScaler())
    raise KeyError(name)


def pipeline(name: str, params: dict, qspec: dict | None = None) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", estimator(name, params))]
    if qspec:
        steps.insert(0, ("qfuse", QualityGatedMedian(**qspec)))
    return Pipeline(steps)


def _quiet():
    warnings.simplefilter("ignore", ConvergenceWarning)
    warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
    warnings.filterwarnings("ignore", category=UserWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def inner_cv_mae(name, params, X, y, groups, idx, k, qspec, trial=None) -> float:
    gkf = GroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    s_err, n = 0.0, 0
    for j, (a, b) in enumerate(gkf.split(idx, groups=groups[idx])):
        tr, te = idx[a], idx[b]
        assert not set(groups[tr]) & set(groups[te])
        m = pipeline(name, params, qspec).fit(X[tr], y[tr])
        e = np.abs(m.predict(X[te]) - y[te])
        s_err += float(e.sum())
        n += len(e)
        if trial is not None:
            trial.report(s_err / n, j)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return s_err / n


def tune(name, X, y, groups, idx, k, n_trials, qspec, seed) -> tuple[dict, float, int, int]:
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))

    def obj(t):
        p = suggest(t, name)
        t.set_user_attr("params", {kk: (vv if not isinstance(vv, tuple) else list(vv)) for kk, vv in p.items()})
        return inner_cv_mae(name, p, X, y, groups, idx, k, qspec, t)

    study.optimize(obj, n_trials=n_trials)
    st = [t.state for t in study.trials]
    best = study.best_trial.user_attrs["params"]
    return best, float(study.best_value), int(sum(s == optuna.trial.TrialState.COMPLETE for s in st)), \
        int(sum(s == optuna.trial.TrialState.PRUNED for s in st))


# ============================================================================ outer-fold workers
def tuned_outer_fold(tag, name, X, y, groups, tr, te, k, n_trials, qspec, seed):
    """Track B: tune `name` on the outer training fold, refit, predict held-out subject."""
    with warnings.catch_warnings():
        _quiet()
        t0 = time.perf_counter()
        best, inner, n_ok, n_pr = tune(name, X, y, groups, tr, k, n_trials, qspec, seed)
        m = pipeline(name, best, qspec).fit(X[tr], y[tr])
        p = m.predict(X[te])
        return tag, te, p, time.perf_counter() - t0, {"params": best, "inner_mae": inner, "n_complete": n_ok,
                                                      "n_pruned": n_pr}


def nested_outer_fold(tag, D, subsets, version, sel_model, tune_model, k, n_trials, tr, te, seed):
    """Track A: choose the channel subset (inner CV, fixed selection model), tune on it, refit, predict."""
    from .engine import design, norm_cfg   # local import keeps worker start-up light
    with warnings.catch_warnings():
        _quiet()
        t0 = time.perf_counter()
        y, g = D["y"].to_numpy(float), D["subject"].to_numpy()
        scores = {}
        mats = {}
        for s in subsets:
            c = norm_cfg({"v": version, "channels": list(s), "method": "x"})
            X = design(c, D)
            q = qspec_for(X, c["channels"]) if version == "p3-v3" else None
            Xa = X.to_numpy(float)
            scores["+".join(c["channels"])] = inner_cv_mae(sel_model, SELECT_PARAMS[sel_model], Xa, y, g, tr, k, q)
            mats["+".join(c["channels"])] = (Xa, q)
        best_s = min(scores, key=scores.get)
        Xa, q = mats[best_s]
        best, inner, n_ok, n_pr = tune(tune_model, Xa, y, g, tr, k, n_trials, q, seed)
        m = pipeline(tune_model, best, q).fit(Xa[tr], y[tr])
        p = m.predict(Xa[te])
        return tag, te, p, time.perf_counter() - t0, {"subset": best_s, "subset_inner_mae": scores[best_s],
                                                      "params": best, "tuned_inner_mae": inner,
                                                      "n_features": int(Xa.shape[1]), "n_complete": n_ok,
                                                      "n_pruned": n_pr,
                                                      "top3_subsets": sorted(scores, key=scores.get)[:3]}


def calib_fit(name, params, X, y, n_tr, qspec):
    with warnings.catch_warnings():
        _quiet()
        t0 = time.perf_counter()
        pipeline(name, params, qspec).fit(X[:n_tr], y[:n_tr])
        return time.perf_counter() - t0
