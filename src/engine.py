"""Generalised experiment engine (Phase 3+): channel-level configs, feature families, residual
learning, ensembles and nested stacking. Shares the registry/prediction store with Phase 2.

A run config is a dict:
  v        feature version ("p2-v1" | "p2-v2")       cfg    "win10s5" | "win8s4" | "recording"
  channels list of canonical channels (config order) families "all" or list of {hr,quality,stat,ibi}
  ctx      bool                                      scheme "loso" | "groupkfold5"
  method   "<Model>" | "resid:<Model>" | "ens:<A>+<B>" | "stack:<A>+<B>+..."
Leakage: imputer/scaler (+ meta-learner for stacking, trained on INNER GroupKFold OOF) are fitted
inside each outer training fold; fusion features are row-wise and label-free; subject overlap
between train/test is asserted per fold.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from . import config as C
from . import splits as sp
from .experiments import (MODEL_EXCLUDE, PRED_DIR, REGISTRY, Registry, evaluate, folds_of,
                          fusion_from_channels, make_model)
from .features import feature_path
from .fusion_v3 import QualityGatedMedian, fusion_v3_extra, qspec_for

log = logging.getLogger(__name__)

FAMILIES = ["hr", "quality", "stat", "ibi"]
VERSION_SUFFIX = {"p2-v1": "v1", "p2-v2": "v2", "p3-v3": "v3"}
_DATA: dict = {}
INNER_K = 5                      # inner GroupKFold folds (fallback (a) sets 3)
GATE_GRID = (list(range(80, 101, 5)), list(range(130, 161, 5)))
_SPLITS: dict | None = None


# ============================================================================ config helpers
def norm_cfg(cfg: dict) -> dict:
    c = dict(cfg)
    c["channels"] = [ch for ch in C.ALL_CHANNELS if ch in set(c["channels"])]
    fam = c.get("families", "all")
    c["families"] = "all" if fam == "all" or set(fam) == set(FAMILIES) else [f for f in FAMILIES if f in fam]
    c.setdefault("ctx", False)
    c.setdefault("scheme", "loso")
    c.setdefault("cfg", "win10s5")
    return c


def run_id(cfg: dict) -> str:
    c = norm_cfg(cfg)
    key = {k: c[k] for k in ["v", "cfg", "channels", "families", "ctx", "method", "scheme"]}
    key["engine"] = "e1"
    if "inner_k" in c:                         # only set by Phase 3b+ (keeps earlier run_ids stable)
        key["inner_k"] = c["inner_k"]
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def track_of(channels) -> str:
    return "with_ecg" if any(c.startswith("ecg_") for c in channels) else "ecg_free"


def chan_label(channels) -> str:
    return "+".join(channels)


def sensor_combo_channels(combo: str) -> list[str]:
    from .experiments import SENSOR_CHANNELS
    return [ch for s in combo.lower().split("+") for ch in SENSOR_CHANNELS[s]]


# ============================================================================ data
def load(version: str, cfg: str) -> pd.DataFrame:
    key = (version, cfg)
    if key in _DATA:
        return _DATA[key]
    F = pd.read_parquet(feature_path(cfg, VERSION_SUFFIX[version]))
    R = pd.read_parquet(C.LABELS_RECORDING)[["record_id", "median_hr", "status"]]
    if cfg == "recording":
        D = F.merge(R, on="record_id", validate="1:1")
        D["y"] = D["median_hr"]
    else:
        L = pd.read_parquet(C.PROCESSED / f"labels_{cfg}.parquet")
        L = L[L.valid][["window_id", "label_hr"]].rename(columns={"window_id": "unit_id", "label_hr": "y"})
        D = F.merge(L, on="unit_id", validate="1:1").merge(R, on="record_id", validate="m:1")
    D = D.reset_index(drop=True)
    num = D.select_dtypes("number").columns
    D[num] = D[num].replace([np.inf, -np.inf], np.nan)
    _DATA[key] = D
    return D


def splits() -> dict:
    global _SPLITS
    if _SPLITS is None:
        _SPLITS = sp.load()
    return _SPLITS


def fold_vector(cfg: dict, D: pd.DataFrame) -> np.ndarray:
    level = "recording" if cfg["cfg"] == "recording" else f"window_{cfg['cfg']}"
    return folds_of(splits(), cfg["scheme"], D, level=level)


def design(cfg: dict, D: pd.DataFrame) -> pd.DataFrame:
    chs = set(cfg["channels"])
    fams = FAMILIES if cfg["families"] == "all" else cfg["families"]
    cols = [c for c in D.columns if c.count("__") == 2 and not c.startswith("ctx__")
            and c.split("__")[0] in chs and c.split("__")[1] in fams and not any(e in c for e in MODEL_EXCLUDE)]
    parts = [D[cols], fusion_from_channels(D, cfg["channels"])]
    if cfg["v"] == "p3-v3":
        parts.append(fusion_v3_extra(D, cfg["channels"]))
    X = pd.concat(parts, axis=1)
    if cfg["ctx"]:
        X = pd.concat([X, D[[c for c in D.columns if c.startswith("ctx__")]]], axis=1)
    assert not any(c in X.columns for c in ["y", "median_hr", "label_hr"]), "label leaked into X"
    return X


# ============================================================================ fold workers
def _quiet():
    warnings.simplefilter("ignore", ConvergenceWarning)
    warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")


def with_qfuse(model, qspec):
    """Prepend the fold-fitted quality-gated median (v3) to a Pipeline."""
    if qspec:
        model.steps.insert(0, ("qfuse", QualityGatedMedian(**qspec)))
    return model


def _fit_predict(name, X, y, tr, te, base=None, qspec=None):
    with warnings.catch_warnings():
        _quiet()
        t0 = time.perf_counter()
        m = with_qfuse(make_model(name, n_jobs=1), qspec)
        target = y[tr] - base[tr] if base is not None else y[tr]
        m.fit(X[tr], target)
        p = m.predict(X[te])
        if base is not None:
            p = p + base[te]
        return p, time.perf_counter() - t0


def fold_task(key, method, X, y, groups, tr, te, base, qspec=None, inner_k=5):
    """One outer fold of one config. Returns (key, te, pred, cpu_s, extra)."""
    if method.startswith("stack:"):
        models = method.split(":", 1)[1].split("+")
        cpu = 0.0
        inner = GroupKFold(n_splits=inner_k, shuffle=True, random_state=C.RANDOM_SEED)
        Z = np.full((len(tr), len(models)), np.nan)
        for itr, ite in inner.split(tr, groups=groups[tr]):
            assert not set(groups[tr][itr]) & set(groups[tr][ite])
            for j, mname in enumerate(models):
                p, c = _fit_predict(mname, X[tr], y[tr], itr, ite, qspec=qspec)
                Z[ite, j] = p
                cpu += c
        meta = Ridge(alpha=1.0, positive=True, fit_intercept=True).fit(Z, y[tr])
        P = np.zeros((len(te), len(models)))
        for j, mname in enumerate(models):
            p, c = _fit_predict(mname, X, y, tr, te, qspec=qspec)
            P[:, j] = p
            cpu += c
        return key, te, meta.predict(P), cpu, {"meta_coef": meta.coef_.tolist(), "meta_intercept": float(meta.intercept_)}
    if method.startswith("gate:"):
        # gated A|B: use B when A's prediction < t_low or > t_high; thresholds chosen on INNER OOF
        a, b = method.split(":", 1)[1].split("|")
        cpu = 0.0
        inner = GroupKFold(n_splits=inner_k, shuffle=True, random_state=C.RANDOM_SEED)
        Za, Zb = np.full(len(tr), np.nan), np.full(len(tr), np.nan)
        for itr, ite in inner.split(tr, groups=groups[tr]):
            assert not set(groups[tr][itr]) & set(groups[tr][ite])
            pa, c1 = _fit_predict(a, X[tr], y[tr], itr, ite, qspec=qspec)
            pb, c2 = _fit_predict(b, X[tr], y[tr], itr, ite, qspec=qspec)
            Za[ite], Zb[ite] = pa, pb
            cpu += c1 + c2
        best = (np.inf, None, None)
        for tl in GATE_GRID[0]:
            for th in GATE_GRID[1]:
                g = np.where((Za < tl) | (Za > th), Zb, Za)
                mae = float(np.mean(np.abs(g - y[tr])))
                if mae < best[0]:
                    best = (mae, tl, th)
        pa, c1 = _fit_predict(a, X, y, tr, te, qspec=qspec)
        pb, c2 = _fit_predict(b, X, y, tr, te, qspec=qspec)
        p = np.where((pa < best[1]) | (pa > best[2]), pb, pa)
        return key, te, p, cpu + c1 + c2, {"t_low": best[1], "t_high": best[2], "inner_mae": best[0],
                                           "frac_gated": float(np.mean(p == pb))}
    name = method.split(":", 1)[1] if method.startswith("resid:") else method
    p, cpu = _fit_predict(name, X, y, tr, te, base if method.startswith("resid:") else None, qspec=qspec)
    return key, te, p, cpu, {}


# ============================================================================ runner
class Engine:
    def __init__(self, n_jobs: int = C.N_JOBS, phase: str = "3a", inner_k: int = 5):
        self.n_jobs = n_jobs
        self.phase = phase
        self.inner_k = inner_k
        self.reg = Registry(REGISTRY)

    def done(self, cfg) -> bool:
        return self.reg.done(run_id(cfg))

    def result(self, cfg) -> dict:
        rid = run_id(cfg)
        return self.reg.df[self.reg.df.run_id == rid].iloc[0].to_dict()

    def predictions(self, cfg) -> pd.DataFrame:
        return pd.read_parquet(PRED_DIR / f"{run_id(cfg)}.parquet")

    def _register(self, cfg, D, fold, pred, cpu, n_feat, block, extra):
        rid = run_id(cfg)
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"unit_id": D.unit_id, "record_id": D.record_id, "subject": D.subject, "status": D.status,
                      "fold": fold, "y": D.y, "pred": pred}).to_parquet(PRED_DIR / f"{rid}.parquet", index=False)
        row = {"run_id": rid, "status": "done", "phase": self.phase, "block": block, "feature_version": cfg["v"],
               "unit_cfg": cfg["cfg"], "channels": chan_label(cfg["channels"]), "n_channels": len(cfg["channels"]),
               "track": track_of(cfg["channels"]), "families": "all" if cfg["families"] == "all" else "+".join(cfg["families"]),
               "ctx": cfg["ctx"], "method": cfg["method"], "scheme": cfg["scheme"], "n_features": n_feat,
               "cpu_s": cpu, "time_s": cpu / max(self.n_jobs, 1), "finished": pd.Timestamp.now().isoformat(timespec="seconds"),
               "extra": json.dumps(extra) if extra else "", "inner_k": cfg.get("inner_k"), **evaluate(D, pred)}
        self.reg.add(row)
        return row

    def run_many(self, cfgs: list[dict], block: str, progress_every: int = 25) -> list[dict]:
        """Run all configs (skipping completed ones); ensembles are resolved after their components."""
        cfgs = [norm_cfg(c) for c in cfgs]
        ens = [c for c in cfgs if c["method"].startswith("ens:")]
        comps = [dict(c, method=m) for c in ens for m in c["method"].split(":", 1)[1].split("+")]
        todo = [c for c in cfgs + comps if not c["method"].startswith("ens:")]
        uniq = {run_id(c): c for c in todo if not self.done(c)}
        if uniq:
            self._run_fitted(list(uniq.values()), block, progress_every)
        for c in ens:
            if not self.done(c):
                self._run_ensemble(c, block)
        return [self.result(c) for c in cfgs]

    def _run_fitted(self, cfgs: list[dict], block: str, progress_every: int) -> None:
        state = {}
        t_start = time.time()

        def tasks():
            for c in cfgs:
                rid = run_id(c)
                D = load(c["v"], c["cfg"])
                fold = fold_vector(c, D)
                X = design(c, D)
                Xa = X.to_numpy(np.float64)
                y = D["y"].to_numpy(float)
                groups = D["subject"].to_numpy()
                base = fusion_from_channels(D, c["channels"])["fus__all__median"].to_numpy() \
                    if c["method"].startswith("resid:") else None
                qspec = qspec_for(X, c["channels"]) if c["v"] == "p3-v3" else None
                ks = np.unique(fold)
                state[rid] = {"cfg": c, "D": D, "fold": fold, "pred": np.full(len(D), np.nan), "left": len(ks),
                              "cpu": 0.0, "n_feat": X.shape[1], "extra": defaultdict(list)}
                for k in ks:
                    tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
                    assert not set(groups[tr]) & set(groups[te]), "subject overlap"
                    yield delayed(fold_task)(rid, c["method"], Xa, y, groups, tr, te, base, qspec, c.get("inner_k", self.inner_k))

        n_done = 0
        par = Parallel(n_jobs=self.n_jobs, return_as="generator_unordered", pre_dispatch="3*n_jobs")
        for rid, te, p, cpu, extra in par(tasks()):
            s = state[rid]
            s["pred"][te] = p
            s["cpu"] += cpu
            for k, v in extra.items():
                s["extra"][k].append(v)
            s["left"] -= 1
            if s["left"] == 0:
                row = self._register(s["cfg"], s["D"], s["fold"], s["pred"], s["cpu"], s["n_feat"], block,
                                     dict(s["extra"]))
                n_done += 1
                if n_done % progress_every == 0 or len(cfgs) <= 40:
                    log.info("[%s] %d/%d %-45s %-26s %-11s MAE=%.3f RMSE=%.2f (cpu %.0fs, %.0fs elapsed)", block,
                             n_done, len(cfgs), row["channels"][:45], row["method"][:26], row["scheme"],
                             row["win_mae"], row["win_rmse"], row["cpu_s"], time.time() - t_start)
                del state[rid]

    def _run_ensemble(self, cfg: dict, block: str) -> dict:
        parts = cfg["method"].split(":", 1)[1].split("+")
        preds = [self.predictions(dict(cfg, method=m)) for m in parts]
        D = load(cfg["v"], cfg["cfg"])
        for P in preds:
            assert (P.unit_id.to_numpy() == D.unit_id.to_numpy()).all()
        pred = np.mean([P.pred.to_numpy() for P in preds], axis=0)
        row = self._register(cfg, D, preds[0].fold.to_numpy(), pred, 0.0, 0, block, {})
        log.info("[%s] %-45s %-26s MAE=%.3f RMSE=%.2f (no fitting)", block, row["channels"][:45], row["method"],
                 row["win_mae"], row["win_rmse"])
        return row


# ============================================================================ runtime model
class CostModel:
    """CPU seconds per fold fit ~ a_m * n_features * n_train, calibrated under parallel load."""

    def __init__(self, a: dict[str, float], n_jobs: int):
        self.a = a
        self.n_jobs = n_jobs

    def fit_cpu(self, method: str, n_feat: int, n_train: int) -> float:
        name = method.split(":", 1)[1] if method.startswith("resid:") else method
        return self.a[name] * n_feat * n_train

    def run_cpu(self, method: str, n_feat: int, n_rows: int, n_subjects_train: float, n_folds: int,
                n_train_frac: float) -> float:
        n_tr = n_rows * n_train_frac
        if method.startswith("ens:"):
            return 0.0
        if method.startswith("stack:"):
            ms = method.split(":", 1)[1].split("+")
            return n_folds * sum(5 * self.fit_cpu(m, n_feat, 0.8 * n_tr) + self.fit_cpu(m, n_feat, n_tr) for m in ms)
        return n_folds * self.fit_cpu(method, n_feat, n_tr)

    def wall_h(self, total_cpu: float) -> float:
        return total_cpu / self.n_jobs / 3600
