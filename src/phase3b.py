"""Phase 3b orchestration: calibration + guarded estimate (with pre-approved fallbacks), feature v3,
gated Huber/ExtraTrees, nested headline (track A), tuned model comparison (track B), sensitivity."""
from __future__ import annotations

import itertools
import json
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from . import config as C
from . import engine as E
from . import features as Fx
from . import tuning as Tu
from .experiments import make_model
from .fusion_v3 import qspec_for

log = logging.getLogger(__name__)
T = C.TABLES
STATE = T / "phase3b_state.json"
BUDGET_H = 3.0
ECG_FREE_CH = C.PPG_CHANNELS + ["acc_z", "pcg"]
FIXED = ["ppg_bra660", "acc_z", "pcg"]
C660 = ["ppg_car660", "acc_z", "pcg"]
PPG_ACC = E.sensor_combo_channels("PPG+ACC")
IMBALANCE = 1.15


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(**kw) -> dict:
    s = state()
    s.update(kw)
    STATE.write_text(json.dumps(s, indent=2, default=str))
    return s


def nj() -> int:
    return state().get("n_jobs", 12)


def fv() -> str:
    return state().get("feature_version", "p3-v3")


def K() -> int:
    return state().get("inner_k", 5)


def NT() -> int:
    return state().get("n_trials", 30)


def subsets(items, require=None):
    out = [list(c) for k in range(1, len(items) + 1) for c in itertools.combinations(items, k)]
    return [s for s in out if require is None or any(require(x) for x in s)]


def ecfg(chs, method, v=None, unit="win10s5", **kw) -> dict:
    return E.norm_cfg({"v": v or fv(), "cfg": unit, "channels": list(chs), "method": method, "scheme": "loso", **kw})


# ============================================================================ 0. calibration
def calib() -> None:
    if not Fx.feature_path("win10s5", "v3").exists():
        Fx.main(version="v3")
    if not Fx.feature_path("win8s4", "v3").exists():
        raise RuntimeError("v3 win8s4 features missing")
    D = E.load("p3-v3", "win10s5")
    c = ecfg(FIXED, "x", v="p3-v3")
    X = E.design(c, D)
    q = qspec_for(X, FIXED)
    Xa, y = X.to_numpy(float), D.y.to_numpy(float)
    n_tr = int(len(y) * 31 / 32 * 0.8)
    nf = X.shape[1]
    a = {}
    jobs = nj()
    specs = [(m, Tu.MID[m], m) for m in Tu.TUNED_MODELS]
    specs += [("ExtraTrees", Tu.SELECT_PARAMS["ExtraTrees"], "ET_select"),
              ("LightGBM", Tu.SELECT_PARAMS["LightGBM"], "LGBM_select")]
    for name, params, key in specs:
        t0 = time.time()
        walls = Parallel(n_jobs=jobs)(delayed(Tu.calib_fit)(name, params, Xa, y, n_tr, q) for _ in range(jobs))
        a[key] = float(np.mean(walls)) / (nf * n_tr)
        log.info("calibration %-12s contended fit %.2fs (batch %.1fs) a=%.3g", key, np.mean(walls), time.time() - t0, a[key])
    # Phase 2-default ET / Huber (gated block, re-check) via the engine's make_model
    from .engine import _fit_predict
    for name in ["ExtraTrees", "Huber"]:
        idx = np.arange(len(y))
        walls = Parallel(n_jobs=jobs)(delayed(_fit_predict)(name, Xa, y, idx[:n_tr], idx[n_tr:], None, q)
                                      for _ in range(jobs))
        a[f"{name}_p2"] = float(np.mean([w[1] for w in walls])) / (nf * n_tr)
    # CatBoost CPU vs GPU throughput (one GPU device runs fits serially)
    cpu_fit = a["CatBoost"] * nf * n_tr
    try:
        Tu.CATBOOST_TASK = "GPU"
        gpu_fit = Tu.calib_fit("CatBoost", Tu.MID["CatBoost"], Xa, y, n_tr, q)
    except Exception as e:  # noqa: BLE001
        gpu_fit = float("inf")
        log.info("CatBoost GPU failed: %s", e)
    finally:
        Tu.CATBOOST_TASK = "CPU"
    # The GPU is otherwise idle: if a GPU fit beats a contended CPU fit, CatBoost runs on a dedicated GPU lane
    # CONCURRENTLY with the CPU worker pool (which handles the other models).
    cb = "GPU" if gpu_fit < cpu_fit else "CPU"
    log.info("CatBoost: contended CPU fit %.1fs vs GPU fit %.1fs -> %s%s", cpu_fit, gpu_fit, cb,
             " (concurrent GPU lane)" if cb == "GPU" else "")
    save_state(n_jobs=jobs, cost_a=a, nf_fixed=nf, catboost_task=cb, catboost_cpu_fit_s=cpu_fit,
               catboost_gpu_fit_s=gpu_fit)


# ============================================================================ estimate + guard
def _avg_nf(chs_list, version="p3-v3") -> float:
    D = E.load(version, "win10s5").head(3)
    return float(np.mean([E.design(ecfg(s, "x", v=version), D).shape[1] for s in chs_list]))


def estimate_blocks(k, trials, outer_A, ecg_outer) -> dict[str, float]:
    s = state()
    a = s["cost_a"]
    N = 1690
    n_out = N * 31 / 32
    n_in = n_out * (k - 1) / k
    nf = s["nf_fixed"]
    folds = 32
    fit = lambda key, f, n: a[key] * f * n  # noqa: E731
    est = {}
    est["b1_v3_recheck"] = 3 * folds * fit("ExtraTrees_p2", 160, n_out)
    est["b2_gated"] = 2 * folds * ((k + 1) * (fit("ExtraTrees_p2", nf, n_in) + fit("Huber_p2", nf, n_in))) \
        + 4 * folds * fit("ExtraTrees_p2", nf, n_out)
    cpu_pool, gpu_lane = 0.0, 0.0
    for m in Tu.TUNED_MODELS:
        if m == "CatBoost" and s.get("catboost_task") == "GPU":
            gpu_lane = folds * (trials * k + 1) * s["catboost_gpu_fit_s"]         # serial, own lane (wall s)
        else:
            cpu_pool += folds * (trials * k * fit(m, nf, n_in) + fit(m, nf, n_out))
    est["b4_trackB_tuned"] = max(cpu_pool, gpu_lane * nj())                       # in pool-CPU-seconds
    nfA = _avg_nf(subsets(ECG_FREE_CH))
    oA = folds if outer_A == "loso" else 8
    nA_in = (N * (oA - 1) / oA) * (k - 1) / k
    est["b3_trackA_nested"] = oA * (63 * k * fit("ET_select", nfA, nA_in) + trials * k * fit("ExtraTrees", nf, nA_in))
    est["b3_trackA_with_ecg"] = 0.0
    if ecg_outer:
        withe = subsets(C.ALL_CHANNELS, require=lambda x: x.startswith("ecg_"))
        nfE = _avg_nf(withe[::40])
        oE = folds if ecg_outer == "loso" else 8
        nE_in = (N * (oE - 1) / oE) * (k - 1) / k
        est["b3_trackA_with_ecg"] = oE * (960 * k * fit("LGBM_select", nfE, nE_in) + 20 * k * fit("LightGBM", nfE, nE_in))
    est["b5_sensitivity_win8"] = folds * (trials * k * fit("ExtraTrees", nf, n_in * 1.4) + fit("ExtraTrees", nf, n_out * 1.4))
    return {b: v / nj() * IMBALANCE / 3600 for b, v in est.items()}


def estimate() -> None:
    levels = [("default", 5, 30, "loso"), ("(a) inner GKF3", 3, 30, "loso"), ("(a)+(b) 15 trials", 3, 15, "loso"),
              ("(a)+(b)+(c) outer GKF8 for block 3", 3, 15, "groupkfold8")]
    rows, chosen = [], None
    for lab, k, tr, oA in levels:
        e = estimate_blocks(k, tr, oA, None)
        tot = sum(e.values())
        rows.append({"level": lab, **{kk: round(v, 3) for kk, v in e.items()}, "total_h": round(tot, 3)})
        log.info("estimate [%s]: total %.2f h  %s", lab, tot, {kk: round(v, 2) for kk, v in e.items()})
        if tot <= BUDGET_H and chosen is None:
            chosen = (lab, k, tr, oA, tot)
    Est = pd.DataFrame(rows)
    Est.to_csv(T / "phase3b_runtime_estimate.csv", index=False)
    if chosen is None:
        raise SystemExit("STOP: Phase 3b projected > 3 h even with all fallbacks; see phase3b_runtime_estimate.csv")
    lab, k, tr, oA, tot = chosen
    # optional with-ECG nested reference: include only if it still fits in the budget
    ecg = None
    for outer in (["loso", "groupkfold8"] if oA == "loso" else ["groupkfold8"]):
        e2 = estimate_blocks(k, tr, oA, outer)
        if sum(e2.values()) <= BUDGET_H:
            ecg = outer
            tot = sum(e2.values())
            break
    log.info("CHOSEN: %s (inner k=%d, trials=%d, track-A outer=%s); with-ECG nested reference: %s; total %.2f h",
             lab, k, tr, oA, ecg or "skipped (over budget)", tot)
    save_state(fallback_level=lab, inner_k=k, n_trials=tr, outer_A=oA, ecg_reference_outer=ecg, estimate_total_h=tot)


def announce(block: str) -> None:
    s = state()
    e = estimate_blocks(K(), NT(), s["outer_A"], s.get("ecg_reference_outer"))
    keymap = {"b1": "b1_v3_recheck", "b2": "b2_gated", "b3": "b3_trackA_nested", "b4": "b4_trackB_tuned",
              "b5": "b5_sensitivity_win8"}
    extra = e["b3_trackA_with_ecg"] if block == "b3" else 0
    log.info("=== %s: estimated %.1f min (inner k=%d, trials=%d) ===", block, 60 * (e[keymap[block]] + extra), K(), NT())


# ============================================================================ 1. feature v3 re-check
def b1() -> None:
    announce("b1")
    eng = E.Engine(nj(), phase="3b")
    sets = [FIXED, ECG_FREE_CH, PPG_ACC]
    cfgs = [ecfg(s, "ExtraTrees", v=v) for s in sets for v in ("p2-v2", "p3-v3")]
    R = pd.DataFrame(eng.run_many(cfgs, block="b1_v3_recheck"))
    R["set"] = R.channels.map({"+".join(FIXED): "b660+acc+pcg", "+".join(ECG_FREE_CH): "all 6 ECG-free",
                               "+".join(PPG_ACC): "PPG+ACC"})
    P = R.pivot_table(index="set", columns="feature_version", values=["win_mae", "win_rmse", "mae_hr_le90", "mae_hr_gt150"])
    P.to_csv(T / "phase3b_v3_recheck.csv")
    m2, m3 = R[R.feature_version == "p2-v2"].win_mae.mean(), R[R.feature_version == "p3-v3"].win_mae.mean()
    keep = m3 <= m2 + 0.005
    save_state(feature_version="p3-v3" if keep else "p2-v2",
               v3_decision={"mean_mae_v2": m2, "mean_mae_v3": m3, "kept_v3": bool(keep),
                            "rule": "keep v3 if mean MAE over the 3 sets <= v2 + 0.005 (development decision)"})
    log.info("v3 re-check:\n%s\nmean MAE v2 %.4f vs v3 %.4f -> using %s", P.round(3).to_string(), m2, m3, fv())


# ============================================================================ 2. gated Huber / ExtraTrees
def b2() -> None:
    announce("b2")
    eng = E.Engine(nj(), phase="3b", inner_k=K())
    cfgs = []
    for chs in (FIXED, C660):
        cfgs += [ecfg(chs, "ExtraTrees"), ecfg(chs, "Huber"), ecfg(chs, "gate:ExtraTrees|Huber", inner_k=K())]
    R = pd.DataFrame(eng.run_many(cfgs, block="b2_gated"))
    R.to_csv(T / "phase3b_gated.csv", index=False)
    log.info("gated:\n%s", R[["channels", "method", "win_mae", "win_rmse", "mae_hr_le90", "mae_hr_90_110",
                              "mae_hr_110_130", "mae_hr_130_150", "mae_hr_gt150"]].round(3).to_string(index=False))


# ============================================================================ helpers for nested runs
def outer_folds(D: pd.DataFrame, scheme: str) -> np.ndarray:
    if scheme == "loso":
        return E.fold_vector(ecfg(FIXED, "x"), D)
    subj = np.array(sorted(D.subject.unique()))
    fold_of = {}
    for f, (_, te) in enumerate(GroupKFold(n_splits=8, shuffle=True, random_state=C.RANDOM_SEED).split(subj, groups=subj)):
        for s_ in subj[te]:
            fold_of[s_] = f
    return D.subject.map(fold_of).to_numpy()


def _register(cfg, D, fold, pred, wall, n_feat, block, extra):
    eng = E.Engine(nj(), phase="3b")
    return eng._register(cfg, D, fold, pred, wall, n_feat, block, extra)


def nml_channels(D: pd.DataFrame, chs: list[str], fold: np.ndarray) -> dict[str, np.ndarray]:
    """No-ML references for a channel set (median fusion, quality-weighted fusion, in-fold best single)."""
    fus = E.fusion_from_channels(D, chs)
    out = {"nml_median": fus["fus__all__median"].to_numpy(), "nml_qweighted": fus["fus__all__qwmean"].to_numpy()}
    cands = [c for ch in chs for c in D.columns if c.startswith(f"{ch}__hr__") and c.endswith("_hr")
             and not c.split("__")[-1].startswith("peak1")]
    y = D.y.to_numpy()
    fb = out["nml_median"]
    filled = {c: np.where(np.isfinite(D[c].to_numpy()), D[c].to_numpy(), fb) for c in cands}
    pred = np.full(len(D), np.nan)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        best = min(filled, key=lambda c: np.nanmean(np.abs(filled[c][tr] - y[tr])))
        pred[te] = filled[best][te]
    out["nml_best_single"] = pred
    return out


# ============================================================================ 4. track B
def b4() -> None:
    announce("b4")
    k, nt = K(), NT()
    D = E.load(fv(), "win10s5")
    fold = outer_folds(D, "loso")
    eng = E.Engine(nj(), phase="3b")
    # no-ML references on the fixed subset
    for m, p in nml_channels(D, FIXED, fold).items():
        c = ecfg(FIXED, m)
        if not eng.done(c):
            _register(c, D, fold, p, 0.0, 0, "b4_trackB", {})
    c0 = ecfg(FIXED, "x")
    X = E.design(c0, D)
    q = qspec_for(X, FIXED) if fv() == "p3-v3" else None
    Xa, y, g = X.to_numpy(float), D.y.to_numpy(float), D.subject.to_numpy()
    meth = lambda m: f"tuned[{nt}x{k}]:{m}"  # noqa: E731
    todo = [m for m in Tu.TUNED_MODELS if not eng.done(ecfg(FIXED, meth(m)))]
    gpu = state().get("catboost_task") == "GPU"
    par_models = [m for m in todo if not (gpu and m == "CatBoost")]
    acc = {m: {"pred": np.full(len(y), np.nan), "wall": 0.0, "left": 32, "extra": []} for m in todo}
    ks = np.unique(fold)
    t0 = time.time()

    def finish(m):
        a = acc[m]
        row = _register(ecfg(FIXED, meth(m)), D, fold, a["pred"], a["wall"], X.shape[1] + (1 if q else 0), "b4_trackB",
                        {"folds": a["extra"]})
        log.info("[b4] %-12s MAE=%.3f RMSE=%.2f (sum fold wall %.0fs, %.0fs elapsed)", m, row["win_mae"], row["win_rmse"],
                 a["wall"], time.time() - t0)

    tasks = (delayed(Tu.tuned_outer_fold)(m, m, Xa, y, g, np.where(fold != kk)[0], np.where(fold == kk)[0], k, nt, q,
                                         C.RANDOM_SEED + int(kk)) for m in par_models for kk in ks)
    import threading
    gpu_err = []

    def gpu_lane():
        try:
            Tu.CATBOOST_TASK = "GPU"
            for kk in ks:
                _, te, p, wall, ex = Tu.tuned_outer_fold("CatBoost", "CatBoost", Xa, y, g, np.where(fold != kk)[0],
                                                         np.where(fold == kk)[0], k, nt, q, C.RANDOM_SEED + int(kk))
                a = acc["CatBoost"]
                a["pred"][te], a["wall"] = p, a["wall"] + wall
                a["extra"].append({"test_subject": int(g[te][0]), "device": "GPU", **ex})
                log.info("[b4] CatBoost(GPU) outer fold %d done (%.0fs elapsed)", kk, time.time() - t0)
        except Exception as e:  # noqa: BLE001
            gpu_err.append(e)

    th = None
    if gpu and "CatBoost" in todo:
        th = threading.Thread(target=gpu_lane, daemon=True)
        th.start()
    done_models = []
    for m, te, p, wall, ex in Parallel(n_jobs=nj(), return_as="generator_unordered", pre_dispatch="2*n_jobs")(tasks):
        a = acc[m]
        a["pred"][te] = p
        a["wall"] += wall
        a["extra"].append({"test_subject": int(g[te][0]), **ex})
        a["left"] -= 1
        if a["left"] == 0:
            finish(m)
            done_models.append(m)
    if th is not None:
        th.join()
        if gpu_err:
            raise gpu_err[0]
        finish("CatBoost")


# ============================================================================ 3. track A (nested headline)
def _nested(block, pool, sel_model, tune_model, n_trials, outer, label_method, require=None) -> dict:
    k = K()
    D = E.load(fv(), "win10s5")
    fold = outer_folds(D, outer)
    subs = subsets(pool, require)
    cfg = ecfg(pool, label_method)
    cfg["scheme"] = outer
    eng = E.Engine(nj(), phase="3b")
    if eng.done(cfg):
        return eng.result(cfg)
    ks = np.unique(fold)
    pred = np.full(len(D), np.nan)
    rows, wall = [], 0.0
    t0 = time.time()
    tasks = (delayed(Tu.nested_outer_fold)(int(kk), D, subs, fv(), sel_model, tune_model, k, n_trials,
                                          np.where(fold != kk)[0], np.where(fold == kk)[0], C.RANDOM_SEED + int(kk))
             for kk in ks)
    for kk, te, p, w, ex in Parallel(n_jobs=nj(), return_as="generator_unordered")(tasks):
        pred[te] = p
        wall += w
        rows.append({"outer_fold": kk, "test_subjects": sorted(map(int, np.unique(D.subject.to_numpy()[te]))), **ex})
        log.info("[%s] outer fold %d done (%d/%d): subset=%s inner=%.3f (%.0fs elapsed)", block, kk, len(rows), len(ks),
                 ex["subset"], ex["tuned_inner_mae"], time.time() - t0)
    F = pd.DataFrame(rows).sort_values("outer_fold")
    F.to_csv(T / f"phase3b_{block}_folds.csv", index=False)
    return _register(cfg, D, fold, pred, wall, int(np.median(F.n_features)), block,
                     {"folds": F.to_dict("records")})


def b3() -> None:
    announce("b3")
    s = state()
    nt = NT()
    r = _nested("b3_nestedA", ECG_FREE_CH, "ExtraTrees", "ExtraTrees", nt, s["outer_A"],
                f"nestedA[63subsets|ET200|optuna{nt}x{K()}]:ExtraTrees")
    log.info("[b3] nested ECG-free headline: MAE=%.3f RMSE=%.2f rec %.3f/%.2f", r["win_mae"], r["win_rmse"],
             r["rec_mae"], r["rec_rmse"])
    if s.get("ecg_reference_outer"):
        r2 = _nested("b3_nestedA_ecg", C.ALL_CHANNELS, "LightGBM", "LightGBM", 20, s["ecg_reference_outer"],
                     f"nestedA[960subsets|LGBM|optuna20x{K()}]:LightGBM", require=lambda x: x.startswith("ecg_"))
        log.info("[b3] nested with-ECG reference: MAE=%.3f RMSE=%.2f", r2["win_mae"], r2["win_rmse"])
    else:
        log.info("[b3] with-ECG nested reference skipped (over budget)")


# ============================================================================ 5. sensitivity win8s4 vs win10s5
def b5() -> None:
    announce("b5")
    k, nt = K(), NT()
    R = E.Engine(nj(), phase="3b").reg.df
    B = R[(R.block == "b4_trackB") & R.method.str.startswith("tuned")].sort_values("win_mae").iloc[0]
    model = B.method.split(":", 1)[1]
    D = E.load(fv(), "win8s4")
    fold = E.folds_of(E.splits(), "loso", D, level="window_win8s4")
    c = ecfg(FIXED, f"tuned[{nt}x{k}]:{model}", unit="win8s4")
    eng = E.Engine(nj(), phase="3b")
    if not eng.done(c):
        X = E.design(c, D)
        q = qspec_for(X, FIXED) if fv() == "p3-v3" else None
        Xa, y, g = X.to_numpy(float), D.y.to_numpy(float), D.subject.to_numpy()
        pred, wall, ex_all = np.full(len(y), np.nan), 0.0, []
        tasks = (delayed(Tu.tuned_outer_fold)(int(kk), model, Xa, y, g, np.where(fold != kk)[0], np.where(fold == kk)[0],
                                             k, nt, q, C.RANDOM_SEED + int(kk)) for kk in np.unique(fold))
        for kk, te, p, w, ex in Parallel(n_jobs=nj(), return_as="generator_unordered")(tasks):
            pred[te] = p
            wall += w
            ex_all.append({"test_subject": int(g[te][0]), **ex})
        _register(c, D, fold, pred, wall, X.shape[1], "b5_sensitivity", {"folds": ex_all})
    save_state(trackB_best_model=model, trackB_best_run=B.run_id, win8_run=E.run_id(c))
    log.info("[b5] win8s4 %s registered", model)


STEPS = {"calib": calib, "estimate": estimate, "b1": b1, "b2": b2, "b4": b4, "b3": b3, "b5": b5}
