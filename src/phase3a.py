"""Phase 3a orchestration: runtime guard, feature v2, new approaches, channel-level search,
family ablation, other settings. Every block prints its runtime estimate first."""
from __future__ import annotations

import itertools
import json
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from . import engine as E
from . import features as Fx
from .experiments import LEADERBOARD

log = logging.getLogger(__name__)

T = C.TABLES
STATE = T / "phase3a_state.json"
GUARD_H = 2.5
ECG_FREE_CH = C.PPG_CHANNELS + ["acc_z", "pcg"]
PPG_ACC = E.sensor_combo_channels("PPG+ACC")
PPG_ACC_PCG = E.sensor_combo_channels("PPG+ACC+PCG")
SCREEN_MODELS_FREE = ["ExtraTrees", "LightGBM", "Huber"]
APPROACHES = ["ExtraTrees", "LightGBM", "Huber", "Ridge", "resid:ExtraTrees", "resid:LightGBM", "resid:Huber",
              "ens:ExtraTrees+Huber", "stack:ExtraTrees+LightGBM+Huber+Ridge"]


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(**kw) -> dict:
    s = state()
    s.update(kw)
    STATE.write_text(json.dumps(s, indent=2))
    return s


def n_jobs() -> int:
    return state().get("n_jobs", C.N_JOBS)


def fv() -> str:
    return state().get("feature_version", "p2-v2")


def cfg(channels, method, v=None, scheme="loso", ctx=False, families="all", unit="win10s5") -> dict:
    return E.norm_cfg({"v": v or fv(), "cfg": unit, "channels": list(channels), "families": families,
                       "ctx": ctx, "method": method, "scheme": scheme})


def subsets(items):
    return [list(c) for k in range(1, len(items) + 1) for c in itertools.combinations(items, k)]


# ============================================================================ step 0: runtime guard
def bench() -> None:
    D = E.load("p2-v1", "win10s5")
    c = cfg(PPG_ACC, "ExtraTrees", v="p2-v1")
    X = E.design(c, D).to_numpy(float)
    y, g = D.y.to_numpy(float), D.subject.to_numpy()
    fold = E.fold_vector(c, D)
    rows = []
    for nj in (6, 8, 12):
        t0 = time.time()
        res = Parallel(n_jobs=nj)(delayed(E.fold_task)("b", "ExtraTrees", X, y, g, np.where(fold != k)[0],
                                                      np.where(fold == k)[0], None) for k in np.unique(fold))
        wall = time.time() - t0
        rows.append({"n_jobs": nj, "wall_s": wall, "mean_fold_s": float(np.mean([r[3] for r in res]))})
        log.info("bench ExtraTrees LOSO PPG+ACC n_jobs=%d: %.1fs (mean fold %.1fs)", nj, wall, rows[-1]["mean_fold_s"])
    B = pd.DataFrame(rows)
    B.to_csv(T / "phase3a_njobs_benchmark.csv", index=False)
    best = int(B.loc[B.wall_s.idxmin(), "n_jobs"])
    # calibrate per-fit cost (wall seconds under load) for the Phase 3a models with the chosen n_jobs
    eng = E.Engine(n_jobs=best)
    cal = {}
    n_tr = len(D) * 31 / 32
    for m in ["ExtraTrees", "LightGBM", "Huber", "Ridge"]:
        r = eng.run_many([cfg(PPG_ACC, m, v="p2-v1")], block="b0_calibration")[0]
        cal[m] = r["cpu_s"] / 32 / (r["n_features"] * n_tr)
        log.info("calibration %-10s fold wall %.2fs -> a=%.3g ; MAE %.3f", m, r["cpu_s"] / 32, cal[m], r["win_mae"])
    p2 = pd.read_csv(LEADERBOARD)
    ref = p2[(p2.combo == "PPG+ACC") & (p2.method == "ExtraTrees") & (~p2.ctx)].iloc[0]
    et = eng.result(cfg(PPG_ACC, "ExtraTrees", v="p2-v1"))
    log.info("engine reproduces Phase 2 ExtraTrees PPG+ACC: %.6f vs %.6f", et["win_mae"], ref.win_mae)
    save_state(n_jobs=best, cost_a=cal, engine_repro_diff=float(et["win_mae"] - ref.win_mae))


def _nfeat(c) -> int:
    return E.design(c, E.load("p2-v1", c["cfg"]).head(3)).shape[1]


def plan() -> dict[str, list[dict]]:
    """Configs per block (v2 assumed for cost purposes; the cost model is version-independent)."""
    p = {}
    p["b1_v2_recheck"] = [cfg(PPG_ACC, "ExtraTrees", v="p2-v1"), cfg(PPG_ACC, "ExtraTrees", ctx=True),
                          cfg(PPG_ACC, "ExtraTrees"), cfg(PPG_ACC_PCG, "ExtraTrees")]
    p["b2_approaches"] = [cfg(ch, m) for ch in (PPG_ACC, PPG_ACC_PCG) for m in APPROACHES]
    free = [cfg(s, m, scheme="groupkfold5") for s in subsets(ECG_FREE_CH) for m in SCREEN_MODELS_FREE]
    withe = [cfg(s, "LightGBM", scheme="groupkfold5") for s in subsets(C.ALL_CHANNELS)
             if any(x.startswith("ecg_") for x in s)]
    p["b3_screen"] = free + withe
    p["b3_confirm"] = [cfg(PPG_ACC, "ExtraTrees")] * 10 + [cfg(C.ALL_CHANNELS, "LightGBM")] * 5   # proxies
    fam = subsets(E.FAMILIES)
    p["b4_family"] = [cfg(PPG_ACC, "ExtraTrees", families=f) for f in fam] * 2
    p["b5_settings"] = [cfg(PPG_ACC, "ExtraTrees", unit="win8s4")] * 5 + [cfg(PPG_ACC, "ExtraTrees", unit="recording")] * 5
    return p


def estimate_configs(cfgs: list[dict], eng_jobs: int) -> float:
    cm = E.CostModel(state()["cost_a"], eng_jobs)
    rows = {"win10s5": 1690, "win8s4": 2365, "recording": 338}
    tot = 0.0
    cache = {}
    for c in cfgs:
        key = (tuple(c["channels"]), str(c["families"]), c["ctx"], c["cfg"])
        if key not in cache:
            cache[key] = _nfeat(c)
        nf, n = cache[key], rows[c["cfg"]]
        if c["scheme"] == "loso":
            tot += cm.run_cpu(c["method"], nf, n, 31, 32, 31 / 32)
        else:
            tot += cm.run_cpu(c["method"], nf, n, 25.6, 5, 0.8)
    return cm.wall_h(tot)


def estimate() -> None:
    nj = n_jobs()
    P = plan()
    rows = [{"block": b, "n_runs": len(v), "est_h": estimate_configs(v, nj)} for b, v in P.items()]
    rows.insert(0, {"block": "v2 feature extraction", "n_runs": 1, "est_h": 60 / 3600})
    Est = pd.DataFrame(rows)
    total = Est.est_h.sum()
    Est.to_csv(T / "phase3a_runtime_estimate.csv", index=False)
    log.info("Phase 3a runtime estimate (n_jobs=%d):\n%s\nTOTAL %.2f h (guard %.1f h)", nj,
             Est.round(3).to_string(index=False), total, GUARD_H)
    save_state(estimate_total_h=float(total))
    if total > GUARD_H:
        raise SystemExit(f"STOP: Phase 3a projected at {total:.2f} h > {GUARD_H} h. See phase3a_runtime_estimate.csv")


def announce(block: str, cfgs: list[dict]) -> None:
    eng_jobs = n_jobs()
    todo = [c for c in cfgs if not E.Engine(eng_jobs).done(c)]
    log.info("=== %s: %d configs (%d to run), estimated %.1f min ===", block, len(cfgs), len(todo),
             60 * estimate_configs(todo, eng_jobs) if todo else 0.0)


# ============================================================================ step 1: feature v2
def b1() -> None:
    if not Fx.feature_path("win10s5", "v2").exists():
        Fx.main(version="v2")
    rows = []
    for unit in ["win10s5", "recording"]:
        D1, D2 = E.load("p2-v1", unit), E.load("p2-v2", unit)
        assert (D1.unit_id.to_numpy() == D2.unit_id.to_numpy()).all()
        for ch in C.ALL_CHANNELS:
            for name, c1, c2 in [("acf", f"{ch}__hr__acf_hr", f"{ch}__hr__acf_hr"),
                                 ("harmonic", f"{ch}__hr__harmsum_hr", f"{ch}__hr__harmprod_hr")]:
                e1, e2 = (D1[c1] - D1.y).abs(), (D2[c2] - D2.y).abs()
                rows.append({"unit": unit, "channel": ch, "candidate": name, "v1_mae": e1.mean(), "v2_mae": e2.mean(),
                             "v1_coverage": D1[c1].notna().mean(), "v2_coverage": D2[c2].notna().mean()})
    V = pd.DataFrame(rows)
    V["delta"] = V.v2_mae - V.v1_mae
    V.to_csv(T / "phase3a_v1_vs_v2_candidates.csv", index=False)
    log.info("v1 vs v2 candidates (win10s5):\n%s", V[V.unit == "win10s5"].round(3).to_string(index=False))
    eng = E.Engine(n_jobs())
    tops = [(PPG_ACC, False), (PPG_ACC, True), (PPG_ACC_PCG, False)]
    cfgs = [cfg(ch, "ExtraTrees", v=v, ctx=ctx) for ch, ctx in tops for v in ("p2-v1", "p2-v2")]
    announce("b1_v2_recheck", cfgs)
    R = pd.DataFrame(eng.run_many(cfgs, block="b1_v2_recheck"))
    R["config"] = R.channels.map(lambda s: "PPG+ACC+PCG" if "pcg" in s else "PPG+ACC") + np.where(R.ctx, " +ctx", "")
    Cmp = R.pivot_table(index="config", columns="feature_version", values=["win_mae", "win_rmse", "mae_hr_le90"])
    Cmp.to_csv(T / "phase3a_v2_recheck.csv")
    m1 = R[R.feature_version == "p2-v1"].win_mae.mean()
    m2 = R[R.feature_version == "p2-v2"].win_mae.mean()
    keep = m2 <= m1 + 0.005
    save_state(feature_version="p2-v2" if keep else "p2-v1", v2_decision={"mean_mae_v1": m1, "mean_mae_v2": m2,
               "rule": "keep v2 if mean MAE over the 3 configs <= v1 + 0.005", "kept_v2": bool(keep)})
    log.info("v2 re-check:\n%s\nmean MAE v1 %.4f vs v2 %.4f -> using %s", Cmp.round(3).to_string(), m1, m2, fv())


# ============================================================================ step 2: approaches
def b2() -> None:
    cfgs = [cfg(ch, m) for ch in (PPG_ACC, PPG_ACC_PCG) for m in APPROACHES]
    announce("b2_approaches", cfgs)
    R = pd.DataFrame(E.Engine(n_jobs()).run_many(cfgs, block="b2_approaches"))
    R.to_csv(T / "phase3a_approaches.csv", index=False)
    log.info("approaches:\n%s", R[["channels", "method", "win_mae", "win_rmse", "mae_hr_le90", "mae_hr_gt150",
                                   "rec_mae", "rec_rmse"]].round(3).to_string(index=False))


# ============================================================================ step 3: channel-level search
def b3() -> None:
    eng = E.Engine(n_jobs())
    free = [cfg(s, m, scheme="groupkfold5") for s in subsets(ECG_FREE_CH) for m in SCREEN_MODELS_FREE]
    withe = [cfg(s, "LightGBM", scheme="groupkfold5") for s in subsets(C.ALL_CHANNELS)
             if any(x.startswith("ecg_") for x in s)]
    assert len(free) == 63 * 3 and len(withe) == 960
    announce("b3_screen", free + withe)
    S = pd.DataFrame(eng.run_many(free + withe, block="b3_screen", progress_every=50))
    topf = S[S.track == "ecg_free"].sort_values("win_mae").head(10)
    topw = S[S.track == "with_ecg"].sort_values("win_mae").head(5)
    conf = [cfg(r.channels.split("+"), r.method) for r in pd.concat([topf, topw]).itertuples()]
    announce("b3_confirm", conf)
    Cf = pd.DataFrame(eng.run_many(conf, block="b3_confirm"))
    L = pd.concat([S, Cf], ignore_index=True)
    L.to_csv(T / "phase3a_channel_leaderboard.csv", index=False)
    # marginal contribution (screening results)
    mrows = []
    for trk, chans, models in [("ecg_free", ECG_FREE_CH, SCREEN_MODELS_FREE + ["mean_of_models"]),
                               ("with_ecg", C.ALL_CHANNELS, ["LightGBM"])]:
        St = S[S.track == trk]
        for m in models:
            Sm = St if m == "mean_of_models" else St[St.method == m]
            if m == "mean_of_models":
                Sm = Sm.groupby("channels", as_index=False).win_mae.mean()
            for ch in chans:
                has = Sm.channels.str.split("+").map(lambda l, ch=ch: ch in l)
                mrows.append({"track": trk, "model": m, "channel": ch, "mae_with": Sm[has].win_mae.mean(),
                              "mae_without": Sm[~has].win_mae.mean(), "n_with": int(has.sum()),
                              "n_without": int((~has).sum())})
    M = pd.DataFrame(mrows)
    M["delta_with_minus_without"] = M.mae_with - M.mae_without
    M.to_csv(T / "phase3a_channel_marginal.csv", index=False)
    best = Cf[Cf.track == "ecg_free"].sort_values("win_mae").iloc[0]
    save_state(best_free_channels=best.channels, best_free_method=best.method)
    log.info("confirm (LOSO):\n%s", Cf[["track", "channels", "method", "win_mae", "win_rmse"]].round(3).to_string(index=False))
    log.info("marginal:\n%s", M[M.model.isin(["mean_of_models", "LightGBM"])].round(3).to_string(index=False))


# ============================================================================ step 4: family ablation
def b4() -> None:
    best = state()["best_free_channels"].split("+")
    sets = [best] if sorted(best) == sorted(PPG_ACC) else [best, PPG_ACC]
    cfgs = [cfg(ch, "ExtraTrees", families=f) for ch in sets for f in subsets(E.FAMILIES)]
    announce("b4_family", cfgs)
    R = pd.DataFrame(E.Engine(n_jobs()).run_many(cfgs, block="b4_family"))
    R.to_csv(T / "phase3a_family_ablation.csv", index=False)
    log.info("family ablation:\n%s", R[["channels", "families", "n_features", "win_mae", "win_rmse"]].round(3)
             .sort_values(["channels", "win_mae"]).to_string(index=False))


# ============================================================================ unified candidate table
def unified_loso_free() -> pd.DataFrame:
    """All LOSO win10s5 ECG-free runs (Phase 2 + engine), de-duplicated, with a config dict each."""
    eng = E.Engine(n_jobs())
    R = eng.reg.df
    rows = []
    p2 = pd.read_csv(LEADERBOARD)
    for r in p2[(p2.track == "ecg_free") & (p2.scheme == "loso") & (p2.kind != "dummy")].itertuples():
        c = None if r.kind == "no_ml" else cfg(E.sensor_combo_channels(r.combo), r.method, v="p2-v1", ctx=bool(r.ctx))
        rows.append({"label": f"P2 {r.combo} · {r.method}{' +ctx' if r.ctx else ''}", "source": "phase2",
                     "run_id": r.run_id, "cfg": c, "win_mae": r.win_mae, "win_rmse": r.win_rmse, "kind": r.kind,
                     "ident": json.dumps(c, sort_keys=True) if c else r.run_id})
    G = R[(R.get("phase") == "3a") & (R.scheme == "loso") & (R.unit_cfg == "win10s5") & (R.track == "ecg_free")]
    for r in G.itertuples():
        c = cfg(r.channels.split("+"), r.method, v=r.feature_version, ctx=bool(r.ctx),
                families="all" if r.families == "all" else r.families.split("+"))
        fam = "" if r.families == "all" else f" [{r.families}]"
        rows.append({"label": f"{r.feature_version[-2:]} {r.channels} · {r.method}{' +ctx' if r.ctx else ''}{fam}",
                     "source": "phase3a", "run_id": r.run_id, "cfg": c, "win_mae": r.win_mae, "win_rmse": r.win_rmse,
                     "kind": "model", "ident": json.dumps(c, sort_keys=True)})
    U = pd.DataFrame(rows).sort_values("win_mae").drop_duplicates("ident", keep="first").reset_index(drop=True)
    return U


# ============================================================================ step 5: other settings
def b5() -> None:
    U = unified_loso_free()
    top = U[U.kind == "model"].head(5)
    cfgs = [dict(c, cfg=unit) for c in top.cfg for unit in ("win8s4", "recording")]
    cfgs = [E.norm_cfg(c) for c in cfgs]
    announce("b5_settings", cfgs)
    R = pd.DataFrame(E.Engine(n_jobs()).run_many(cfgs, block="b5_settings"))
    R.to_csv(T / "phase3a_other_settings.csv", index=False)
    save_state(top5_free=top.label.tolist())
    log.info("other settings:\n%s", R[["unit_cfg", "channels", "method", "feature_version", "win_mae", "win_rmse",
                                      "rec_mae", "rec_rmse"]].round(3).to_string(index=False))


STEPS = {"bench": bench, "estimate": estimate, "b1": b1, "b2": b2, "b3": b3, "b4": b4, "b5": b5}
