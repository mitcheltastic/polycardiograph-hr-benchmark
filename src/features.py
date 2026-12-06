"""Per-window, per-channel feature extraction (Phase 2).

LEAKAGE RULES (enforced):
  * `channel_features(seg, channel)` receives ONLY that channel's samples inside the unit
    (a 1-D array). All filtering happens inside the unit with reflect padding; no record context.
  * No ECG R-peaks / labels are read: this module never imports src.rpeaks; the unit table handed
    to workers is asserted to contain only key columns (no labels); ECG features use a generic
    QRS-energy signal + generic peak picking, not the label pipeline.
  * Window boundaries come from Phase 1 (fixed in time); asserted on the regular grid or end-aligned.
  * `leakage_selftest()` perturbs other channels and out-of-window samples and asserts that the
    features of a unit/channel do not change.
Feature names: <channel>__<family>__<feature>, families: hr, quality, stat, ibi. Context: ctx__*.
"""
from __future__ import annotations

import logging
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal as ss
from scipy import stats
from tqdm import tqdm

from . import config as C
from . import io as sio

log = logging.getLogger(__name__)

FS_HR = 100                     # rate of HR-band / pulse signals
HR_LO, HR_HI = C.HR_BAND_HZ     # 0.7-3.5 Hz
NFFT = 16384
WELCH_SEG_S = 8.0
PEAK_DIST_S = 0.28              # max 214 bpm
ACF_LAG_S = (0.28, 1.5)
CONC_HALF_BW = 0.1              # Hz, spectral concentration half-width
ACF_MIN_HEIGHT_V2 = 0.3
VERSIONS = {"v1": "p2-v1", "v2": "p2-v2", "v3": "p3-v3"}   # feature-file suffix -> registry feature version
ENV_BANDS = {"pcg": (25.0, 150.0), "acc_z": (10.0, 40.0)}
# broadband "clean" signal per sensor: (fs, low, high) and relative band-power edges
CLEAN = {"ecg": (250, 0.5, None), "ppg": (100, 0.5, 8.0), "pcg": (1000, 25.0, 400.0), "acc": (250, 1.0, 40.0)}
BANDS = {"ecg": [(0.5, 5), (5, 15), (15, 40), (40, 100)], "ppg": [(0.5, 1.5), (1.5, 3), (3, 8)],
         "pcg": [(25, 50), (50, 100), (100, 200), (200, 400)], "acc": [(1, 5), (5, 15), (15, 40)]}
KEY_COLS = ["unit_id", "record_id", "start_sample", "end_sample"]
_SOS_CACHE: dict = {}


# ============================================================================ padded DSP
def _sos(fs, low, high, order=2):
    key = (fs, low, high, order)
    if key not in _SOS_CACHE:
        if low and high:
            _SOS_CACHE[key] = ss.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
        elif low:
            _SOS_CACHE[key] = ss.butter(order, low, btype="highpass", fs=fs, output="sos")
        else:
            _SOS_CACHE[key] = ss.butter(order, high, btype="lowpass", fs=fs, output="sos")
    return _SOS_CACHE[key]


def pfilt(x, fs, low=None, high=None, order=2, pad_s=2.0):
    """Zero-phase Butterworth with explicit REFLECT padding (unit-local, no outside context)."""
    n = len(x)
    p = min(n - 1, int(pad_s * fs))
    y = ss.sosfiltfilt(_sos(fs, low, high, order), np.pad(x, p, mode="reflect"), padtype=None)
    return y[p:p + n]


def pdown(x, factor):
    """Anti-aliased decimation with reflect padding."""
    if factor == 1:
        return np.asarray(x, float)
    n = len(x)
    p = min(n - 1, 50 * factor)
    p -= p % factor
    y = ss.resample_poly(np.pad(x, p, mode="reflect"), 1, factor)
    q = p // factor
    return y[q:q + int(np.ceil(n / factor))]


def penvelope(x, fs, band, smooth_hz=10.0):
    n = len(x)
    p = min(n - 1, int(1.0 * fs))
    xp = np.pad(x, p, mode="reflect")
    xb = ss.sosfiltfilt(_sos(fs, *band), xp, padtype=None)
    env = np.abs(ss.hilbert(xb))
    env = ss.sosfiltfilt(_sos(fs, None, smooth_hz), env, padtype=None)
    return env[p:p + n]


# ============================================================================ signals per channel
def channel_signals(seg: np.ndarray, channel: str) -> dict[str, np.ndarray]:
    """hrband (0.7-3.5 Hz @100 Hz), broad (for harmonics @100 Hz), pulse (peak picking @100 Hz),
    clean (broadband for statistics, sensor-specific fs)."""
    sensor = C.SENSOR_OF[channel]
    x = np.asarray(seg, float)
    fs_c, lo_c, hi_c = CLEAN[sensor]
    clean = pfilt(pdown(x, C.FS // fs_c), fs_c, lo_c, hi_c) if sensor != "pcg" else pfilt(x, C.FS, lo_c, hi_c)
    if sensor == "ppg":
        x100 = pdown(x, C.FS // FS_HR)
        broad = pfilt(x100, FS_HR, 0.5, 8.0)
        hrband = pfilt(x100, FS_HR, HR_LO, HR_HI)
        pulse = hrband
    elif sensor == "ecg":                         # QRS-enhanced: 5-20 Hz band-pass, squared, smoothed
        x100 = pdown(x, C.FS // FS_HR)
        q = pfilt(x100, FS_HR, 5.0, 20.0) ** 2
        energy = pfilt(q, FS_HR, None, 8.0)
        broad = pfilt(energy, FS_HR, 0.5, None)
        hrband = pfilt(energy, FS_HR, HR_LO, HR_HI)
        pulse = energy
    else:                                         # pcg / acc_z: band-limited Hilbert envelope
        env = pdown(penvelope(x, C.FS, ENV_BANDS[channel]), C.FS // FS_HR)
        broad = pfilt(env, FS_HR, 0.5, None)
        hrband = pfilt(env, FS_HR, HR_LO, HR_HI)
        pulse = hrband
    return {"raw": x, "clean": clean, "fs_clean": fs_c, "broad": broad, "hrband": hrband, "pulse": pulse}


# ============================================================================ feature families
def _psd(x, fs, seg_s=WELCH_SEG_S):
    n = len(x)
    nper = n if n < 2 * seg_s * fs else int(seg_s * fs)
    return ss.welch(x, fs=fs, nperseg=nper, noverlap=nper // 2, nfft=max(NFFT, nper), detrend="constant")


def _band_power(f, P, lo, hi):
    m = (f >= lo) & (f <= hi)
    return float(np.trapezoid(P[m], f[m])) if m.sum() > 1 else 0.0


def hr_family(s: dict, version: str = "v1", sensor: str = "") -> tuple[dict, dict]:
    """v1/v2: one rule for all sensors. v3 (sensor-specific): ACF = v1 first-peak rule for PPG, v2
    highest-peak rule for ECG/PCG/ACC; harmonic = v2 product spectrum for ECG/PCG/ACC, none for PPG."""
    acf_rule = version if version in ("v1", "v2") else ("v1" if sensor == "ppg" else "v2")
    harm_rule = version if version in ("v1", "v2") else (None if sensor == "ppg" else "v2")
    f, P = _psd(s["hrband"], FS_HR)
    band = (f >= HR_LO) & (f <= HR_HI)
    fb, Pb = f[band], P[band]
    tot = _band_power(f, P, HR_LO, HR_HI) + 1e-30
    out, aux = {}, {}
    f0 = fb[np.argmax(Pb)]
    out["welch_hr"] = 60 * f0
    aux["conc"] = _band_power(f, P, f0 - CONC_HALF_BW, f0 + CONC_HALF_BW) / tot
    pk, _ = ss.find_peaks(Pb)
    pk = pk[np.argsort(Pb[pk])[::-1]][:3]
    for k in range(3):
        if k < len(pk):
            fk = fb[pk[k]]
            out[f"peak{k + 1}_hr"] = 60 * fk
            out[f"peak{k + 1}_relpow"] = _band_power(f, P, fk - CONC_HALF_BW, fk + CONC_HALF_BW) / tot
        else:
            out[f"peak{k + 1}_hr"] = np.nan
            out[f"peak{k + 1}_relpow"] = np.nan
    f2, P2 = _psd(s["broad"], FS_HR)
    grid = f2[(f2 >= HR_LO) & (f2 <= HR_HI)]
    if harm_rule == "v1":               # harmonic SUM on the broadband PSD
        hs = sum(np.interp(h * grid, f2, P2) for h in (1, 2, 3))
        out["harmsum_hr"] = 60 * grid[np.argmax(hs)]
    elif harm_rule == "v2":             # v2: harmonic PRODUCT spectrum (log domain), f in 0.7-3.5 Hz
        lp = sum(np.log(np.interp(h * grid, f2, P2) + 1e-30) for h in (1, 2, 3))
        out["harmprod_hr"] = 60 * grid[np.argmax(lp)]
    # autocorrelation of the HR-band signal
    x = s["hrband"] - s["hrband"].mean()
    n = len(x)
    acf = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * n)) ** 2)[:n]
    acf = acf / (acf[0] + 1e-30)
    a, b = int(ACF_LAG_S[0] * FS_HR), min(int(ACF_LAG_S[1] * FS_HR), n - 1)
    seg = acf[a:b + 1]
    if acf_rule == "v1":                # first ACF peak with prominence >= 0.05
        pk, _ = ss.find_peaks(seg, prominence=0.05)
        if len(pk):
            lag = a + pk[0]
            out["acf_hr"] = 60 * FS_HR / lag
            aux["acf_height"] = float(acf[lag])
        else:
            out["acf_hr"] = np.nan
            aux["acf_height"] = np.nan
    else:                               # v2: HIGHEST local ACF peak in range, accepted if height >= 0.3
        pk, _ = ss.find_peaks(seg)
        if len(pk):
            j = pk[np.argmax(seg[pk])]
            aux["acf_height"] = float(seg[j])
            out["acf_hr"] = 60 * FS_HR / (a + j) if seg[j] >= ACF_MIN_HEIGHT_V2 else np.nan
        else:
            out["acf_hr"] = np.nan
            aux["acf_height"] = np.nan
    # peak counting on the pulse signal
    p = s["pulse"]
    pks, _ = ss.find_peaks(p, distance=int(PEAK_DIST_S * FS_HR), prominence=0.3 * np.std(p))
    ibi = np.diff(pks) / FS_HR
    out["peakcount_hr"] = 60 / np.median(ibi) if len(pks) >= 3 else np.nan
    aux["ibi"] = ibi
    aux["n_peaks"] = len(pks)
    return out, aux


def quality_family(s: dict, aux: dict, sensor: str) -> dict:
    c = s["clean"]
    ibi = aux["ibi"]
    out = {"spec_conc": aux["conc"], "acf_height": aux["acf_height"],
           "ibi_cv": float(np.std(ibi) / np.mean(ibi)) if len(ibi) >= 2 else np.nan,
           "skew": float(stats.skew(c)), "kurtosis": float(stats.kurtosis(c)),
           "zcr": float(np.sum(np.diff(np.signbit(c - c.mean())) != 0) / (len(c) / s["fs_clean"]))}
    if sensor == "ppg":
        ac = float(np.percentile(s["broad"], 95) - np.percentile(s["broad"], 5))
        out["ac_amp"] = ac
        out["perfusion_index"] = ac / (abs(float(np.mean(s["raw"]))) + 1e-9)
    return out


def stat_family(s: dict, sensor: str) -> dict:
    c, fs = s["clean"], s["fs_clean"]
    out = {"rms": float(np.sqrt(np.mean(c ** 2))), "std": float(np.std(c)),
           "iqr": float(np.subtract(*np.percentile(c, [75, 25])))}
    f, P = ss.welch(c, fs=fs, nperseg=min(len(c), int(2 * fs)))
    lo, hi = BANDS[sensor][0][0], BANDS[sensor][-1][1]
    m = (f >= lo) & (f <= hi)
    p = P[m] / (P[m].sum() + 1e-30)
    out["spec_entropy"] = float(-(p * np.log(p + 1e-30)).sum() / np.log(len(p)))
    tot = _band_power(f, P, lo, hi) + 1e-30
    for a, b in BANDS[sensor]:
        out[f"bp_{a:g}_{b:g}hz"] = _band_power(f, P, a, b) / tot
    d1, d2 = np.diff(c), np.diff(c, 2)
    v0, v1, v2 = np.var(c), np.var(d1), np.var(d2)
    mob = np.sqrt(v1 / v0) if v0 > 0 else np.nan
    out["hjorth_activity"] = float(v0)
    out["hjorth_mobility"] = float(mob)
    out["hjorth_complexity"] = float(np.sqrt(v2 / v1) / mob) if v1 > 0 and v0 > 0 else np.nan
    return out


def ibi_family(aux: dict) -> dict:
    ibi = aux["ibi"]
    ok = len(ibi) >= 2
    return {"ibi_mean_ms": 1000 * float(np.mean(ibi)) if ok else np.nan,
            "ibi_median_ms": 1000 * float(np.median(ibi)) if ok else np.nan,
            "ibi_std_ms": 1000 * float(np.std(ibi)) if ok else np.nan,
            "ibi_rmssd_ms": 1000 * float(np.sqrt(np.mean(np.diff(ibi) ** 2))) if len(ibi) >= 3 else np.nan,
            "n_peaks": float(aux["n_peaks"])}


def channel_features(seg: np.ndarray, channel: str, version: str = "v1") -> dict[str, float]:
    """All features of ONE channel from ONE unit's samples (1-D array only)."""
    assert isinstance(seg, np.ndarray) and seg.ndim == 1, "channel_features takes a single 1-D segment"
    sensor = C.SENSOR_OF[channel]
    s = channel_signals(seg, channel)
    hr, aux = hr_family(s, version, sensor)
    fam = {"hr": hr, "quality": quality_family(s, aux, sensor), "stat": stat_family(s, sensor), "ibi": ibi_family(aux)}
    return {f"{channel}__{fm}__{k}": v for fm, d in fam.items() for k, v in d.items()}


def unit_features(signals: dict[str, np.ndarray], start: int, end: int, version: str = "v1") -> dict[str, float]:
    row = {}
    for ch in C.ALL_CHANNELS:
        seg = signals[ch][start:end].copy()
        assert len(seg) == end - start
        row.update(channel_features(seg, ch, version))
    return row


# ============================================================================ units & extraction
def build_units() -> dict[str, pd.DataFrame]:
    lengths = pd.read_csv(C.INTERIM / "wfdb_lengths.csv").set_index("record_id")["n_ecg"]
    units = {}
    for name, (w_s, st_s) in C.WINDOW_CONFIGS.items():
        W = pd.read_parquet(C.PROCESSED / f"labels_{name}.parquet")
        step = int(st_s * C.FS)
        n = W["record_id"].map(lengths)
        fixed = (W.start_sample % step == 0) | (W.end_aligned & (W.end_sample == n))
        assert fixed.all(), "window boundaries must be on the fixed grid or end-aligned"
        assert ((W.end_sample - W.start_sample) == int(w_s * C.FS)).all()
        units[name] = W.rename(columns={"window_id": "unit_id"})[KEY_COLS].copy()
    rec = lengths.reset_index().rename(columns={"record_id": "record_id", "n_ecg": "end_sample"})
    rec["unit_id"] = rec["record_id"]
    rec["start_sample"] = 0
    units["recording"] = rec[KEY_COLS].copy()
    for name, U in units.items():                 # leakage guard: key columns only
        assert list(U.columns) == KEY_COLS, (name, U.columns)
    return units


def _record_worker(record_id: str, jobs: list[tuple[str, str, int, int]], version: str = "v1") -> list[dict]:
    assert "src.rpeaks" not in sys.modules, "feature workers must not import the R-peak label pipeline"
    sig, _ = sio.load_record(record_id)
    rows = []
    for cfg, uid, s, e in jobs:
        rows.append({"config": cfg, "unit_id": uid, **unit_features(sig, s, e, version)})
    return rows


def context_block() -> pd.DataFrame:
    d = sio.demographics()
    return pd.DataFrame({"record_id": d["record_id"], "ctx__status_A": (d["status"] == "A").astype(float),
                         "ctx__age": d["age"].astype(float), "ctx__sex_M": (d["gender"] == "M").astype(float),
                         "ctx__bmi": d["bmi"].astype(float)})


def leakage_selftest(record_id: str = "10_18-12-33", start: int = 5000, end: int = 15000, version: str = "v1") -> None:
    sig, _ = sio.load_record(record_id)
    base = unit_features(sig, start, end, version)
    rng = np.random.default_rng(C.RANDOM_SEED)
    for target in ["ppg_bra660", "ecg_II", "acc_z"]:
        pert = {k: v.copy() for k, v in sig.items()}
        for k in pert:                                   # perturb all OTHER channels entirely
            if k != target:
                pert[k] = rng.normal(size=len(pert[k]))
        pert[target][:start] = rng.normal(size=start) * 1e3      # and target outside the window
        pert[target][end:] = rng.normal(size=len(pert[target]) - end) * 1e3
        new = unit_features(pert, start, end, version)
        keys = [k for k in base if k.startswith(target + "__")]
        for k in keys:
            a, b = base[k], new[k]
            assert (np.isnan(a) and np.isnan(b)) or a == b, f"leakage: {k} changed ({a} -> {b})"
    log.info("leakage self-test passed (other channels + out-of-window samples have no effect)")


def extract_all(n_jobs: int = C.N_JOBS, version: str = "v1") -> dict[str, pd.DataFrame]:
    units = build_units()
    jobs_by_rec: dict[str, list] = {}
    for cfg, U in units.items():
        for r in U.itertuples(index=False):
            jobs_by_rec.setdefault(r.record_id, []).append((cfg, r.unit_id, int(r.start_sample), int(r.end_sample)))
    t0 = time.time()
    par = Parallel(n_jobs=n_jobs, return_as="generator_unordered")
    rows = []
    for res in tqdm(par(delayed(_record_worker)(rid, jobs, version) for rid, jobs in jobs_by_rec.items()),
                    total=len(jobs_by_rec), desc="features (records)", file=sys.stdout, mininterval=5):
        rows.extend(res)
    log.info("feature extraction: %d units in %.1fs", len(rows), time.time() - t0)
    F = pd.DataFrame(rows)
    ctx = context_block()
    out = {}
    for cfg, U in units.items():
        T = U.merge(F[F.config == cfg].drop(columns="config"), on="unit_id", how="left", validate="1:1")
        T.insert(2, "subject", T["record_id"].str.split("_").str[0].astype(int))
        T = T.merge(ctx, on="record_id", how="left")
        assert len(T) == len(U)
        out[cfg] = T
    return out


# ============================================================================ dictionary
_DESC = {
    "welch_hr": ("Welch PSD dominant frequency x60 in 0.7-3.5 Hz (HR-band signal)", "bpm"),
    "peak1_hr": ("1st-ranked spectral peak (by power) in 0.7-3.5 Hz", "bpm"),
    "peak2_hr": ("2nd-ranked spectral peak in 0.7-3.5 Hz", "bpm"),
    "peak3_hr": ("3rd-ranked spectral peak in 0.7-3.5 Hz", "bpm"),
    "peak1_relpow": ("power within +-0.1 Hz of peak 1 / 0.7-3.5 Hz band power", "ratio"),
    "peak2_relpow": ("power within +-0.1 Hz of peak 2 / band power", "ratio"),
    "peak3_relpow": ("power within +-0.1 Hz of peak 3 / band power", "ratio"),
    "harmsum_hr": ("v1: argmax of P(f)+P(2f)+P(3f), f in 0.7-3.5 Hz, broadband PSD", "bpm"),
    "harmprod_hr": ("v2: harmonic product spectrum argmax of P(f)P(2f)P(3f), f in 0.7-3.5 Hz, broadband PSD", "bpm"),
    "acf_hr": ("v1: first ACF peak (prominence>=0.05); v2: highest ACF peak with height>=0.3; lag 0.28-1.5 s, HR-band signal", "bpm"),
    "peakcount_hr": ("60 / median inter-peak interval of the pulse signal", "bpm"),
    "spec_conc": ("spectral concentration: power within +-0.1 Hz of Welch peak / band power", "ratio"),
    "acf_height": ("normalised autocorrelation at the acf_hr lag", "unitless"),
    "ibi_cv": ("coefficient of variation of inter-peak intervals", "ratio"),
    "skew": ("skewness of the broadband clean signal", "unitless"),
    "kurtosis": ("excess kurtosis of the broadband clean signal", "unitless"),
    "zcr": ("zero-crossing rate of the mean-removed clean signal", "1/s"),
    "ac_amp": ("PPG AC amplitude: p95-p5 of 0.5-8 Hz signal", "au"),
    "perfusion_index": ("PPG AC/|DC| on the raw window (DC removed at source: unreliable)", "ratio"),
    "rms": ("RMS of clean signal", "sensor unit"), "std": ("standard deviation of clean signal", "sensor unit"),
    "iqr": ("interquartile range of clean signal", "sensor unit"),
    "spec_entropy": ("normalised spectral entropy of clean signal in its sensor band", "unitless"),
    "hjorth_activity": ("Hjorth activity (variance) of clean signal", "sensor unit^2"),
    "hjorth_mobility": ("Hjorth mobility of clean signal", "1/sample"),
    "hjorth_complexity": ("Hjorth complexity of clean signal", "unitless"),
    "ibi_mean_ms": ("mean inter-peak interval (channel's own peaks)", "ms"),
    "ibi_median_ms": ("median inter-peak interval", "ms"), "ibi_std_ms": ("SD of inter-peak intervals", "ms"),
    "ibi_rmssd_ms": ("RMSSD of inter-peak intervals", "ms"), "n_peaks": ("number of detected pulse peaks", "count"),
}
_SIGNAL_NOTE = {"ecg": "QRS-energy (5-20 Hz^2) signal", "ppg": "PPG 0.7-3.5 Hz / 0.5-8 Hz",
                "pcg": "PCG 25-150 Hz Hilbert envelope", "acc": "SCG 10-40 Hz Hilbert envelope"}
_CTX = {"ctx__status_A": ("1 if recorded after running (A), 0 before (B)", "binary"),
        "ctx__age": ("age", "years"), "ctx__sex_M": ("1 if male", "binary"), "ctx__bmi": ("body-mass index", "kg/m^2")}


def feature_dictionary(columns: list[str]) -> pd.DataFrame:
    rows = []
    for c in columns:
        if c.startswith("ctx__"):
            rows.append({"name": c, "channel": "-", "sensor": "context", "family": "ctx",
                         "description": _CTX[c][0], "unit": _CTX[c][1]})
        elif "__" in c:
            ch, fam, feat = c.split("__")
            sensor = C.SENSOR_OF[ch]
            key = "bp" if feat.startswith("bp_") else feat
            desc, unit = _DESC.get(key, ("relative band power " + feat[3:].replace("_", "-"), "ratio"))
            if fam in ("hr", "ibi") or feat in ("spec_conc", "acf_height", "ibi_cv"):
                desc += f" [{_SIGNAL_NOTE[sensor]}]"
            rows.append({"name": c, "channel": ch, "sensor": sensor, "family": fam, "description": desc, "unit": unit})
    return pd.DataFrame(rows)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "__" in c and not c.startswith("ctx__")]


def feature_path(cfg: str, version: str = "v1"):
    return C.FEATURES / (f"features_{cfg}.parquet" if version == "v1" else f"features_{cfg}_{version}.parquet")


def main(version: str = "v1") -> None:
    leakage_selftest(version=version)
    tabs = extract_all(version=version)
    C.FEATURES.mkdir(parents=True, exist_ok=True)
    for cfg, T in tabs.items():
        T.to_parquet(feature_path(cfg, version), index=False)
        log.info("features_%s (%s): %s", cfg, version, T.shape)
    cols = [c for c in tabs["win10s5"].columns if "__" in c]
    D = feature_dictionary(cols)
    D.to_csv(C.ADMIN / ("feature_dictionary.csv" if version == "v1" else f"feature_dictionary_{version}.csv"), index=False)
    log.info("feature dictionary (%s): %d features", version, len(D))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
