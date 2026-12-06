"""Read-only inspection of the SensSmartTech repo.

Reads supervisor material (never writes to it). Writes only into
mitchel_hr_research/01_inspection/:
  - auto_sections.md          : generated markdown fragments for the report
  - waveform_inventory.csv    : one row per recording x modality (raw CSV)
  - recording_inventory.csv   : one row per recording (file presence, keys)
Run from anywhere:  python inspect_data.py
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # repo root
OUT_MD = HERE / "auto_sections.md"
lines: list[str] = []


def w(s: str = "") -> None:
    lines.append(s)


def md_table(df: pd.DataFrame, max_colwidth: int = 28, floatfmt: int = 3) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(floatfmt)
    vals = [[str(v)[:max_colwidth] for v in r] for r in df.astype(object).values.tolist()]
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    body = ["| " + " | ".join(r) + " |" for r in vals]
    return "\n".join([head, sep, *body])


def profile(name: str, df: pd.DataFrame, max_cols_show: int = 9) -> None:
    w(f"#### `{name}`")
    w(f"- shape: **{df.shape[0]} x {df.shape[1]}**")
    if df.shape[1] > 40:
        pref = pd.Series([re.split(r"[_ ]", c)[0] for c in df.columns]).value_counts()
        w(f"- {df.shape[1]} columns; prefixes: {dict(pref.head(10))}")
    else:
        w(f"- columns: {', '.join('`'+c+'`' for c in df.columns)}")
    dt = df.dtypes.astype(str).value_counts().to_dict()
    w(f"- dtypes: {dt}")
    miss = df.isna().sum()
    miss = miss[miss > 0]
    w(f"- missing (non-zero): {dict(miss) if len(miss) else 'none'}")
    w(f"- duplicate rows: {int(df.duplicated().sum())}")
    show = df.head(3)
    if show.shape[1] > max_cols_show:
        show = show.iloc[:, :max_cols_show]
        w(f"- first 3 rows (first {max_cols_show} of {df.shape[1]} cols):")
    else:
        w("- first 3 rows:")
    w("")
    w(md_table(show, max_colwidth=22))
    w("")


# ---------------------------------------------------------------- tables
demo_raw = pd.read_csv(ROOT / "Demographics.csv", header=None, dtype=str)
demo = pd.read_csv(ROOT / "Demographics.csv", skiprows=1)
demo = demo.dropna(axis=1, how="all").dropna(axis=0, how="all")
demo.columns = [re.sub(r"\s+", " ", c).strip() for c in demo.columns]
ACT = "Before (B) / after (A) activity"
TGT = "Median heart rate (bpm)"
demo["recording_id"] = demo["ECG"].str.replace("_ecg", "", regex=False)

man = pd.read_csv(ROOT / "senssmarttech_recording_manifest_80_20.csv")
man.columns = [re.sub(r"\s+", " ", c).strip() for c in man.columns]
seg = pd.read_csv(ROOT / "model_split_train_validation_test.csv")
hrs = pd.read_csv(ROOT / "hr_analysis_results/hr_summary_per_record.csv")
hri = pd.read_csv(ROOT / "hr_analysis_results/hr_interval_all_records.csv")
hrp = pd.read_csv(ROOT / "hr_analysis_results/hr_per_peak_all_records.csv")
rep = ROOT / "preprocessed_csv/CD2_preprocessing_report"
bcs = pd.read_csv(rep / "batch_cleaning_summary.csv")
dval = pd.read_csv(rep / "dataset_validation.csv")
fpar = pd.read_csv(rep / "filter_parameters.csv")

w("## AUTO: Tabular profiles")
w(f"`Demographics.csv` raw grid: {demo_raw.shape[0]} lines x {demo_raw.shape[1]} cols "
  f"(row 1 = title, row 2 = header, empty trailing rows/cols). Cleaned below.")
w("")
for n, d in [("Demographics.csv (cleaned)", demo.drop(columns="recording_id")),
             ("senssmarttech_recording_manifest_80_20.csv", man),
             ("model_split_train_validation_test.csv", seg),
             ("hr_analysis_results/hr_summary_per_record.csv", hrs),
             ("hr_analysis_results/hr_interval_all_records.csv", hri),
             ("hr_analysis_results/hr_per_peak_all_records.csv", hrp),
             ("CD2_preprocessing_report/batch_cleaning_summary.csv", bcs),
             ("CD2_preprocessing_report/dataset_validation.csv", dval),
             ("CD2_preprocessing_report/filter_parameters.csv", fpar)]:
    profile(n, d)

# value distributions of categorical helper columns
w("#### Categorical value counts")
cats = {
    "demo gender": demo["Gender"], "demo activity": demo[ACT],
    "manifest split": man["split"], "segments split": seg["split"],
    "segments model_split": seg["model_split"], "segments record_status": seg["record_status"],
    "segments is_meragukan": seg["is_meragukan"], "segments rr_outlier_any": seg["rr_outlier_any"],
    "segments r_dikoreksi_any": seg["r_dikoreksi_any"],
    "hr_summary status": hrs["status"], "hr_summary lead_used": hrs["lead_used"],
    "hr_summary timestamp_diperbaiki": hrs["timestamp_diperbaiki"],
    "batch_cleaning status": bcs["status"], "batch_cleaning modality": bcs["modality"],
    "dataset_validation status": dval["status"],
}
for k, s in cats.items():
    w(f"- {k}: {s.value_counts(dropna=False).to_dict()}")
w("")

# ---------------------------------------------------------------- keys & joins
w("## AUTO: Keys and joins")
ids_demo = set(demo["recording_id"])
ids_man = set(man["recording_id"])
ids_hrs = set(hrs["record"])
ids_seg = set(seg["recording_id"])
w(f"- unique recording ids: demo={len(ids_demo)}, manifest={len(ids_man)}, hr_summary={len(ids_hrs)}, "
  f"segments={len(ids_seg)}")
w(f"- demo vs manifest: missing_in_man={sorted(ids_demo-ids_man)[:5]}, extra_in_man={sorted(ids_man-ids_demo)[:5]}")
w(f"- demo vs hr_summary: missing={sorted(ids_demo-ids_hrs)[:5]}, extra={sorted(ids_hrs-ids_demo)[:5]}")
w(f"- demo vs segments: missing={sorted(ids_demo-ids_seg)}, extra={sorted(ids_seg-ids_demo)[:5]}")
same_order_man = list(demo["recording_id"]) == list(man["recording_id"])
w(f"- manifest same row order as demo: {same_order_man}")
m = demo.merge(man, on="recording_id", suffixes=("", "_man"))
for c in ["Subject number", ACT, TGT, "Gender", "Age (year)", "Height (cm)", "Weight (kg)", "Body-mass index"]:
    a, b = m[c], m[c + "_man"]
    try:
        eq = (a.astype(float).values == b.astype(float).values).mean()
    except (ValueError, TypeError):
        eq = (a.astype(str) == b.astype(str)).mean()
    w(f"  - manifest `{c}` equals demo: {eq*100:.1f}% of rows")
w(f"- manifest file numbers 1..338 contiguous: {sorted(man['File number']) == list(range(1, 339))}")
w(f"- demo file numbers 1..338 contiguous: {sorted(demo['File number'].astype(int)) == list(range(1, 339))}")
# subject id in record id prefix
pref = demo["recording_id"].str.split("_").str[0].astype(int)
w(f"- record-id prefix == Subject number: {(pref == demo['Subject number'].astype(int)).all()}")
w("")

# split leakage
w("### Split integrity")
sub_split = man.groupby("Subject number")["split"].nunique()
w(f"- manifest (80/20): split counts {man['split'].value_counts().to_dict()}; "
  f"subjects in >1 split: {int((sub_split > 1).sum())} / {sub_split.size}")
ms = man.groupby("split")["Subject number"].unique().apply(lambda x: sorted(map(int, x)))
for k, v in ms.items():
    w(f"  - {k} subjects ({len(v)}): {v}")
seg_rec_split = seg.groupby("recording_id")[["split", "model_split"]].nunique().max()
w(f"- segments: max distinct split per recording = {seg_rec_split.to_dict()}")
ss = seg.groupby("model_split")["subject"].unique().apply(lambda x: sorted(map(int, x)))
for k, v in ss.items():
    w(f"  - model_split={k}: {seg[seg.model_split==k].shape[0]} segs, "
      f"{seg[seg.model_split==k].recording_id.nunique()} recs, subjects ({len(v)}): {v}")
sub_ms = seg.groupby("subject")["model_split"].nunique()
w(f"- subjects appearing in >1 model_split: {int((sub_ms > 1).sum())}")
xt = pd.crosstab(seg["split"], seg["model_split"])
w("- crosstab segments split (rows) x model_split (cols):")
w("")
w(md_table(xt.reset_index()))
w("")
segman = seg.drop_duplicates("recording_id").merge(man[["recording_id", "split"]], on="recording_id", suffixes=("_seg", "_man"))
w(f"- segment `split` == manifest `split` per recording: {(segman.split_seg == segman.split_man).mean()*100:.1f}%")
spr = seg.groupby("recording_id").size()
w(f"- segments per recording: min={spr.min()}, median={spr.median()}, max={spr.max()}, total={len(seg)}")
w(f"- segment duration_s: min={seg.duration_s.min():.3f}, median={seg.duration_s.median():.3f}, max={seg.duration_s.max():.3f}")
for c in ["ECG_samples", "PCG_samples", "PPG_samples"]:
    w(f"- {c}: min={seg[c].min()}, median={seg[c].median()}, max={seg[c].max()}")
w("")

# ---------------------------------------------------------------- target stats
w("## AUTO: Target stats (`Median heart rate (bpm)`, recording level)")
y = demo[TGT].astype(float)
rows = []
for lab, mask in [("all", slice(None)), ("B (before)", demo[ACT] == "B"), ("A (after)", demo[ACT] == "A")]:
    s = y[mask]
    rows.append([lab, s.size, s.mean(), s.std(), s.min(), s.median(), s.max()])
w(md_table(pd.DataFrame(rows, columns=["group", "n", "mean", "std", "min", "median", "max"]), floatfmt=1))
w("")
rps = demo.groupby("Subject number").size()
w(f"- unique subjects: {demo['Subject number'].nunique()} (ids: {sorted(map(int, demo['Subject number'].unique()))})")
w(f"- recordings per subject: min={rps.min()}, median={rps.median()}, max={rps.max()}")
ba = demo.groupby("Subject number")[ACT].value_counts().unstack(fill_value=0)
w(f"- B per subject: min={ba['B'].min()}, max={ba['B'].max()}; A per subject: min={ba['A'].min()}, max={ba['A'].max()}")
w(f"- subjects with no B: {list(ba.index[ba['B']==0])}; with no A: {list(ba.index[ba['A']==0])}")
psub = demo.groupby("Subject number")[TGT].agg(["count", "min", "max"]).astype(float)
w(f"- within-subject HR range (max-min): median={float((psub['max']-psub['min']).median()):.1f} bpm")
w(f"- segment target_hr_mean_bpm: n={len(seg)}, mean={seg.target_hr_mean_bpm.mean():.1f}, "
  f"std={seg.target_hr_mean_bpm.std():.1f}, min={seg.target_hr_mean_bpm.min():.1f}, max={seg.target_hr_mean_bpm.max():.1f}, "
  f"NaN={int(seg.target_hr_mean_bpm.isna().sum())}")
# demographics constant per subject?
const = demo.groupby("Subject number")[["Gender", "Age (year)", "Height (cm)", "Weight (kg)", "Body-mass index"]].nunique().max()
w(f"- demographic cols constant within subject (max nunique per subject): {const.to_dict()}")
bmi_calc = demo["Weight (kg)"].astype(float) / (demo["Height (cm)"].astype(float) / 100) ** 2
w(f"- BMI recomputed vs stored: max abs diff = {float((bmi_calc - demo['Body-mass index'].astype(float)).abs().max()):.3f}")
w("")

# hr_summary vs official target
hm = demo[["recording_id", TGT]].merge(hrs, left_on="recording_id", right_on="record")
d = hm["hr_median"] - hm[TGT]
w("### Prior ECG-derived HR (hr_summary) vs official median HR")
w(f"- hr_median vs target: r={np.corrcoef(hm['hr_median'], hm[TGT])[0,1]:.4f}, MAE={d.abs().mean():.2f} bpm, "
  f"max|diff|={d.abs().max():.1f} bpm, |diff|>5 bpm: {int((d.abs()>5).sum())} recs")
big = hm.loc[d.abs().sort_values(ascending=False).index[:5], ["recording_id", TGT, "hr_median", "status", "lead_used", "n_rr_janggal", "n_r_dikoreksi"]]
w("")
w(md_table(big, floatfmt=1))
w("")
segrec = seg.groupby("recording_id")["target_hr_mean_bpm"].mean().rename("seg_mean")
sm = demo.set_index("recording_id")[[TGT]].join(segrec)
w(f"- mean(segment target) vs official median HR: r={sm.corr().iloc[0,1]:.4f}, MAE={(sm.seg_mean-sm[TGT]).abs().mean():.2f} bpm")
w("")

# ---------------------------------------------------------------- correlations
w("## AUTO: Correlation with target (recording level, descriptive)")
X = pd.DataFrame(index=demo.index)
X["age"] = demo["Age (year)"].astype(float)
X["height"] = demo["Height (cm)"].astype(float)
X["weight"] = demo["Weight (kg)"].astype(float)
X["bmi"] = demo["Body-mass index"].astype(float)
X["gender_M"] = (demo["Gender"] == "M").astype(float)
X["activity_A"] = (demo[ACT] == "A").astype(float)
tm = pd.to_timedelta(demo["Recording time (hh:mm:ss)"]).dt.total_seconds()
X["rec_time_of_day_s"] = tm
# order within subject (recording index) – recovery dynamics proxy
X["rec_index_in_subject"] = demo.groupby("Subject number").cumcount().astype(float)
X["recording_id"] = demo["recording_id"]
num_hrs = hrs.select_dtypes("number").drop(columns=["subject"])
num_hrs = num_hrs.add_prefix("hrsum__")
num_hrs["recording_id"] = hrs["record"]
F = X.merge(num_hrs, on="recording_id", how="left").drop(columns="recording_id")
yv = y.values
res = []
for c in F.columns:
    v = F[c].astype(float)
    ok = v.notna()
    if v[ok].nunique() < 2:
        continue
    pr = np.corrcoef(v[ok], yv[ok])[0, 1]
    sr = pd.Series(v[ok].values).rank().corr(pd.Series(yv[ok]).rank())
    res.append([c, "ECG-derived (prior HR pipeline)" if c.startswith("hrsum__") else "demographic/meta", pr, sr])
C = pd.DataFrame(res, columns=["feature", "source", "pearson_r", "spearman_rho"])
C["abs_p"] = C.pearson_r.abs(); C["abs_s"] = C.spearman_rho.abs()
w("### Top 15 by |Pearson|")
w(md_table(C.sort_values("abs_p", ascending=False).head(15)[["feature", "source", "pearson_r", "spearman_rho"]]))
w("")
w("### Top 15 by |Spearman|")
w(md_table(C.sort_values("abs_s", ascending=False).head(15)[["feature", "source", "spearman_rho", "pearson_r"]]))
w("")
w("### Non-ECG-derived columns only")
w(md_table(C[C.source == "demographic/meta"].sort_values("abs_s", ascending=False)[["feature", "pearson_r", "spearman_rho"]]))
w("")
leak = C[(C.abs_p > 0.98) | (C.abs_s > 0.98)]
w(f"- **Leakage (|r|>0.98)**: {list(leak.feature)}")
w("")

# segment-level leakage
sc = seg[["target_hr_mean_bpm", "duration_s", "ECG_samples", "PCG_samples", "PPG_samples", "start_time_s"]].corr(method="spearman")["target_hr_mean_bpm"]
w(f"- segment-level Spearman with target_hr_mean_bpm: {sc.drop('target_hr_mean_bpm').round(3).to_dict()}")
w("")

# ---------------------------------------------------------------- waveforms
w("## AUTO: Raw waveform inventory")
mods = ["ecg", "ppg", "pcg", "acc"]
inv = []
for rid in demo["recording_id"]:
    for mo in mods:
        p = ROOT / "CSV" / f"{rid}_{mo}.csv"
        row = {"recording_id": rid, "modality": mo, "csv_exists": p.exists()}
        if p.exists():
            df = pd.read_csv(p)
            t = df["t"].to_numpy(float)
            dt = np.diff(t)
            row.update(n_rows=len(df), n_cols=df.shape[1] - 1, cols="|".join(df.columns[1:]),
                       t0_ms=t[0], t1_ms=t[-1], dur_s=(t[-1] - t[0]) / 1000,
                       dt_median_ms=float(np.median(dt)), dt_max_ms=float(dt.max()),
                       dt_min_ms=float(dt.min()), fs_hz=1000 / float(np.median(dt)),
                       fs_eff_hz=(len(t) - 1) / ((t[-1] - t[0]) / 1000),
                       n_nan=int(df.isna().sum().sum()),
                       n_gaps=int((dt > 3 * np.median(dt)).sum()),
                       nonmono=int((dt <= 0).sum()),
                       flat_channels=int((df.iloc[:, 1:].std() == 0).sum()))
        ph = ROOT / "WFDB" / f"{rid}_{mo}.hea"
        row["wfdb_exists"] = ph.exists() and (ROOT / "WFDB" / f"{rid}_{mo}.dat").exists()
        if ph.exists():
            first = ph.read_text().splitlines()[0].split()
            row.update(wfdb_nsig=int(first[1]), wfdb_fs=float(first[2]), wfdb_nsamp=int(first[3]))
        if mo != "acc":
            pp = ROOT / "preprocessed_csv" / f"{rid}_{mo}_cleaned.csv"
            row["pre_exists"] = pp.exists()
            if pp.exists():
                dp = pd.read_csv(pp, usecols=["t"])
                row["pre_rows_match"] = len(dp) == row.get("n_rows")
                row["pre_t_match"] = bool(np.allclose(dp["t"].to_numpy(float), t)) if len(dp) == row.get("n_rows") else False
        inv.append(row)
INV = pd.DataFrame(inv)
INV.to_csv(HERE / "waveform_inventory.csv", index=False)

agg = INV.groupby("modality").agg(
    files=("csv_exists", "sum"), cols=("cols", lambda s: s.mode().iat[0]),
    fs_median=("fs_hz", "median"), fs_eff_min=("fs_eff_hz", "min"), fs_eff_max=("fs_eff_hz", "max"),
    rows_min=("n_rows", "min"), rows_max=("n_rows", "max"),
    dur_min=("dur_s", "min"), dur_med=("dur_s", "median"), dur_max=("dur_s", "max"),
    nan_files=("n_nan", lambda s: int((s > 0).sum())), gap_files=("n_gaps", lambda s: int((s > 0).sum())),
    nonmono_files=("nonmono", lambda s: int((s > 0).sum())), flat_ch=("flat_channels", "sum"),
    wfdb=("wfdb_exists", "sum"), wfdb_fs=("wfdb_fs", lambda s: sorted(s.unique().tolist())),
    wfdb_nsamp_min=("wfdb_nsamp", "min"), wfdb_nsamp_max=("wfdb_nsamp", "max")).reset_index()
w(md_table(agg, max_colwidth=50, floatfmt=2))
w("")
pre = INV[INV.modality != "acc"]
w(f"- preprocessed files present: {int(pre.pre_exists.sum())}/{len(pre)}; rows match raw: "
  f"{int(pre.pre_rows_match.fillna(False).sum())}; time axis identical: {int(pre.pre_t_match.fillna(False).sum())}; "
  f"ACC has no preprocessed version")
rec_ok = INV.groupby("recording_id").agg(csv_all=("csv_exists", "all"), wfdb_all=("wfdb_exists", "all"))
w(f"- recordings with all 4 CSV modalities: {int(rec_ok.csv_all.sum())}/{len(rec_ok)}; all 4 WFDB: {int(rec_ok.wfdb_all.sum())}/{len(rec_ok)}")
gaps = INV[INV.n_gaps > 0].sort_values("dt_max_ms", ascending=False).head(8)
if len(gaps):
    w("- largest time gaps (dt > 3x median):")
    w("")
    w(md_table(gaps[["recording_id", "modality", "n_gaps", "dt_median_ms", "dt_max_ms", "dur_s"]], floatfmt=2))
    w("")
short = INV[INV.dur_s < 29].sort_values("dur_s").head(10)
w(f"- files with duration < 29 s: {len(INV[INV.dur_s < 29])}")
if len(short):
    w("")
    w(md_table(short[["recording_id", "modality", "dur_s", "n_rows"]], floatfmt=2))
    w("")
# start-time offset between sensors (sync)
t0 = INV.pivot(index="recording_id", columns="modality", values="t0_ms")
w(f"- sensor start time t0 (ms) median per modality: {t0.median().round(1).to_dict()}; max t0: {t0.max().round(1).to_dict()}")
rec = demo[["File number", "Subject number", "recording_id", ACT, TGT]].merge(rec_ok.reset_index(), on="recording_id")
rec.to_csv(HERE / "recording_inventory.csv", index=False)

# ---------------------------------------------------------------- checksums
w("")
w("## AUTO: SHA256SUMS verification")
sums = {}
for ln in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
    if ln.strip():
        h, f = ln.split(maxsplit=1)
        sums[f.strip().lstrip("*")] = h
bad, missing, okc = [], [], 0
for f, h in sums.items():
    p = ROOT / f
    if not p.exists():
        missing.append(f); continue
    if hashlib.sha256(p.read_bytes()).hexdigest() != h:
        bad.append(f)
    else:
        okc += 1
w(f"- entries: {len(sums)}; OK: {okc}; mismatched: {len(bad)} {bad[:10]}; missing locally: {len(missing)} {missing[:10]}")
listed = set(sums)
extra = [str(p.relative_to(ROOT)).replace("\\", "/") for p in list((ROOT / "CSV").glob("*")) + list((ROOT / "WFDB").glob("*"))]
extra = [e for e in extra if e not in listed]
w(f"- files in CSV/ + WFDB/ not in SHA256SUMS: {len(extra)} {extra[:20]}")

OUT_MD.write_text("\n".join(lines), encoding="utf-8")
print(f"wrote {OUT_MD} ({len(lines)} lines)")
