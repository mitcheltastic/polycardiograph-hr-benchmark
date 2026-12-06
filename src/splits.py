"""Subject-grouped CV splits (LOSO and GroupKFold(5)) for recording- and window-level data.

The subject -> fold assignment is computed ONCE (on recordings) and reused for window-level
data, so all levels share identical subject partitions. Stored: test subjects + test ids per
fold; train = everything else (use `get_fold`).
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from . import config as C

log = logging.getLogger(__name__)


def _level_tables() -> dict[str, pd.DataFrame]:
    rec = pd.read_parquet(C.LABELS_RECORDING)[["record_id", "subject"]].rename(columns={"record_id": "id"})
    out = {"recording": rec}
    for name in C.WINDOW_CONFIGS:
        W = pd.read_parquet(C.PROCESSED / f"labels_{name}.parquet")
        out[f"window_{name}"] = W.loc[W.valid, ["window_id", "subject"]].rename(columns={"window_id": "id"})
    return out


def build() -> dict:
    tables = _level_tables()
    rec = tables["recording"]
    subjects = sorted(rec.subject.unique().tolist())
    schemes = {}
    logo = LeaveOneGroupOut()
    schemes["loso"] = [sorted(rec.subject.iloc[te].unique().tolist()) for _, te in logo.split(rec, groups=rec.subject)]
    gkf = GroupKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_SEED)
    schemes["groupkfold5"] = [sorted(rec.subject.iloc[te].unique().tolist()) for _, te in gkf.split(rec, groups=rec.subject)]
    out = {"seed": C.RANDOM_SEED, "subjects": subjects,
           "note": "train = all ids of the level whose subject is not in test_subjects; window levels use valid windows only",
           "levels": {}}
    for level, T in tables.items():
        out["levels"][level] = {}
        for scheme, folds in schemes.items():
            fl = []
            for k, test_subj in enumerate(folds):
                te = T[T.subject.isin(test_subj)]
                tr = T[~T.subject.isin(test_subj)]
                overlap = set(te.subject) & set(tr.subject)
                assert not overlap, (level, scheme, k, overlap)
                assert len(te) + len(tr) == len(T)
                fl.append({"fold": k, "test_subjects": test_subj,
                           "train_subjects": sorted(tr.subject.unique().tolist()),
                           "n_train": len(tr), "n_test": len(te), "test_ids": te.id.tolist()})
            # every id appears in exactly one test fold
            allte = [i for f in fl for i in f["test_ids"]]
            assert len(allte) == len(set(allte)) == len(T), (level, scheme)
            out["levels"][level][scheme] = fl
    return out


def get_fold(splits: dict, level: str, scheme: str, k: int, ids: pd.Series, subjects: pd.Series):
    """Boolean masks (train, test) for an id/subject table of the given level."""
    f = splits["levels"][level][scheme][k]
    test = subjects.isin(f["test_subjects"]).to_numpy()
    return ~test, test


def load() -> dict:
    return json.loads(C.SPLITS_JSON.read_text())


def main() -> None:
    S = build()
    C.SPLITS_JSON.write_text(json.dumps(S))
    for level, d in S["levels"].items():
        for scheme, fl in d.items():
            nt = [f["n_test"] for f in fl]
            log.info("%s/%s: %d folds, test size %d-%d, zero subject overlap asserted", level, scheme,
                     len(fl), min(nt), max(nt))
    log.info("groupkfold5 subjects per fold: %s", [f["test_subjects"] for f in S["levels"]["recording"]["groupkfold5"]])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
