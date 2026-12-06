"""Markdown table helpers for phase reports (prints tables built from result CSVs)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("–" if not np.isfinite(v) else format(v, fmt.get(c, ".2f")))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def leaderboard_top(track: str, n: int = 20) -> str:
    L = pd.read_csv(C.TABLES / "phase2_leaderboard.csv")
    T = L[(L.track == track) & (L.scheme == "loso")].sort_values("win_mae").head(n).copy()
    T.insert(0, "#", range(1, len(T) + 1))
    T["ctx"] = T["ctx"].map({True: "✓", False: ""})
    T = T[["#", "combo", "ctx", "method", "win_mae", "win_rmse", "win_r2", "win_ba_bias", "win_ba_loa_low",
           "win_ba_loa_high", "rec_mae", "rec_rmse", "mae_A", "mae_hr_gt150", "frac_err_gt5", "frac_err_gt10"]]
    T.columns = ["#", "Combination", "ctx", "Method", "MAE", "RMSE", "R²", "Bias", "LoA−", "LoA+", "Rec MAE",
                 "Rec RMSE", "MAE A", "MAE >150", "|e|>5", "|e|>10"]
    return md(T, {"|e|>5": ".3f", "|e|>10": ".3f", "R²": ".3f"})


if __name__ == "__main__":
    for t in ["ecg_free", "with_ecg"]:
        print(f"\n### {t}\n")
        print(leaderboard_top(t))
