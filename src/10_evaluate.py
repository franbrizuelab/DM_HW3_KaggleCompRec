"""10: metrics table, bootstrap CIs vs a reference, slices. Usage: python src/10_evaluate.py SPLIT [--k 5] [--ref lambdarank_p0p1]

Reads questions/{split}.parquet and results/scores/*_{split}.parquet. Writes results/metrics_{split}.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, questions_dir  # noqa: E402
from metrics import bootstrap_diff, summarize  # noqa: E402

SCORES = REPO / "results" / "scores"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("--k", type=int, default=5); ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    q = pl.read_parquet(questions_dir() / f"{a.split}.parquet")
    users = q.select("qid", "UserId").unique()
    universe = set(q["CompetitionId"].unique().to_list())
    runs = {p.stem.removesuffix(f"_{a.split}"): pl.read_parquet(p) for p in sorted(SCORES.glob(f"*_{a.split}.parquet"))}
    rows = []
    for name, sc in runs.items():
        d = q.join(sc, on=["qid", "CompetitionId"], how="left").with_columns(pl.col("score").fill_null(-1e9))
        r = {"method": name, **summarize(d, a.k, universe)}
        if a.ref and a.ref in runs and name != a.ref:
            ref = q.join(runs[a.ref], on=["qid", "CompetitionId"], how="left").with_columns(pl.col("score").fill_null(-1e9))
            b = bootstrap_diff(ref, d, users, a.k)
            r.update({f"{a.ref}_minus_this": b["diff"], "ci_lo": b["ci_lo"], "ci_hi": b["ci_hi"], "sig": b["significant"]})
        rows.append(r)
    out = pl.DataFrame(rows, strict=False)
    out.write_csv(REPO / "results" / f"metrics_{a.split}.csv")
    with pl.Config(tbl_cols=-1, tbl_rows=50, float_precision=4, tbl_width_chars=250, fmt_str_lengths=40, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print(out)
