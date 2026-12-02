"""10: metrics table, bootstrap CIs vs a reference, per-snapshot table.
Usage: python src/10_evaluate.py SPLIT [--k 3] [--ref lambdarank_p0_t] [--snapshots]

Primary CI resamples COMPETITIONS (the item a user joined): users in one snapshot share the same few candidates, so a user-level
bootstrap understates uncertainty. The spec's user-level bootstrap is kept as a secondary column.
oracle_pop (uses labels) is a reference ceiling for non-personalised rankers, not a method.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, questions_dir  # noqa: E402
from metrics import bootstrap_diff_by, cluster_keys, per_question, summarize  # noqa: E402

SCORES = REPO / "results" / "scores"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("--k", type=int, default=3); ap.add_argument("--ref", default=None)
    ap.add_argument("--snapshots", action="store_true"); ap.add_argument("--restrict", default=None, help="evaluate only the questions that this method has scores for (e.g. llm_names)")
    a = ap.parse_args()
    q = pl.read_parquet(questions_dir() / f"{a.split}.parquet")
    if a.restrict:
        q = q.filter(pl.col("qid").is_in(pl.read_parquet(SCORES / f"{a.restrict}_{a.split}.parquet")["qid"].unique()))
    key = cluster_keys(q).join(q.select("qid", "UserId", "snapshot").unique(), on="qid")
    universe = set(q["CompetitionId"].unique().to_list())
    runs = {p.stem.removesuffix(f"_{a.split}"): pl.read_parquet(p) for p in sorted(SCORES.glob(f"*_{a.split}.parquet"))}
    joined = {n: q.join(sc, on=["qid", "CompetitionId"], how="left").with_columns(pl.col("score").fill_null(-1e9)) for n, sc in runs.items()}
    rows = []
    for name, d in joined.items():
        r = {"method": name, **summarize(d, a.k, universe)}
        if a.ref and a.ref in joined and name != a.ref:
            u = bootstrap_diff_by(joined[a.ref], d, key, "UserId", a.k)
            c = bootstrap_diff_by(joined[a.ref], d, key, "cluster", a.k)
            r.update({"ref-this": c["diff"], "CI_comp_lo": c["ci_lo"], "CI_comp_hi": c["ci_hi"], "sig_comp": c["significant"],
                      "CI_user_lo": u["ci_lo"], "CI_user_hi": u["ci_hi"], "sig_user": u["significant"]})
        rows.append(r)
    out = pl.DataFrame(rows, strict=False).sort(f"NDCG@{a.k}")
    out.write_csv(REPO / "results" / f"metrics_{a.split}{'_' + a.restrict if a.restrict else ''}.csv")
    cfg = dict(tbl_cols=-1, tbl_rows=60, float_precision=3, tbl_width_chars=260, fmt_str_lengths=30, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True)
    with pl.Config(**cfg):
        print(out)
        if a.snapshots:
            snap = key.select("qid", "snapshot")
            t = pl.concat([per_question(d, a.k).join(snap, on="qid").group_by("snapshot").agg(pl.col("ndcg").mean().alias(n)) for n, d in joined.items()], how="align").sort("snapshot")
            print(f"\nNDCG@{a.k} per snapshot"); print(t)
            t.write_csv(REPO / "results" / f"per_snapshot_{a.split}.csv")
