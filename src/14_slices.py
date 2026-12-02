"""14: slices (spec 7.2) on the frozen test window (protocol A) and on the pooled 10-window backtest.
A question belongs to a slice by its JOINED candidate (highest grade) or by the user:
  hist_3_5 / hist_gt10   user had 3-5 / more than 10 past competitions before the snapshot
  novel_dtype            the joined candidate's data type is one the user has never tried (data type known)
  playground / featured_research   segment of the joined candidate
  novel_host             the joined candidate's host (organisation) is one the user has never entered (host known)
For each slice: NDCG@3 of MostPop / P0 / P1 / P2 and P1-P0, P2-P0 with 95% CI resampling competitions. Output results/slices.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, data_dir, parquet_dir  # noqa: E402
from metrics import bootstrap_diff_by, cluster_keys, per_question  # noqa: E402

FEAT = data_dir() / "features"
SC = REPO / "results" / "scores"
BT = REPO / "results" / "backtest"


def slice_table() -> pl.DataFrame:
    rows = []
    for sp in ("train", "val", "test"):
        p0 = pl.read_parquet(FEAT / f"p0_{sp}.parquet").select("qid", "CompetitionId", "grade", "segment", "n_past")
        kg = pl.read_parquet(FEAT / f"kg_{sp}.parquet").select("qid", "CompetitionId", "kg_n_dtype", "kg_dtype", "kg_n_org")
        rows.append(p0.join(kg, on=["qid", "CompetitionId"]))
    f = pl.concat(rows)
    org = pl.read_parquet(parquet_dir() / "items.parquet").select(pl.col("Id").alias("CompetitionId"), pl.col("OrganizationId").is_not_null().alias("has_host"))
    pos = (f.filter(pl.col("grade") > 0).join(org, on="CompetitionId", how="left").sort(["qid", "grade"], descending=[False, True]).group_by("qid", maintain_order=True).first())
    user = f.group_by("qid").agg(pl.col("n_past").first())
    pos = pos.drop("n_past").join(user, on="qid")
    return pos.with_columns(
        (pl.col("n_past").is_between(3, 5)).alias("hist_3_5"), (pl.col("n_past") > 10).alias("hist_gt10"),
        ((pl.col("kg_n_dtype") == 0) & (pl.col("kg_dtype") != 7)).alias("novel_dtype"),   # 7 = "unknown" in 04_kg.DTYPES
        (pl.col("segment") == 2).alias("playground"), (pl.col("segment") != 2).alias("featured_research"),
        ((pl.col("kg_n_org") == 0) & pl.col("has_host")).alias("novel_host"),
    ).select("qid", "hist_3_5", "hist_gt10", "novel_dtype", "playground", "featured_research", "novel_host")


def evaluate(name: str, runs: dict[str, pl.DataFrame], q: pl.DataFrame, sl: pl.DataFrame) -> list[dict]:
    key = cluster_keys(q)
    out = []
    for s in ("hist_3_5", "hist_gt10", "novel_dtype", "playground", "featured_research", "novel_host"):
        ids = sl.join(q.select("qid").unique(), on="qid").filter(pl.col(s))["qid"]  # only questions of THIS protocol
        r = {"protocol": name, "slice": s, "questions": int(ids.n_unique())}
        sub = {m: d.filter(pl.col("qid").is_in(ids.implode())) for m, d in runs.items()}
        for m, d in sub.items():
            r[m] = float(per_question(d, 3)["ndcg"].mean())
        r["clusters"] = int(key.filter(pl.col("qid").is_in(ids.implode()))["cluster"].n_unique())
        for m in ("P1", "P2"):
            b = bootstrap_diff_by(sub[m], sub["P0"], key, "cluster", 3)
            r[f"{m}-P0"], r[f"{m}-P0_lo"], r[f"{m}-P0_hi"] = b["diff"], b["ci_lo"], b["ci_hi"]
        out.append(r)
    return out


if __name__ == "__main__":
    sl = slice_table()
    rows = []
    # A: frozen test window
    q = pl.read_parquet(data_dir() / "questions" / "test.parquet")
    names = {"MostPop": "mostpop", "P0": "lambdarank_p0_final", "P1": "lambdarank_p1_final", "P2": "lambdarank_p2_final"}
    runs = {m: q.select("qid", "CompetitionId", "grade").join(pl.read_parquet(SC / f"{f}_test.parquet"), on=["qid", "CompetitionId"]) for m, f in names.items()}
    rows += evaluate("test window (frozen)", runs, q, sl)
    # B: pooled backtest, 10 windows
    allsc = pl.concat([pl.read_parquet(f) for t in ("_s3", "_s3t") for f in sorted(BT.glob(f"scores_*{t}.parquet"))])
    bn = {"MostPop": "mostpop", "P0": "lambdarank_p0", "P1": "lambdarank_p1", "P2": "lambdarank_p2"}
    runs = {m: allsc.filter(pl.col("method") == f).select("qid", "CompetitionId", "grade", "score") for m, f in bn.items()}
    rows += evaluate("backtest, 10 windows", runs, runs["P0"].select("qid", "CompetitionId", "grade"), sl)
    T = pl.DataFrame(rows)
    T.write_csv(REPO / "results" / "slices.csv")
    with pl.Config(tbl_cols=-1, tbl_rows=30, float_precision=3, tbl_width_chars=230, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print(T.select("protocol", "slice", "questions", "clusters", "MostPop", "P0", "P1", "P2", "P1-P0", "P1-P0_lo", "P1-P0_hi", "P2-P0", "P2-P0_lo", "P2-P0_hi"))
