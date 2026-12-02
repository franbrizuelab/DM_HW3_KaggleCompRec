"""06: feature matrices per question file. Usage: python src/06_features.py p0 [split ...]

p0 = raw metadata (baseline): segment, metric, reward, max team size, days since launch, days to deadline,
     teams joined before s, user's number of past competitions. No links between competitions, no text.
Further sets (p1 KG features, p2 Wiki embeddings) are added as functions here and merged onto p0 by (qid, CompetitionId).
Everything is read through AsOf(s). Output: data/features/{set}_{split}.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import AsOf, data_dir, questions_dir  # noqa: E402

FEAT = data_dir() / "features"
SEGMENT_CODE = {"Featured": 0, "Research": 1, "Playground": 2}


def p0(q: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for s in q["snapshot"].unique().sort():
        a = AsOf(s)
        s_dt = a.s_dt
        items = a.items().select(
            pl.col("Id").alias("CompetitionId"), "HostSegmentTitle", "Metric", "RewardQuantity", "MaxTeamSize", "EnabledDate", "DeadlineDate",
        )
        pop = a.popularity()
        nhist = a.history().group_by("UserId").agg(pl.len().alias("n_past"))
        sub = (
            q.filter(pl.col("snapshot") == s)
            .join(items, on="CompetitionId", how="left")
            .join(pop, on="CompetitionId", how="left")
            .join(nhist, on="UserId", how="left")
            .with_columns(
                pl.col("HostSegmentTitle").replace_strict(SEGMENT_CODE, default=-1).cast(pl.Int8).alias("segment"),
                pl.col("RewardQuantity").fill_null(0).alias("reward"),
                pl.col("MaxTeamSize").fill_null(-1).alias("max_team"),
                ((pl.lit(s_dt) - pl.col("EnabledDate")).dt.total_days()).alias("days_since_launch"),
                ((pl.col("DeadlineDate") - pl.lit(s_dt)).dt.total_days()).alias("days_to_deadline"),
                pl.col("TeamsBefore").fill_null(0).alias("teams_before"),
                pl.col("n_past").fill_null(0).alias("n_past"),
            )
            .select("qid", "UserId", "snapshot", "CompetitionId", "grade", "segment", "Metric", "reward", "max_team",
                    "days_since_launch", "days_to_deadline", "teams_before", "n_past")
        )
        parts.append(sub)
    df = pl.concat(parts)
    # metric as a stable integer code (categorical); codes come from the metric list in the whole item table
    return df


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "p0"
    FEAT.mkdir(parents=True, exist_ok=True)
    for sp in (sys.argv[2:] or ["train", "val"]):
        q = pl.read_parquet(questions_dir() / f"{sp}.parquet")
        df = {"p0": p0}[name](q)
        df.write_parquet(FEAT / f"{name}_{sp}.parquet")
        print(f"[ok] {name} {sp}: {df.height} rows x {df.width} cols")
