"""03: monthly snapshots -> candidates -> graded questions. Writes data/questions/{train,val,test}.parquet.

Row = (qid, UserId, snapshot, CompetitionId, grade). Every method reads these files; nobody builds candidates.
Grade: 0 not joined in [s, s+30d); 1 joined, outside top 50% (or no private rank); 2 top 50%; 3 top 10%.
A question is kept only if the user joins >= 1 candidate in the window (task = "which", not "whether").
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, AsOf, parquet_dir, questions_dir  # noqa: E402

SPLITS = {  # inclusive month ranges of snapshot dates
    "train": (date(2019, 1, 1), date(2024, 12, 1)),
    "val": (date(2025, 1, 1), date(2025, 6, 1)),
    "test": (date(2025, 7, 1), date(2025, 12, 1)),
}
MIN_HISTORY = 3
WINDOW_DAYS = 30
MIN_DAYS_LEFT = 21


def month_starts(a: date, b: date):
    y, m = a.year, a.month
    while date(y, m, 1) <= b:
        yield date(y, m, 1)
        m += 1
        if m == 13:
            y, m = y + 1, 1


def grade_from_pct(p: pl.Expr) -> pl.Expr:
    return (
        pl.when(p.is_null()).then(1)
        .when(p <= 0.10).then(3)
        .when(p <= 0.50).then(2)
        .otherwise(1)
    )


def build(splits=SPLITS, min_history=MIN_HISTORY) -> dict[str, pl.DataFrame]:
    pq = parquet_dir()
    labels = pl.read_parquet(pq / "interactions.parquet")  # includes Pct: LABEL, used only for grading positives
    out: dict[str, list[pl.DataFrame]] = {k: [] for k in splits}
    for split, (a, b) in splits.items():
        for s in month_starts(a, b):
            asof = AsOf(s)
            s_dt, e_dt = datetime(s.year, s.month, s.day), datetime(s.year, s.month, s.day) + timedelta(days=WINDOW_DAYS)
            cand = asof.candidates(MIN_DAYS_LEFT).select(pl.col("Id").alias("CompetitionId"))
            if cand.is_empty():
                continue
            hist = asof.history()
            k = hist.group_by("UserId").agg(pl.len().alias("k"))
            elig = k.filter(pl.col("k") >= min_history).select("UserId")
            # positives: eligible users' first submissions inside [s, s+30d) to a candidate they had not joined
            pos = (
                labels.filter((pl.col("FirstSubmitDate") >= s_dt) & (pl.col("FirstSubmitDate") < e_dt))
                .join(cand, on="CompetitionId", how="inner")
                .join(elig, on="UserId", how="inner")
                .join(hist.select("UserId", "CompetitionId").with_columns(pl.lit(True).alias("already")),
                      on=["UserId", "CompetitionId"], how="left")
                .filter(pl.col("already").is_null())
                .group_by("UserId", "CompetitionId").agg(pl.col("Pct").min())  # best of the user's teams
                .with_columns(grade_from_pct(pl.col("Pct")).alias("grade"))
                .select("UserId", "CompetitionId", "grade")
            )
            if pos.is_empty():
                continue
            users = pos.select("UserId").unique()
            joined_before = hist.select("UserId", "CompetitionId").with_columns(pl.lit(True).alias("already"))
            grid = (
                users.join(cand, how="cross")
                .join(joined_before, on=["UserId", "CompetitionId"], how="left")
                .filter(pl.col("already").is_null())
                .drop("already")
                .join(pos, on=["UserId", "CompetitionId"], how="left")
                .with_columns(
                    pl.col("grade").fill_null(0).cast(pl.Int8),
                    pl.lit(s).alias("snapshot"),
                    (pl.col("UserId").cast(pl.Utf8) + "_" + pl.lit(s.isoformat())).alias("qid"),
                )
                .select("qid", "UserId", "snapshot", "CompetitionId", "grade")
            )
            out[split].append(grid)
    return {k: (pl.concat(v) if v else pl.DataFrame()) for k, v in out.items()}


def main() -> None:
    qs = build()
    questions_dir().mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, df in qs.items():
        if df.is_empty():
            print(f"{split}: EMPTY"); continue
        df.write_parquet(questions_dir() / f"{split}.parquet")
        per_q = df.group_by("qid").agg(pl.len().alias("n"), (pl.col("grade") > 0).sum().alias("npos"))
        stats[split] = {
            "questions": per_q.height, "rows": df.height, "users": df["UserId"].n_unique(),
            "median_candidates": float(per_q["n"].median()), "min_candidates": int(per_q["n"].min()),
            "mean_positives": float(per_q["npos"].mean()),
            "grade_counts": {int(r["grade"]): r["len"] for r in df.group_by("grade").len().to_dicts()},
        }
    stats["note"] = "if median_candidates < 10 report @3 and/or widen deadline to 14+ days (spec risk table)"
    (REPO / "results").mkdir(exist_ok=True)
    (REPO / "results" / "question_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
