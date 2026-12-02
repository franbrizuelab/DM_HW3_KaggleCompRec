"""01: Meta Kaggle CSV -> Parquet. Reads only the needed columns, parses dates, checks the schema.

Usage: python src/01_convert.py [--download-date YYYY-MM-DD]
Leaky whole-competition totals are NOT carried over (see asof.LEAKY_ITEM_COLS).
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import data_dir, parquet_dir  # noqa: E402

# file -> (required columns, optional columns, date columns)
SPEC = {
    "Competitions": (
        ["Id", "Title", "HostSegmentTitle", "EnabledDate", "DeadlineDate", "EvaluationAlgorithmName"],
        ["Slug", "Subtitle", "HostName", "OrganizationId", "EvaluationAlgorithmAbbreviation",
         "MaxTeamSize", "RewardType", "RewardQuantity", "CompetitionTypeId", "Overview", "DatasetDescription",
         "EvaluationAlgorithmIsMax"],
        ["EnabledDate", "DeadlineDate"],
    ),
    "Teams": (
        ["Id", "CompetitionId", "PrivateLeaderboardRank"],
        ["IsBenchmark", "TeamLeaderId", "LastSubmissionDate"],  # ScoreFirstSubmittedDate is 100% empty in the 2026-12 dump
        ["LastSubmissionDate"],
    ),
    "TeamMemberships": (["TeamId", "UserId"], ["Id", "RequestDate"], []),
    "CompetitionTags": (["CompetitionId", "TagId"], [], []),
    "Tags": (["Id", "Name"], ["Slug", "FullPath", "Description"], []),
    "Users": (["Id"], ["RegisterDate"], ["RegisterDate"]),
}
DATE_FORMATS = ["%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%m/%d/%Y", "%Y-%m-%d"]


def parse_date(col: str, sample: list[str | None]) -> pl.Expr:
    """Coalesce several formats (a column may mix date and date+time); fail if < 99% of non-empty sample parses."""
    vals = [v for v in sample if v][:1000]
    exprs = [pl.col(col).str.to_datetime(f, strict=False) for f in DATE_FORMATS]
    if vals:
        parsed = pl.DataFrame({col: vals}).select(pl.coalesce(exprs).alias("d"))["d"].drop_nulls().len()
        if parsed / len(vals) < 0.99:
            raise SystemExit(f"cannot parse dates in {col}: {parsed}/{len(vals)} parsed; sample {vals[:3]}")
    return pl.coalesce(exprs)


def convert(name: str) -> None:
    req, opt, dates = SPEC[name]
    src = data_dir() / "raw" / f"{name}.csv"
    if not src.exists():
        print(f"[skip] {src} not found")
        return
    cols_in_file = pl.scan_csv(src, infer_schema_length=0).collect_schema().names()
    missing = [c for c in req if c not in cols_in_file]
    if missing:
        raise SystemExit(f"{name}.csv is missing REQUIRED columns {missing}. Columns present: {cols_in_file}")
    keep = req + [c for c in opt if c in cols_in_file]
    dropped_opt = [c for c in opt if c not in cols_in_file]
    lf = pl.scan_csv(src, infer_schema_length=0).select(keep)  # all strings: no type-guessing surprises
    exprs = []
    for d in dates:
        if d in keep:
            sample = lf.select(d).filter(pl.col(d).is_not_null() & (pl.col(d) != "")).head(2000).collect()[d].to_list()
            exprs.append(parse_date(d, sample).alias(d))
    for c in keep:
        if c.endswith("Id") or c == "Id" or c in ("PrivateLeaderboardRank", "MaxTeamSize"):
            exprs.append(pl.col(c).cast(pl.Int64, strict=False))
    if "RewardQuantity" in keep:
        exprs.append(pl.col("RewardQuantity").cast(pl.Float64, strict=False))
    if "IsBenchmark" in keep:
        exprs.append(pl.col("IsBenchmark").str.to_lowercase().is_in(["true", "1"]).alias("IsBenchmark"))
    out = parquet_dir() / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    lf.with_columns(exprs).sink_parquet(out)
    print(f"[ok] {name}: kept {keep}" + (f"; absent optional {dropped_opt}" if dropped_opt else ""))


def convert_first_submit() -> None:
    """Submissions.csv (multi-GB) -> team_first_submit.parquet: earliest SubmissionDate and count per TeamId. Streaming."""
    src = data_dir() / "raw" / "Submissions.csv"
    if not src.exists():
        print("[skip] Submissions.csv not found"); return
    cols = pl.scan_csv(src, infer_schema_length=0).collect_schema().names()
    for need in ("TeamId", "SubmissionDate"):
        if need not in cols:
            raise SystemExit(f"Submissions.csv lacks {need}; columns: {cols}")
    lf = pl.scan_csv(src, infer_schema_length=0).select("TeamId", "SubmissionDate").filter(pl.col("SubmissionDate") != "")
    exprs = [pl.col("SubmissionDate").str.to_datetime(f, strict=False) for f in DATE_FORMATS]
    out = parquet_dir() / "team_first_submit.parquet"
    (lf.with_columns(pl.col("TeamId").cast(pl.Int64, strict=False), pl.coalesce(exprs).alias("SubmissionDate"))
       .filter(pl.col("TeamId").is_not_null() & pl.col("SubmissionDate").is_not_null())
       .group_by("TeamId").agg(pl.col("SubmissionDate").min().alias("FirstSubmitDate"), pl.len().alias("NSubmissions"))
       .sink_parquet(out))
    d = pl.read_parquet(out)
    print(f"[ok] team_first_submit: {d.height} teams, {d['FirstSubmitDate'].min()} .. {d['FirstSubmitDate'].max()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-date", default=None, help="freeze date; default = existing raw/DOWNLOAD_DATE.txt or today")
    a = ap.parse_args()
    raw = data_dir() / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    f = raw / "DOWNLOAD_DATE.txt"
    if a.download_date:
        f.write_text(a.download_date)
    elif not f.exists():
        f.write_text(date.today().isoformat())
    print("download date:", f.read_text().strip())
    for n in SPEC:
        convert(n)
    convert_first_submit()
