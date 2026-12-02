"""02: segment filter, interactions, grades inputs, §3.2 statistics.

Outputs (parquet dir):
  items.parquet          item competitions (Featured / Research / Playground), finished by download date,
                         with metric, host, reward, tags-free metadata
  interactions.parquet   (UserId, TeamId, CompetitionId, FirstSubmitDate, Pct)  one row per team member
  competition_tags.parquet (CompetitionId, TagName)
Pct = private rank / ranked teams (null if no private rank). It is a LABEL: asof.py masks it before the
competition deadline.
Results: results/stats_3_2.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, data_dir, parquet_dir  # noqa: E402

SEGMENTS = {"featured", "research", "playground"}  # compared case-insensitively; confirm in the data


def main() -> None:
    pq = parquet_dir()
    dl = datetime.fromisoformat((data_dir() / "raw" / "DOWNLOAD_DATE.txt").read_text().strip())

    comps = pl.read_parquet(pq / "Competitions.parquet")
    print("HostSegmentTitle values:\n", comps["HostSegmentTitle"].value_counts().sort("count", descending=True))
    seg = comps["HostSegmentTitle"].str.to_lowercase().str.strip_chars()
    items = comps.filter(seg.is_in(SEGMENTS))
    if items.is_empty():
        raise SystemExit("no competitions match the segment labels; fix SEGMENTS using the printed values above")
    n_seg = items.height
    items = items.filter(pl.col("DeadlineDate") <= dl)  # cleaning rule 2: grades must be final
    items = items.with_columns(pl.col("EvaluationAlgorithmName").fill_null("unknown").alias("Metric"))
    print(f"items: {n_seg} in segments -> {items.height} ended by {dl.date()}")
    items.write_parquet(pq / "items.parquet")
    item_ids = items.select("Id")

    teams = pl.read_parquet(pq / "Teams.parquet").join(item_ids, left_on="CompetitionId", right_on="Id", how="inner")
    # rank percentile denominator = teams that hold a private rank (computed BEFORE dropping non-submitters)
    ranked = (
        teams.filter(pl.col("PrivateLeaderboardRank").is_not_null())
        .group_by("CompetitionId").agg(pl.len().alias("n_ranked"))
    )
    teams = teams.join(ranked, on="CompetitionId", how="left").with_columns(
        (pl.col("PrivateLeaderboardRank") / pl.col("n_ranked")).alias("Pct")
    )
    if "IsBenchmark" in teams.columns:  # Kaggle placeholder teams are not users' choices (deviation noted in README)
        teams = teams.filter(~pl.col("IsBenchmark").fill_null(False))
    # first-submission date comes from Submissions.csv (Teams.ScoreFirstSubmittedDate is empty); inner join = rule 3
    fs = pl.read_parquet(pq / "team_first_submit.parquet").select("TeamId", "FirstSubmitDate")
    teams = teams.join(fs, left_on="Id", right_on="TeamId", how="inner")
    mem = pl.read_parquet(pq / "TeamMemberships.parquet").select("TeamId", "UserId")
    inter = (
        teams.select(pl.col("Id").alias("TeamId"), "CompetitionId", "FirstSubmitDate", "Pct")
        .join(mem, on="TeamId", how="inner")  # cleaning rule 4: every team member gets the interaction
        .select("UserId", "TeamId", "CompetitionId", "FirstSubmitDate", "Pct")
        .unique(["UserId", "TeamId"])
    )
    # cleaning rule 6 (found in the data, not in the spec): Submissions.csv includes LATE submissions to finished
    # competitions (first submit after the deadline, up to years later) and a few pre-launch test submissions.
    # Neither is a user choosing to compete, so keep only first submissions inside [launch, deadline].
    n0 = inter.height
    bounds = items.select(pl.col("Id").alias("CompetitionId"), "EnabledDate", "DeadlineDate")
    inter = (
        inter.join(bounds, on="CompetitionId")
        .filter((pl.col("FirstSubmitDate") >= pl.col("EnabledDate")) & (pl.col("FirstSubmitDate") <= pl.col("DeadlineDate")))
        .drop("EnabledDate", "DeadlineDate")
    )
    print(f"rule 6: dropped {n0 - inter.height} of {n0} user-team interactions outside [launch, deadline] ({1 - inter.height / n0:.1%})")
    inter.write_parquet(pq / "interactions.parquet")

    if (pq / "CompetitionTags.parquet").exists() and (pq / "Tags.parquet").exists():
        ct = (
            pl.read_parquet(pq / "CompetitionTags.parquet")
            .join(pl.read_parquet(pq / "Tags.parquet").select(pl.col("Id").alias("TagId"), pl.col("Name").alias("TagName")), on="TagId")
            .select("CompetitionId", "TagName").unique()
        )
        ct.write_parquet(pq / "competition_tags.parquet")

    # §3.2 statistics (all users with >= 3 joined item competitions, over the whole period)
    per_user = inter.group_by("UserId").agg(pl.col("CompetitionId").n_unique().alias("k"))
    elig = per_user.filter(pl.col("k") >= 3)
    ui = inter.join(elig.select("UserId"), on="UserId").unique(["UserId", "CompetitionId"])
    n_users, n_items, n_int = elig.height, items.height, ui.height
    per_item = ui.group_by("CompetitionId").agg(pl.len().alias("n")).sort("n", descending=True)
    top_n = max(1, int(round(0.05 * n_items)))
    stats = {
        "download_date": dl.date().isoformat(),
        "users_ge3": n_users, "items": n_items, "interactions": n_int,
        "late_or_prelaunch_dropped_share": 1 - inter.height / n0,
        "sparsity": 1 - n_int / max(n_users * n_items, 1),
        "share_of_joins_to_top5pct_items": float(per_item.head(top_n)["n"].sum() / max(n_int, 1)),
        "segment_counts": items["HostSegmentTitle"].value_counts().to_dicts(),
    }
    out = REPO / "results" / "stats_3_2.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
