"""Time-filtered views of every table: the single place that enforces "no future information".

Every feature, KG edge and Wiki page must be built from an AsOf(s) object. It only hands out rows
dated strictly before the snapshot date s, and it masks labels (rank percentile) of competitions that
had not ended before s.

Data root: env KCR_DATA (default: <repo>/data). Parquet tables live in <root>/parquet.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    return Path(os.environ.get("KCR_DATA", REPO / "data"))


def parquet_dir() -> Path:
    return data_dir() / "parquet"


def questions_dir() -> Path:
    return data_dir() / "questions"


def _dt(s: date | datetime) -> datetime:
    if isinstance(s, datetime):
        return s
    return datetime(s.year, s.month, s.day)


# Columns of Competitions.csv that count the whole competition, including time after s.
# They are dropped at conversion time and defensively here as well.
LEAKY_ITEM_COLS = {
    "TotalTeams", "TotalCompetitors", "TotalSubmissions", "NumScoredSubmissions",
    "Pct", "PrivateLeaderboardRank", "Medal",
}


@dataclass
class AsOf:
    """Views of the processed tables as known on snapshot date s (exclusive)."""

    s: date | datetime
    root: Path | None = None

    def __post_init__(self):
        self.s_dt = _dt(self.s)
        self.root = Path(self.root) if self.root else parquet_dir()
        self._cache: dict[str, pl.DataFrame] = {}

    # -- raw loads (cached per instance) ---------------------------------------------------------
    def _load(self, name: str) -> pl.DataFrame:
        if name not in self._cache:
            self._cache[name] = pl.read_parquet(self.root / f"{name}.parquet")
        return self._cache[name]

    # -- views -----------------------------------------------------------------------------------
    def items(self) -> pl.DataFrame:
        """Item competitions launched before s. Label-like and whole-competition totals removed."""
        df = self._load("items").filter(pl.col("EnabledDate") < self.s_dt)
        return df.drop([c for c in df.columns if c in LEAKY_ITEM_COLS])

    def interactions(self) -> pl.DataFrame:
        """(UserId, TeamId, CompetitionId, FirstSubmitDate) with FirstSubmitDate < s. No labels."""
        df = self._load("interactions").filter(pl.col("FirstSubmitDate") < self.s_dt)
        return df.select("UserId", "TeamId", "CompetitionId", "FirstSubmitDate")

    def finished(self) -> pl.DataFrame:
        """User results (Pct = private rank percentile) for competitions that ENDED before s only."""
        ended = self._load("items").filter(pl.col("DeadlineDate") < self.s_dt).select("Id", "DeadlineDate")
        df = (
            self._load("interactions")
            .filter(pl.col("FirstSubmitDate") < self.s_dt)
            .join(ended, left_on="CompetitionId", right_on="Id", how="inner")
            .select("UserId", "CompetitionId", "FirstSubmitDate", "DeadlineDate", "Pct")
        )
        return df

    def history(self) -> pl.DataFrame:
        """One row per (user, past competition): join date, plus Pct and DeadlineDate only if ended."""
        j = (
            self.interactions()
            .group_by("UserId", "CompetitionId")
            .agg(pl.col("FirstSubmitDate").min())
        )
        f = self.finished().select("UserId", "CompetitionId", "Pct", "DeadlineDate").unique(["UserId", "CompetitionId"])
        return j.join(f, on=["UserId", "CompetitionId"], how="left")

    def popularity(self) -> pl.DataFrame:
        """Teams that joined each competition before s (MostPop signal)."""
        return (
            self.interactions()
            .group_by("CompetitionId")
            .agg(pl.col("TeamId").n_unique().alias("TeamsBefore"))
        )

    def tags(self) -> pl.DataFrame:
        """(CompetitionId, TagName) for competitions launched before s."""
        ids = self.items().select(pl.col("Id").alias("CompetitionId"))
        return self._load("competition_tags").join(ids, on="CompetitionId", how="inner")

    def candidates(self, min_days_left: int = 21) -> pl.DataFrame:
        """Item competitions launched before s with deadline >= s + min_days_left days."""
        from datetime import timedelta
        return self.items().filter(pl.col("DeadlineDate") >= self.s_dt + timedelta(days=min_days_left))

    # -- leakage self-check ----------------------------------------------------------------------
    def max_timestamps(self) -> dict[str, datetime | None]:
        """Newest timestamp in each date column handed out by this view (used by tests/test_leakage.py)."""
        out: dict[str, datetime | None] = {}
        it = self.items()
        out["items.EnabledDate"] = it["EnabledDate"].max() if it.height else None
        ia = self.interactions()
        out["interactions.FirstSubmitDate"] = ia["FirstSubmitDate"].max() if ia.height else None
        fi = self.finished()
        out["finished.FirstSubmitDate"] = fi["FirstSubmitDate"].max() if fi.height else None
        out["finished.DeadlineDate"] = fi["DeadlineDate"].max() if fi.height else None
        return out

    def assert_clean(self) -> None:
        for name, ts in self.max_timestamps().items():
            assert ts is None or ts < self.s_dt, f"LEAK: {name} max {ts} >= snapshot {self.s_dt}"
        leaked = LEAKY_ITEM_COLS & set(self.items().columns)
        assert not leaked, f"LEAK: forbidden columns in items view: {leaked}"
