"""Leakage tests (spec: write before any features).

1. Every timestamp an AsOf(s) view hands out is < s.
2. Poison test: changing/adding rows dated >= s must not change anything AsOf(s) returns.
3. Rank percentiles of competitions that have not ended before s are masked.
Runs on the real processed data if present (set KCR_DATA), else on a small synthetic dataset.
"""
from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from asof import AsOf, LEAKY_ITEM_COLS  # noqa: E402


def _synth(tmp: Path) -> Path:
    d = tmp / "parquet"; d.mkdir(parents=True)
    rng = __import__("random").Random(0)
    comps = []
    for i in range(1, 41):
        launch = datetime(2019, 1, 1) + timedelta(days=30 * i)
        comps.append({"Id": i, "Title": f"C{i}", "HostSegmentTitle": "Featured", "EnabledDate": launch,
                      "DeadlineDate": launch + timedelta(days=rng.randint(40, 90)), "Metric": "AUC",
                      "TotalTeams": 100 + i, "HostName": "h"})
    pl.DataFrame(comps).write_parquet(d / "items.parquet")
    rows = []
    for u in range(1, 31):
        for c in rng.sample(range(1, 41), 10):
            launch = comps[c - 1]["EnabledDate"]
            rows.append({"UserId": u, "TeamId": u * 100 + c, "CompetitionId": c,
                         "FirstSubmitDate": launch + timedelta(days=rng.randint(1, 30)), "Pct": rng.random()})
    pl.DataFrame(rows).write_parquet(d / "interactions.parquet")
    pl.DataFrame({"CompetitionId": [1, 2], "TagName": ["finance", "image"]}).write_parquet(d / "competition_tags.parquet")
    return d


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    import os
    if os.environ.get("KCR_DATA"):
        from asof import parquet_dir
        return parquet_dir()
    return _synth(tmp_path_factory.mktemp("synth"))


SNAPS = [date(2020, 3, 1), date(2021, 7, 1), date(2022, 1, 1)]


@pytest.mark.parametrize("s", SNAPS)
def test_newest_timestamp_before_snapshot(root, s):
    a = AsOf(s, root)
    a.assert_clean()
    assert not (LEAKY_ITEM_COLS & set(a.items().columns))
    assert "Pct" not in a.interactions().columns


@pytest.mark.parametrize("s", SNAPS)
def test_finished_only_for_ended_competitions(root, s):
    f = AsOf(s, root).finished()
    if f.height:
        assert f["DeadlineDate"].max() < datetime(s.year, s.month, s.day)


@pytest.mark.parametrize("s", SNAPS)
def test_poison_future_information_changes_nothing(root, tmp_path, s):
    """Scramble everything not knowable at s; every AsOf(s) view must be identical."""
    import shutil
    s_dt = datetime(s.year, s.month, s.day)
    views = ("items", "interactions", "finished", "popularity", "history", "tags")

    def snap(a):
        out = {}
        for k in views:
            df = getattr(a, k)()
            out[k] = df.sort(df.columns)
        return out

    ref = snap(AsOf(s, root))
    shutil.copytree(root, tmp_path / "p")
    it = pl.read_parquet(tmp_path / "p" / "items.parquet")
    # (a) items launched on/after s: change them and add junk ones
    junk = it.filter(pl.col("EnabledDate") >= s_dt).head(3).with_columns((pl.col("Id") + 1000).alias("Id"))
    it = it.with_columns(pl.when(pl.col("EnabledDate") >= s_dt).then(pl.col("Title") + "_X").otherwise(pl.col("Title")).alias("Title"))
    # (b) whole-competition totals are future info: scramble them everywhere
    for c in LEAKY_ITEM_COLS & set(it.columns):
        it = it.with_columns((pl.col(c) * 7 + 13).alias(c))
    ended_ids = it.filter(pl.col("DeadlineDate") < s_dt)["Id"].to_list()
    pl.concat([it, junk]).write_parquet(tmp_path / "p" / "items.parquet")
    ia = pl.read_parquet(tmp_path / "p" / "interactions.parquet")
    # (c) rank percentile of competitions NOT ended before s, even for joins before s, is a future label
    ia = ia.with_columns(pl.when(pl.col("CompetitionId").is_in(ended_ids)).then(pl.col("Pct")).otherwise(0.999).alias("Pct"))
    # (d) interactions on/after s: add junk users
    fut = ia.filter(pl.col("FirstSubmitDate") >= s_dt).with_columns((pl.col("UserId") + 5000).alias("UserId"))
    pl.concat([ia, fut]).write_parquet(tmp_path / "p" / "interactions.parquet")

    new_view = AsOf(s, tmp_path / "p")
    new_view.assert_clean()
    got = snap(new_view)
    for k in views:
        assert got[k].equals(ref[k]), f"AsOf.{k}() changed when future information was scrambled"
