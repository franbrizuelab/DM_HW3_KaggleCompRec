"""07: Random, MostPop-at-s, Content-KNN. Writes results/scores/{method}_{split}.parquet = (qid, CompetitionId, score).

Usage: python src/07_baselines.py [split ...]   (default: val)
Everything is read through AsOf(s), one snapshot at a time.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, AsOf, questions_dir  # noqa: E402

SCORES = REPO / "results" / "scores"


def random_scores(q: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return q.select("qid", "CompetitionId").with_columns(pl.Series("score", rng.random(q.height)))


def mostpop_scores(q: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for s in q["snapshot"].unique().sort():
        pop = AsOf(s).popularity()
        sub = q.filter(pl.col("snapshot") == s).select("qid", "CompetitionId")
        parts.append(sub.join(pop, on="CompetitionId", how="left").with_columns(pl.col("TeamsBefore").fill_null(0).cast(pl.Float64).alias("score")).select("qid", "CompetitionId", "score"))
    return pl.concat(parts)


def _item_text(a: AsOf) -> pl.DataFrame:
    """Tags + metric + title per item launched before s (all known at launch)."""
    items = a.items().select(pl.col("Id").alias("CompetitionId"), "Title", "Metric")
    tags = a.tags().group_by("CompetitionId").agg(pl.col("TagName").str.replace_all(" ", "_").alias("tags"))
    df = items.join(tags, on="CompetitionId", how="left")
    return df.with_columns(
        (pl.col("Title").fill_null("") + " metric_" + pl.col("Metric").fill_null("").str.replace_all(" ", "_") + " "
         + pl.col("tags").list.join(" ").fill_null("")).alias("text")
    ).select("CompetitionId", "text")


def contentknn_scores(q: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for s in q["snapshot"].unique().sort():
        a = AsOf(s)
        txt = _item_text(a)
        vec = TfidfVectorizer(token_pattern=r"[A-Za-z0-9_]{2,}", sublinear_tf=True)  # IDF fitted on items launched before s only
        X = vec.fit_transform(txt["text"].to_list()).tocsr()
        idx = {c: i for i, c in enumerate(txt["CompetitionId"].to_list())}
        hist = a.history().group_by("UserId").agg(pl.col("CompetitionId").alias("past"))
        past = dict(zip(hist["UserId"].to_list(), hist["past"].to_list()))
        sub = q.filter(pl.col("snapshot") == s).select("qid", "UserId", "CompetitionId")
        rows_q, rows_c, rows_s = [], [], []
        for (qid, uid), g in sub.group_by(["qid", "UserId"], maintain_order=True):
            ci = [idx[c] for c in g["CompetitionId"].to_list()]
            pi = [idx[c] for c in past.get(uid, []) if c in idx]
            sc = np.asarray((X[ci] @ X[pi].T).max(axis=1).todense()).ravel() if pi else np.zeros(len(ci))
            rows_q += [qid] * len(ci); rows_c += g["CompetitionId"].to_list(); rows_s += sc.tolist()
        parts.append(pl.DataFrame({"qid": rows_q, "CompetitionId": rows_c, "score": rows_s}))
    return pl.concat(parts)


def oracle_pop_scores(q: pl.DataFrame) -> pl.DataFrame:
    """REFERENCE ONLY (uses the labels): rank by the true number of joins per (snapshot, competition). No user information.
    It is the ceiling of any non-personalised ranker; never report it as a method."""
    cnt = q.filter(pl.col("grade") > 0).group_by("snapshot", "CompetitionId").len().rename({"len": "score"})
    return (q.join(cnt, on=["snapshot", "CompetitionId"], how="left")
            .with_columns(pl.col("score").fill_null(0).cast(pl.Float64)).select("qid", "CompetitionId", "score"))


METHODS = {"random": random_scores, "mostpop": mostpop_scores, "contentknn": contentknn_scores, "oracle_pop": oracle_pop_scores}

if __name__ == "__main__":
    splits = sys.argv[1:] or ["val"]
    SCORES.mkdir(parents=True, exist_ok=True)
    for sp in splits:
        q = pl.read_parquet(questions_dir() / f"{sp}.parquet")
        for name, fn in METHODS.items():
            fn(q).write_parquet(SCORES / f"{name}_{sp}.parquet")
            print(f"[ok] {name} {sp}")
