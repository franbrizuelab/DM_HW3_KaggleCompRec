"""Ranking metrics and bootstrap CIs. Input is one row per (qid, CompetitionId) with `score` and `grade`.

Ties in score are broken by CompetitionId so results are deterministic.
Gain = 2^grade - 1 (matches LightGBM's default label_gain).
"""
from __future__ import annotations

import numpy as np
import polars as pl

DISC = lambda k: 1.0 / np.log2(np.arange(2, k + 2))  # noqa: E731  discounts for positions 1..k


def _ranked(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort(["qid", "score", "CompetitionId"], descending=[False, True, False]).with_columns(
        (pl.col("CompetitionId").cum_count().over("qid") + 1).alias("rank")
    )


def per_question(df: pl.DataFrame, k: int = 5) -> pl.DataFrame:
    """Per-question NDCG@k, Recall@k (on joins, grade>=1), reciprocal rank, plus n candidates."""
    r = _ranked(df)
    disc = DISC(max(k, 1))
    rows = []
    for qid, sub in r.group_by("qid", maintain_order=True):
        g = sub["grade"].to_numpy()  # already sorted by rank
        n = len(g)
        kk = min(k, n)
        gain = (2.0 ** g) - 1
        dcg = float((gain[:kk] * disc[:kk]).sum())
        ideal = np.sort(gain)[::-1][:kk]
        idcg = float((ideal * disc[:kk]).sum())
        joined = g >= 1
        nj = int(joined.sum())
        rec = float(joined[:kk].sum()) / nj if nj else np.nan
        first = np.flatnonzero(joined)
        rr = 1.0 / (first[0] + 1) if len(first) else 0.0
        # expected NDCG of a uniformly random order: E[DCG] = mean(gain) * sum of discounts
        rnd = float(gain.mean() * disc[:kk].sum() / idcg) if idcg > 0 else np.nan
        rows.append((qid[0] if isinstance(qid, tuple) else qid, dcg / idcg if idcg > 0 else np.nan, rec, rr, rnd, n, float(g[0] >= 1)))
    return pl.DataFrame(rows, schema=["qid", "ndcg", "recall", "mrr", "ndcg_random", "n_cand", "hit1"], orient="row")


def summarize(df: pl.DataFrame, k: int = 5, all_items: set | None = None) -> dict:
    pq = per_question(df, k)
    out = {
        f"NDCG@{k}": float(pq["ndcg"].mean()),
        f"Recall@{k}": float(pq["recall"].mean()),
        "MRR": float(pq["mrr"].mean()),
        "HitRate@1": float(pq["hit1"].mean()),
        f"NDCG@{k}_random": float(pq["ndcg_random"].mean()),
        "median_candidates": float(pq["n_cand"].median()),
        "n_questions": pq.height,
    }
    top = _ranked(df).filter(pl.col("rank") <= k)
    recd = set(top["CompetitionId"].unique().to_list())
    universe = all_items if all_items is not None else set(df["CompetitionId"].unique().to_list())
    out["Coverage"] = len(recd & universe) / max(len(universe), 1)
    return out


def cluster_keys(q: pl.DataFrame) -> pl.DataFrame:
    """qid -> competition the user actually joined (highest grade; ties -> smallest id). The item-level cluster of a question."""
    return (q.filter(pl.col("grade") > 0).sort(["qid", "grade", "CompetitionId"], descending=[False, True, False])
            .group_by("qid", maintain_order=True).agg(pl.col("CompetitionId").first().alias("cluster")))


def bootstrap_diff_by(df_a: pl.DataFrame, df_b: pl.DataFrame, key: pl.DataFrame, group: str, k: int = 5, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% CI of mean NDCG@k difference (a - b), resampling the clusters in key[group] (UserId, cluster, snapshot, ...)."""
    a = per_question(df_a, k).select("qid", pl.col("ndcg").alias("a"))
    b = per_question(df_b, k).select("qid", pl.col("ndcg").alias("b"))
    m = a.join(b, on="qid").join(key.select("qid", group), on="qid").drop_nulls().with_columns((pl.col("a") - pl.col("b")).alias("d"))
    pu = m.group_by(group).agg(pl.col("d").sum().alias("s"), pl.len().alias("n"))
    s, n = pu["s"].to_numpy(), pu["n"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(s.sum() / n.sum()), "ci_lo": float(lo), "ci_hi": float(hi), "significant": bool(lo > 0 or hi < 0), "n_clusters": len(s)}


def bootstrap_diff(
    df_a: pl.DataFrame, df_b: pl.DataFrame, users: pl.DataFrame, k: int = 5, n_boot: int = 1000, seed: int = 0
) -> dict:
    """95% CI of mean NDCG@k difference (a - b), resampling USERS. `users` maps qid -> UserId."""
    a = per_question(df_a, k).select("qid", pl.col("ndcg").alias("a"))
    b = per_question(df_b, k).select("qid", pl.col("ndcg").alias("b"))
    m = a.join(b, on="qid").join(users, on="qid").drop_nulls()
    m = m.with_columns((pl.col("a") - pl.col("b")).alias("d"))
    pu = m.group_by("UserId").agg(pl.col("d").sum().alias("s"), pl.len().alias("n"))
    s, n = pu["s"].to_numpy(), pu["n"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(s.sum() / n.sum()), "ci_lo": float(lo), "ci_hi": float(hi), "significant": bool(lo > 0 or hi < 0)}
