"""08d: backtest of the complementary methods against the existing ones, same fixed LightGBM config, 3 seeds, purge on.

Feature sets (all through AsOf; features built by 16_new_features.py):
  P0, P1 (+KG), P2 (+wiki)                         the existing ones, rerun here so every number comes from the same code path
  P0+V   join velocity     P0+K   co-join ItemKNN     P0+M   attribute-transition Markov
  P3     = P0 + V + K      (hybrid)                    P3+M   = P3 + M
  PALL   = P0 + KG + wiki + V + K + M
Standalone scorers (no training): TrendPop (joins in the last 14 / 7 days), ItemKNN (cosine / lift / co-occurrence sum).
Windows: the 9 pre-freeze windows plus the frozen test window as a 10th, reported SEPARATELY (test = post-freeze, exploratory).
"""
from __future__ import annotations

import datetime as dt
import importlib
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metrics import cluster_keys, per_question  # noqa: E402

bt = importlib.import_module("08b_backtest")
PFX = {"kg": "kg_", "wiki": "wiki_", "vel": "vel_", "knn": "knn_", "mkv": "mkv_"}
CFG = {"P0": [], "P1": ["kg"], "P2": ["wiki"], "P0+V": ["vel"], "P0+K": ["knn"], "P0+M": ["mkv"], "P3": ["vel", "knn"], "P3+M": ["vel", "knn", "mkv"], "PALL": ["kg", "wiki", "vel", "knn", "mkv"]}
TEST_WINDOW = (dt.date(2025, 7, 1), dt.date(2025, 12, 1))


def load_ext() -> pl.DataFrame:
    df = bt.load_all(("train", "val", "test"))
    for e in ("vel", "knn", "mkv"):
        x = pl.concat([pl.read_parquet(bt.FEAT / f"{e}_{sp}.parquet") for sp in ("train", "val", "test")])
        df = df.join(x, on=["qid", "CompetitionId"], how="left")
    return df


def feature_list(cols: list[str], cfg: str) -> list[str]:
    base = [c for c in cols if c not in bt.DROP | {"pos_end"} and not c.startswith(tuple(PFX.values()))]
    return base + [c for c in cols if any(c.startswith(PFX[g]) for g in CFG[cfg])]


def run_config(cfg: str, seeds=(0, 1, 2)) -> pl.DataFrame:
    allq = load_ext(); out = []
    for (t0, t1) in list(bt.WINDOWS) + [TEST_WINDOW]:
        te = allq.filter((pl.col("snapshot") >= t0) & (pl.col("snapshot") <= t1))
        pre = allq.filter(pl.col("snapshot") < t0)
        es_snaps = sorted(pre["snapshot"].unique().to_list())[-3:]
        cut = dt.datetime(t0.year, t0.month, t0.day)
        tr = pre.filter(~pl.col("snapshot").is_in(es_snaps) & (pl.col("pos_end") < cut)); es = pre.filter(pl.col("snapshot").is_in(es_snaps) & (pl.col("pos_end") < cut))
        feats = feature_list(te.columns, cfg)
        sc = np.mean([bt.fit_predict(tr, es, te, feats, sd)[0] for sd in seeds], axis=0)
        d = te.select("qid", "CompetitionId", "grade").with_columns(pl.Series("score", sc))
        out.append(per_question(d, 3).select("qid", "ndcg", "hit1").with_columns(pl.lit(f"{t0:%Y-%m}").alias("fold")))
    return pl.concat(out).with_columns(pl.lit(cfg).alias("config"))


def standalone() -> dict[str, pl.DataFrame]:
    """Training-free scorers computed straight from feature columns, evaluated on the same windows."""
    allq = load_ext(); res = {}
    sc = {"TrendPop14": "vel_j14", "TrendPop7": "vel_j7", "ItemKNN_cos": "knn_cos_sum", "ItemKNN_lift": "knn_lift_sum", "ItemKNN_cooc": "knn_cooc_sum"}
    for name, col in sc.items():
        out = []
        for (t0, t1) in list(bt.WINDOWS) + [TEST_WINDOW]:
            te = allq.filter((pl.col("snapshot") >= t0) & (pl.col("snapshot") <= t1))
            d = te.select("qid", "CompetitionId", "grade", pl.col(col).alias("score"))
            out.append(per_question(d, 3).select("qid", "ndcg", "hit1").with_columns(pl.lit(f"{t0:%Y-%m}").alias("fold")))
        res[name] = pl.concat(out).with_columns(pl.lit(name).alias("config"))
    return res


def summarize(res: dict[str, pl.DataFrame], q: pl.DataFrame, refs=("P0", "P1", "P2"), folds=None) -> pl.DataFrame:
    key = cluster_keys(q); rows = []
    sub = {c: (d if folds is None else d.filter(pl.col("fold").is_in(folds))) for c, d in res.items()}

    def diff(a, b):
        m = sub[a].select("qid", pl.col("ndcg").alias("a")).join(sub[b].select("qid", pl.col("ndcg").alias("b")), on="qid").join(key, on="qid").drop_nulls().with_columns((pl.col("a") - pl.col("b")).alias("d"))
        g = m.group_by("cluster").agg(pl.col("d").sum().alias("s"), pl.len().alias("n")); s, n = g["s"].to_numpy(), g["n"].to_numpy()
        bs = s[np.random.default_rng(0).integers(0, len(s), (1000, len(s)))].sum(1) / n[np.random.default_rng(0).integers(0, len(s), (1000, len(s)))].sum(1) if False else None
        idx = np.random.default_rng(0).integers(0, len(s), (1000, len(s))); bs = s[idx].sum(1) / n[idx].sum(1)
        return float(s.sum() / n.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    for c, d in sub.items():
        r = {"config": c, "NDCG@3": float(d["ndcg"].mean()), "HitRate@1": float(d["hit1"].mean()), "questions": d.height}
        for ref in refs:
            if c != ref and ref in sub:
                dd, lo, hi = diff(c, ref); r.update({f"vs{ref}": dd, f"vs{ref}_lo": lo, f"vs{ref}_hi": hi})
        rows.append(r)
    return pl.DataFrame(rows, strict=False).sort("NDCG@3", descending=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    for c in (a.only or CFG):
        run_config(c).write_parquet(f"/tmp/ext_{c.replace('+', '_')}.parquet"); print("done", c, flush=True)
