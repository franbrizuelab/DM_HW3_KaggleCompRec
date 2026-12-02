"""08c: KG feature-group ablations on the rolling backtest. Core logic; run in parallel on Modal with modal_runner/ablate.py, or locally with --local.

Configs (each = the 9-window backtest of 08b, 1 seed, same fixed LightGBM settings, purge on):
  P0, P2 (wiki), P1_full (all KG), P1P2 (KG + wiki)
  P1_minus_<g>   KG without feature group g       (what does g contribute to the full KG?)
  P0_plus_<g>    raw metadata + only group g      (what does g add on its own?)
Groups: dtype, mfam, metric, host, segment (kg_* of the candidate's data type / metric family / metric / organisation / segment),
        tags (user->past competition->tag->candidate paths), team (teammates), user (skill and activity), rband.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metrics import per_question  # noqa: E402

bt = importlib.import_module("08b_backtest")

GROUPS = {
    "dtype": lambda c: c.startswith(("kg_n_dtype", "kg_meanpct_dtype", "kg_bestpct_dtype", "kg_top50_dtype")) or c == "kg_dtype",
    "mfam": lambda c: c.startswith(("kg_n_mfam", "kg_meanpct_mfam", "kg_bestpct_mfam", "kg_top50_mfam")) or c == "kg_mfam",
    "metric": lambda c: c.startswith(("kg_n_metric", "kg_meanpct_metric", "kg_bestpct_metric", "kg_top50_metric")),
    "host": lambda c: c.startswith(("kg_n_org", "kg_meanpct_org", "kg_bestpct_org", "kg_top50_org")),
    "segment": lambda c: c.startswith(("kg_n_segment", "kg_meanpct_segment", "kg_bestpct_segment", "kg_top50_segment")),
    "tags": lambda c: c in ("kg_tag_paths", "kg_tags_seen", "kg_cand_tags"),
    "team": lambda c: c in ("kg_n_teammates", "kg_mates_joined_cand"),
    "user": lambda c: c.startswith("kg_u_"),
    "rband": lambda c: c == "kg_rband",
}


def feature_list(cols: list[str], cfg: str) -> list[str]:
    base = [c for c in cols if c not in bt.DROP | {"pos_end"} and not c.startswith(("kg_", "wiki_"))]
    kg = [c for c in cols if c.startswith("kg_")]
    wiki = [c for c in cols if c.startswith("wiki_")]
    if cfg == "P0":
        return base
    if cfg == "P2":
        return base + wiki
    if cfg == "P1_full":
        return base + kg
    if cfg == "P1P2":
        return base + kg + wiki
    kind, g = cfg.split("_", 1)[0], cfg.rsplit("_", 1)[1]
    ing = [c for c in kg if GROUPS[g](c)]
    if cfg.startswith("P1_minus_"):
        return base + [c for c in kg if c not in ing]
    if cfg.startswith("P0_plus_"):
        return base + ing
    raise ValueError(cfg)


def all_configs() -> list[str]:
    return ["P0", "P2", "P1_full", "P1P2"] + [f"P1_minus_{g}" for g in GROUPS] + [f"P0_plus_{g}" for g in GROUPS]


def run_config(cfg: str, seed: int = 0) -> pl.DataFrame:
    """Backtest one feature set over all windows -> per-question NDCG@3 (qid, ndcg, fold)."""
    import datetime as dt

    allq = bt.load_all()
    out = []
    for (t0, t1) in bt.WINDOWS:
        te = allq.filter((pl.col("snapshot") >= t0) & (pl.col("snapshot") <= t1))
        pre = allq.filter(pl.col("snapshot") < t0)
        es_snaps = sorted(pre["snapshot"].unique().to_list())[-3:]
        tr, es = pre.filter(~pl.col("snapshot").is_in(es_snaps)), pre.filter(pl.col("snapshot").is_in(es_snaps))
        cut = dt.datetime(t0.year, t0.month, t0.day)
        tr, es = tr.filter(pl.col("pos_end") < cut), es.filter(pl.col("pos_end") < cut)
        feats = feature_list(te.columns, cfg)
        sc, _ = bt.fit_predict(tr, es, te, feats, seed)
        d = te.select("qid", "CompetitionId", "grade").with_columns(pl.Series("score", sc))
        out.append(per_question(d, 3).select("qid", "ndcg", "hit1").with_columns(pl.lit(f"{t0:%Y-%m}").alias("fold")))
    return pl.concat(out).with_columns(pl.lit(cfg).alias("config"))


def summarize(res: dict[str, pl.DataFrame], q: pl.DataFrame) -> pl.DataFrame:
    """Pooled NDCG@3 per config + competition-clustered 95% CI vs P0 and vs P1_full."""
    from metrics import cluster_keys

    key = cluster_keys(q)
    rows = []
    def diff(a: str, b: str):
        da, db = res[a], res[b]
        m = da.select("qid", pl.col("ndcg").alias("a")).join(db.select("qid", pl.col("ndcg").alias("b")), on="qid").join(key, on="qid").drop_nulls()
        m = m.with_columns((pl.col("a") - pl.col("b")).alias("d"))
        g = m.group_by("cluster").agg(pl.col("d").sum().alias("s"), pl.len().alias("n"))
        s, n = g["s"].to_numpy(), g["n"].to_numpy()
        idx = np.random.default_rng(0).integers(0, len(s), (1000, len(s)))
        bs = s[idx].sum(1) / n[idx].sum(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return float(s.sum() / n.sum()), float(lo), float(hi)
    for c, d in res.items():
        r = {"config": c, "NDCG@3": float(d["ndcg"].mean()), "HitRate@1": float(d["hit1"].mean())}
        for ref, tag in (("P0", "vsP0"), ("P1_full", "vsP1")):
            if c != ref and ref in res:
                dd, lo, hi = diff(c, ref)
                r.update({f"{tag}": dd, f"{tag}_lo": lo, f"{tag}_hi": hi})
        rows.append(r)
    return pl.DataFrame(rows, strict=False).sort("NDCG@3", descending=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--local", action="store_true"); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    if not a.local:
        raise SystemExit("run in parallel with: modal run modal_runner/ablate.py   (or pass --local)")
    res = {c: run_config(c) for c in (a.only or all_configs())}
    q = pl.concat([pl.read_parquet(bt.data_dir() / "questions" / f"{s}.parquet") for s in ("train", "val")])
    print(summarize(res, q))
