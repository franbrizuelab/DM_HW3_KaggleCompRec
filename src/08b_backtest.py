"""08b: rolling-origin backtest. Usage: python src/08b_backtest.py [--seeds 0 1 2] [--no-purge] [--sets p0 p1 p2]

Why: validation/test have only 21/27 distinct competitions, so one split cannot separate methods. Here the test window moves:
half-year windows 2021H1 ... 2025H1 (the spec's Jul-Dec 2025 test window is NOT touched). 9 folds, ~150 distinct competitions.

Per fold with window start T:
  * train = questions with snapshot < T, last 3 snapshots before T held out for early stopping;
  * PURGE (on by default): drop training questions that have a positive whose competition ENDS on/after T. Their grade uses the final
    private rank, which is not known at T (a label leak from the future into training). --no-purge reproduces the spec's plain split
    so the size of this leak can be measured;
  * one fixed config for every feature set (no per-fold tuning): metric_code dropped, min_data_in_leaf 100, 31 leaves, lr 0.05.
Output: results/backtest/{summary,per_fold,scores}.parquet|csv
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, data_dir, parquet_dir  # noqa: E402
from metrics import bootstrap_diff_by, cluster_keys, per_question  # noqa: E402

FEAT = data_dir() / "features"
OUT = REPO / "results" / "backtest"
SETS = {"p0": ["p0"], "p1": ["p0", "kg"], "p2": ["p0", "wiki"]}
WINDOWS = [(date(y, m, 1), date(y, m + 5, 1)) for y in range(2021, 2026) for m in (1, 7) if (y, m) != (2025, 7)]  # 2025H1 is the last
CAT = ["segment", "kg_dtype", "kg_mfam"]
DROP = {"qid", "UserId", "snapshot", "CompetitionId", "grade", "Metric"}


def load_all(splits=("train", "val")) -> pl.DataFrame:
    df = pl.concat([pl.read_parquet(FEAT / f"p0_{sp}.parquet") for sp in splits])
    for extra in ("kg", "wiki"):
        e = pl.concat([pl.read_parquet(FEAT / f"{extra}_{sp}.parquet") for sp in splits])
        df = df.join(e, on=["qid", "CompetitionId"], how="left")
    dl = pl.read_parquet(parquet_dir() / "items.parquet").select(pl.col("Id").alias("CompetitionId"), "DeadlineDate")
    df = df.join(dl, on="CompetitionId", how="left")
    # latest deadline among each question's positive candidates (purge key)
    pos_end = df.filter(pl.col("grade") > 0).group_by("qid").agg(pl.col("DeadlineDate").max().alias("pos_end"))
    return df.drop("DeadlineDate").join(pos_end, on="qid", how="left").sort("qid", "CompetitionId")


def groups(d: pl.DataFrame) -> np.ndarray:
    return d.group_by("qid", maintain_order=True).len()["len"].to_numpy()


def fit_predict(tr, es, te, feats, seed):
    cat = [c for c in CAT if c in feats]
    mk = lambda d: lgb.Dataset(d.select(feats).to_numpy(), d["grade"].to_numpy(), group=groups(d), feature_name=feats, categorical_feature=cat, free_raw_data=False)  # noqa: E731
    dtr = mk(tr)
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[3], learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9,
                  bagging_fraction=0.9, bagging_freq=1, lambdarank_truncation_level=5, num_threads=6, seed=seed, verbose=-1, cat_smooth=20, min_data_per_group=100)
    m = lgb.train(params, dtr, 600, valid_sets=[lgb.Dataset(es.select(feats).to_numpy(), es["grade"].to_numpy(), group=groups(es), reference=dtr, feature_name=feats, categorical_feature=cat)],
                  callbacks=[lgb.early_stopping(40, verbose=False)])
    return m.predict(te.select(feats).to_numpy(), num_iteration=m.best_iteration), m.best_iteration


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--no-purge", action="store_true")
    ap.add_argument("--sets", nargs="+", default=["p0", "p1", "p2"]); ap.add_argument("--tag", default="")
    ap.add_argument("--test-window", action="store_true", help="run ONLY the spec test window (2025-07..12) as a 10th window; frozen config")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    allq = load_all(("train", "val", "test") if a.test_window else ("train", "val"))
    windows = [(date(2025, 7, 1), date(2025, 12, 1))] if a.test_window else WINDOWS
    base = {n: pl.concat([pl.read_parquet(REPO / "results" / "scores" / f"{n}_{sp}.parquet") for sp in ("train", "val", "test")]) for n in ("random", "mostpop", "oracle_pop")}
    res = []
    for (t0, t1) in windows:
        te = allq.filter((pl.col("snapshot") >= t0) & (pl.col("snapshot") <= t1))
        pre = allq.filter(pl.col("snapshot") < t0)
        snaps = sorted(pre["snapshot"].unique().to_list())
        es_snaps = snaps[-3:]
        tr, es = pre.filter(~pl.col("snapshot").is_in(es_snaps)), pre.filter(pl.col("snapshot").is_in(es_snaps))
        n_before = tr["qid"].n_unique()
        if not a.no_purge:
            cut = __import__("datetime").datetime(t0.year, t0.month, t0.day)
            tr, es = tr.filter(pl.col("pos_end") < cut), es.filter(pl.col("pos_end") < cut)
        print(f"fold {t0}..{t1}: train q {tr['qid'].n_unique()}/{n_before} (purged {n_before - tr['qid'].n_unique()}), es q {es['qid'].n_unique()}, test q {te['qid'].n_unique()}, test comps {te['CompetitionId'].n_unique()}", flush=True)
        scores = {n: te.select("qid", "CompetitionId", "grade").join(s, on=["qid", "CompetitionId"], how="left").with_columns(pl.col("score").fill_null(-1e9)) for n, s in base.items()}
        for sname in a.sets:
            feats = [c for c in te.columns if c not in DROP | {"pos_end"} and not c.startswith(("kg_", "wiki_"))]
            feats += [c for c in te.columns if (sname == "p1" and c.startswith("kg_")) or (sname == "p2" and c.startswith("wiki_"))]
            sc = np.mean([fit_predict(tr, es, te, feats, sd)[0] for sd in a.seeds], axis=0)
            scores[f"lambdarank_{sname}"] = te.select("qid", "CompetitionId", "grade").with_columns(pl.Series("score", sc))
        for n, d in scores.items():
            pq = per_question(d, 3)
            res.append({"fold": f"{t0:%Y-%m}", "method": n, "ndcg3": float(pq["ndcg"].mean()), "hit1": float(pq["hit1"].mean()), "n_q": pq.height})
            scores[n] = d.with_columns(pl.lit(f"{t0:%Y-%m}").alias("fold"), pl.lit(n).alias("method"))
        pl.concat([v.select("qid", "CompetitionId", "grade", "score", "fold", "method") for v in scores.values()]).write_parquet(OUT / f"scores_{t0:%Y%m}{a.tag}.parquet")
    pf = pl.DataFrame(res)
    pf.write_csv(OUT / f"per_fold{a.tag}.csv")
    tab = pf.pivot(on="method", index="fold", values="ndcg3").sort("fold")
    with pl.Config(tbl_cols=-1, tbl_rows=30, float_precision=3, tbl_width_chars=200, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print("\nNDCG@3 per fold (purge=%s)" % (not a.no_purge)); print(tab)
        # pooled metrics + competition-clustered CIs across all folds
        allsc = pl.concat([pl.read_parquet(f) for f in sorted(OUT.glob(f"scores_*{a.tag}.parquet"))])
        qid_fold = allsc.select("qid", "fold").unique()
        key = cluster_keys(allsc.filter(pl.col("method") == "mostpop").select("qid", "CompetitionId", "grade"))
        ms = {m: allsc.filter(pl.col("method") == m).select("qid", "CompetitionId", "grade", "score") for m in allsc["method"].unique().to_list()}
        rows = []
        ref = "lambdarank_p0"
        for m, d in ms.items():
            pq = per_question(d, 3)
            r = {"method": m, "NDCG@3": float(pq["ndcg"].mean()), "HitRate@1": float(pq["hit1"].mean()), "MRR": float(pq["mrr"].mean()), "questions": pq.height}
            if m != ref and ref in ms:
                c = bootstrap_diff_by(ms[ref], d, key, "cluster", 3)
                r.update({"p0_minus_this": c["diff"], "CI_lo": c["ci_lo"], "CI_hi": c["ci_hi"], "clusters": c["n_clusters"]})
            rows.append(r)
        summ = pl.DataFrame(rows, strict=False).sort("NDCG@3")
        print("\nPooled over all folds, CI resamples competitions"); print(summ)
        summ.write_csv(OUT / f"summary{a.tag}.csv")
