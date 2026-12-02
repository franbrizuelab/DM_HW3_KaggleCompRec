"""08: LightGBM LambdaRank. Usage: python src/08_lambdarank.py FEATURESET [--predict val test] [--seeds 0 1 2]

One group per question (qid), label = grade 0..3, objective lambdarank, label_gain = 2^g - 1 (LightGBM default),
early stopping on VALIDATION NDCG@3 (median candidates < 10, see README). The test split is only predicted when asked
explicitly with --predict test, after all settings are frozen.
Writes results/scores/seeds/{set}_s{seed}_{split}.parquet and the seed-mean results/scores/lambdarank_{set}_{split}.parquet.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, data_dir  # noqa: E402

FEAT = data_dir() / "features"
SCORES = REPO / "results" / "scores"
SETS = {"p1": ["p0", "kg"], "p2": ["p0", "wiki"], "p12": ["p0", "kg", "wiki"]}
NON_FEATURES = {"qid", "UserId", "snapshot", "CompetitionId", "grade"}


def load(name: str, split: str, metric_codes: dict | None = None):
    parts = SETS.get(name, [name])  # p1 = p0 + KG columns, p2 = p0 + Wiki columns, p12 = all
    df = pl.read_parquet(FEAT / f"{parts[0]}_{split}.parquet")
    for extra in parts[1:]:
        df = df.join(pl.read_parquet(FEAT / f"{extra}_{split}.parquet"), on=["qid", "CompetitionId"], how="left")
    df = df.sort("qid", "CompetitionId")
    if "Metric" in df.columns:
        if metric_codes is None:
            metric_codes = {m: i for i, m in enumerate(df["Metric"].drop_nulls().unique().sort().to_list())}
        df = df.with_columns(pl.col("Metric").replace_strict(metric_codes, default=-1).cast(pl.Int32).alias("metric_code")).drop("Metric")
    feats = [c for c in df.columns if c not in NON_FEATURES]
    groups = df.group_by("qid", maintain_order=True).len()["len"].to_numpy()
    return df, feats, groups, metric_codes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--predict", nargs="+", default=["val"])
    ap.add_argument("--drop", nargs="*", default=[], help="feature columns to remove (e.g. metric_code reward)")
    ap.add_argument("--min-leaf", type=int, default=50); ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--tag", default="", help="suffix for output names")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--purge-before", default=None, help="YYYY-MM-DD: drop TRAIN questions whose positives' competitions end on/after this date (their grade uses a final rank not known then)")
    a = ap.parse_args()
    tr, feats, gtr, codes = load(a.name, "train")
    if a.purge_before:
        from datetime import datetime
        cut = datetime.fromisoformat(a.purge_before)
        dl = pl.read_parquet(data_dir() / "parquet" / "items.parquet").select(pl.col("Id").alias("CompetitionId"), "DeadlineDate")
        qs = pl.read_parquet(data_dir() / "questions" / "train.parquet").filter(pl.col("grade") > 0).join(dl, on="CompetitionId")
        bad = qs.group_by("qid").agg(pl.col("DeadlineDate").max().alias("e")).filter(pl.col("e") >= cut)["qid"]
        n0 = tr["qid"].n_unique(); tr = tr.filter(~pl.col("qid").is_in(bad)); gtr = tr.group_by("qid", maintain_order=True).len()["len"].to_numpy()
        print(f"purge-before {a.purge_before}: dropped {n0 - tr['qid'].n_unique()} of {n0} training questions")
    va, _, gva, _ = load(a.name, "val", codes)
    feats = [f for f in feats if f not in set(a.drop)]
    if not a.quiet:
        print(f"features ({len(feats)}): {feats}")
    dtr = lgb.Dataset(tr.select(feats).to_numpy(), tr["grade"].to_numpy(), group=gtr, feature_name=feats, categorical_feature=[c for c in ["segment", "metric_code", "kg_dtype", "kg_mfam"] if c in feats], free_raw_data=False)
    dva = lgb.Dataset(va.select(feats).to_numpy(), va["grade"].to_numpy(), group=gva, reference=dtr, feature_name=feats, categorical_feature=[c for c in ["segment", "metric_code", "kg_dtype", "kg_mfam"] if c in feats], free_raw_data=False)
    (SCORES / "seeds").mkdir(parents=True, exist_ok=True)
    preds: dict[str, list[np.ndarray]] = {sp: [] for sp in a.predict}
    frames: dict[str, pl.DataFrame] = {}
    best_val: list[float] = []
    for seed in a.seeds:
        params = dict(objective="lambdarank", metric="ndcg", eval_at=[3, 5], learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf,
                      feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, lambdarank_truncation_level=5, num_threads=6, seed=seed, verbose=-1,
                      cat_smooth=20, min_data_per_group=100, max_cat_to_onehot=8)
        m = lgb.train(params, dtr, num_boost_round=1000, valid_sets=[dva], valid_names=["val"], callbacks=[lgb.early_stopping(50, verbose=False)])
        if not a.quiet: print(f"seed {seed}: best_iter={m.best_iteration}  val NDCG@3={m.best_score['val']['ndcg@3']:.4f}  NDCG@5={m.best_score['val']['ndcg@5']:.4f}")
        best_val.append(m.best_score["val"]["ndcg@3"])
        for sp in a.predict:
            df, _, _, _ = load(a.name, sp, codes)
            frames[sp] = df
            sc = m.predict(df.select(feats).to_numpy(), num_iteration=m.best_iteration)
            preds[sp].append(sc)
            df.select("qid", "CompetitionId").with_columns(pl.Series("score", sc)).write_parquet(SCORES / "seeds" / f"{a.name}{a.tag}_s{seed}_{sp}.parquet")
        if seed == a.seeds[0] and not a.quiet:
            imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda t: -t[1])
            print("top gain importance:", [(f, round(float(g))) for f, g in imp[:8]])
    print(f"SUMMARY {a.name}{a.tag} val_ndcg3_per_seed=" + ",".join(f"{v:.4f}" for v in best_val))
    for sp in a.predict:
        df = frames[sp]
        df.select("qid", "CompetitionId").with_columns(pl.Series("score", np.mean(preds[sp], axis=0))).write_parquet(SCORES / f"lambdarank_{a.name}{a.tag}_{sp}.parquet")
        print(f"[ok] lambdarank_{a.name}{a.tag}_{sp}")
