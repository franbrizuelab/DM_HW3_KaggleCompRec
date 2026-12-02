"""12: leak demo (spec): rebuild the VALIDATION features with cutoff s + 30 days and score models trained on clean features.
The jump over the clean score is how much leakage would inflate results; it justifies the asof(s) rule.
Usage: python src/12_leak_demo.py      Writes results/leak_demo.json
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, data_dir, questions_dir  # noqa: E402
from metrics import summarize  # noqa: E402

feat = importlib.import_module("06_features")
kg = importlib.import_module("04_kg")
FEAT = data_dir() / "features"
SKIP = {"qid", "UserId", "snapshot", "CompetitionId", "grade", "Metric"}


def fit_eval(cols_extra: list[str], leaky_val: pl.DataFrame, clean_val: pl.DataFrame, tr: pl.DataFrame, params: dict, seed: int = 0) -> dict:
    feats = [c for c in tr.columns if c not in SKIP]
    g = lambda d: d.group_by("qid", maintain_order=True).len()["len"].to_numpy()  # noqa: E731
    cat = [c for c in ("segment", "kg_dtype", "kg_mfam") if c in feats]
    dtr = lgb.Dataset(tr.select(feats).to_numpy(), tr["grade"].to_numpy(), group=g(tr), feature_name=feats, categorical_feature=cat, free_raw_data=False)
    dva = lgb.Dataset(clean_val.select(feats).to_numpy(), clean_val["grade"].to_numpy(), group=g(clean_val), reference=dtr, feature_name=feats, categorical_feature=cat)
    m = lgb.train({**params, "seed": seed, "verbose": -1, "num_threads": 6, "objective": "lambdarank", "metric": "ndcg", "eval_at": [3]}, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    out = {}
    for name, d in (("clean", clean_val), ("leaky", leaky_val)):
        sc = m.predict(d.select(feats).to_numpy(), num_iteration=m.best_iteration)
        out[name] = summarize(d.select("qid", "CompetitionId", "grade").with_columns(pl.Series("score", sc)), 3)["NDCG@3"]
    return out


if __name__ == "__main__":
    q = pl.read_parquet(questions_dir() / "val.parquet")
    qs = q.with_columns((pl.col("snapshot") + pl.duration(days=30)).alias("snapshot"))  # features built with cutoff s+30d
    clean_p0 = pl.read_parquet(FEAT / "p0_val.parquet").sort("qid", "CompetitionId")
    leaky_p0 = feat.p0(qs).sort("qid", "CompetitionId")
    clean_kg = pl.read_parquet(FEAT / "kg_val.parquet")
    leaky_kg = kg.build(qs)
    tr0 = pl.read_parquet(FEAT / "p0_train.parquet").sort("qid", "CompetitionId")
    trk = tr0.join(pl.read_parquet(FEAT / "kg_train.parquet"), on=["qid", "CompetitionId"], how="left")
    res = {}
    p0params = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1)
    res["P0 raw metadata"] = fit_eval([], leaky_p0, clean_p0, tr0, p0params)
    p1params = dict(learning_rate=0.05, num_leaves=12, min_data_in_leaf=400, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1)
    res["P1 KG"] = fit_eval([], leaky_p0.join(leaky_kg, on=["qid", "CompetitionId"], how="left"), clean_p0.join(clean_kg, on=["qid", "CompetitionId"], how="left"), trk, p1params)
    # Scenario B: a pipeline with the leak everywhere (train AND val features built with cutoff s+30d), as a careless pipeline would do.
    qtr = pl.read_parquet(questions_dir() / "train.parquet").with_columns((pl.col("snapshot") + pl.duration(days=30)).alias("snapshot"))
    ltr0 = feat.p0(qtr).sort("qid", "CompetitionId")
    ltrk = ltr0.join(kg.build(qtr), on=["qid", "CompetitionId"], how="left")
    resB = {"P0 raw metadata": fit_eval([], leaky_p0, clean_p0, ltr0, p0params), "P1 KG": fit_eval([], leaky_p0.join(leaky_kg, on=["qid", "CompetitionId"], how="left"), clean_p0.join(clean_kg, on=["qid", "CompetitionId"], how="left"), ltrk, p1params)}
    print("A) clean-trained model, only the validation features leak:")
    for k, v in res.items():
        v["inflation"] = v["leaky"] - v["clean"]
        print(f"   {k:16s} clean {v['clean']:.3f} | leaky features {v['leaky']:.3f} | inflation {v['inflation']:+.3f}")
    print("B) leak everywhere (training AND validation features use cutoff s+30d); 'clean' = same model on clean val features:")
    for k, v in resB.items():
        v["inflation"] = v["leaky"] - res[k]["clean"]  # vs the properly built clean pipeline
        print(f"   {k:16s} clean pipeline {res[k]['clean']:.3f} | leaky pipeline {v['leaky']:.3f} | inflation {v['inflation']:+.3f}")
    res = {"A_only_val_leaks": res, "B_leak_everywhere": resB}
    (REPO / "results" / "leak_demo.json").write_text(json.dumps(res, indent=2))
