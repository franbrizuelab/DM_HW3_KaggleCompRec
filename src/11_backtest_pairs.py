"""11: pairwise comparisons over the rolling backtest. Usage: python src/11_backtest_pairs.py [--tag _s3]
For each pair (a, b): mean NDCG@3 difference, 95% CI resampling COMPETITIONS (primary) and users (secondary), and in how many folds a > b."""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO  # noqa: E402
from metrics import bootstrap_diff_by, cluster_keys, per_question  # noqa: E402

OUT = REPO / "results" / "backtest"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", nargs="+", default=["_s3"]); ap.add_argument("--out", default=None); a = ap.parse_args()
    tagname = a.out or "".join(a.tag)
    sc = pl.concat([pl.read_parquet(f) for t in a.tag for f in sorted(OUT.glob(f"scores_*{t}.parquet"))])
    ms = {m: sc.filter(pl.col("method") == m) for m in sc["method"].unique().to_list()}
    key = cluster_keys(ms["mostpop"].select("qid", "CompetitionId", "grade")).with_columns(pl.col("qid").str.split("_").list.get(0).alias("UserId"))
    fold = ms["mostpop"].select("qid", "fold").unique()
    pf = {m: per_question(d.select("qid", "CompetitionId", "grade", "score"), 3).join(fold, on="qid").group_by("fold").agg(pl.col("ndcg").mean()) for m, d in ms.items()}
    rows = []
    for x, y in [("lambdarank_p1", "lambdarank_p0"), ("lambdarank_p2", "lambdarank_p0"), ("lambdarank_p2", "lambdarank_p1"), ("lambdarank_p0", "mostpop"),
                 ("lambdarank_p1", "mostpop"), ("lambdarank_p2", "mostpop")]:
        dx, dy = ms[x].select("qid", "CompetitionId", "grade", "score"), ms[y].select("qid", "CompetitionId", "grade", "score")
        c = bootstrap_diff_by(dx, dy, key, "cluster", 3); u = bootstrap_diff_by(dx, dy, key, "UserId", 3)
        j = pf[x].join(pf[y], on="fold", suffix="_y")
        rows.append({"a": x.replace("lambdarank_", ""), "b": y.replace("lambdarank_", ""), "diff": c["diff"], "CI_comp_lo": c["ci_lo"], "CI_comp_hi": c["ci_hi"],
                     "CI_user_lo": u["ci_lo"], "CI_user_hi": u["ci_hi"], "folds_a_wins": int((j["ndcg"] > j["ndcg_y"]).sum()), "folds": j.height, "clusters": c["n_clusters"]})
    t = pl.DataFrame(rows)
    t.write_csv(OUT / f"pairs{tagname}.csv")
    pooled = pl.DataFrame([{"method": m, "NDCG@3": float(per_question(d.select("qid", "CompetitionId", "grade", "score"), 3)["ndcg"].mean()), "HitRate@1": float(per_question(d.select("qid", "CompetitionId", "grade", "score"), 3)["hit1"].mean()), "questions": d["qid"].n_unique()} for m, d in ms.items()]).sort("NDCG@3")
    pooled.write_csv(OUT / f"summary{tagname}.csv"); print(pooled)
    with pl.Config(tbl_cols=-1, float_precision=3, tbl_width_chars=200, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print(t)
