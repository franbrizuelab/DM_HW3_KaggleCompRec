"""17: summarise the extended backtest (08d) from results/ext_tmp/*.parquet. Usage: python src/17_ext_summary.py
Writes results/ext_methods_{pre_freeze_9,test_window_exploratory,all_10}.csv (NDCG@3, HitRate@1, differences vs P0/P1/P2 with
competition-clustered 95% CIs). The test window is post-freeze and exploratory."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, data_dir  # noqa: E402

m = importlib.import_module("08d_backtest_ext")

if __name__ == "__main__":
    res = {p.stem.replace("_", "+") if p.stem in ("P0_V", "P0_K", "P0_M", "P3_M") else p.stem: pl.read_parquet(p) for p in sorted((REPO / "results" / "ext_tmp").glob("*.parquet"))}
    res.update(m.standalone())
    q = pl.concat([pl.read_parquet(data_dir() / "questions" / f"{s}.parquet") for s in ("train", "val", "test")])
    pre = [f for f in res["P0"]["fold"].unique().to_list() if f != "2025-07"]
    cfg = dict(tbl_cols=-1, tbl_rows=30, float_precision=3, tbl_width_chars=230, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True)
    for tag, folds in (("pre_freeze_9", pre), ("test_window_exploratory", ["2025-07"]), ("all_10", None)):
        t = m.summarize(res, q, folds=folds); t.write_csv(REPO / "results" / f"ext_methods_{tag}.csv")
        print("\n==", tag)
        with pl.Config(**cfg):
            print(t.select("config", "NDCG@3", "HitRate@1", "vsP0", "vsP0_lo", "vsP0_hi", "vsP2", "vsP2_lo", "vsP2_hi"))
    pl.concat([d.select("qid", "ndcg", "hit1", "fold", "config") for d in res.values()]).write_parquet(REPO / "results" / "ext_per_question.parquet")
