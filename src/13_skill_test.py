"""13: skill test. For pairs (user, competition) that the user DID join within 30 days of a snapshot, predict the finish percentile
(lower = better). Isolates "where will they do well" from "what will they join", which blended NDCG cannot.
Rolling-origin like 08b: train on earlier windows (labels known at the window start), test on the window.
Baselines: user_mean (user's mean past percentile), user_dtype_mean (their mean in the candidate's data type; fallback user mean).
Models: LightGBM regression on P0 / P1 / P2 / P1+P2 features. Metrics: Spearman(pred, percentile) (higher = better), AUC for top-half finish,
MAE; 95% CI by resampling COMPETITIONS. Output: results/skill_test.csv
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, parquet_dir  # noqa: E402

bt = importlib.import_module("08b_backtest")
ab = importlib.import_module("08c_ablate")


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    import datetime as dt
    allq = bt.load_all()
    lab = pl.read_parquet(parquet_dir() / "interactions.parquet").group_by("UserId", "CompetitionId").agg(pl.col("Pct").min().alias("pct"))
    pairs = allq.filter(pl.col("grade") > 0).join(lab, on=["UserId", "CompetitionId"], how="inner").drop_nulls("pct")
    print(f"pairs with a known finish percentile: {pairs.height} ({pairs['CompetitionId'].n_unique()} competitions)")
    cfgs = {"P0": "P0", "P1 (KG)": "P1_full", "P2 (Wiki)": "P2", "P1+P2": "P1P2"}
    out = []
    for (t0, t1) in bt.WINDOWS:
        te = pairs.filter((pl.col("snapshot") >= t0) & (pl.col("snapshot") <= t1))
        cut = dt.datetime(t0.year, t0.month, t0.day)
        tr = pairs.filter((pl.col("snapshot") < t0) & (pl.col("pos_end") < cut))
        gm = float(tr["pct"].mean())
        res = te.select("UserId", "CompetitionId", "pct").with_columns(pl.lit(f"{t0:%Y-%m}").alias("fold"))
        um = te["kg_u_meanpct"].fill_null(gm).to_numpy()
        res = res.with_columns(pl.Series("user_mean", um), pl.Series("user_dtype_mean", te["kg_meanpct_dtype"].fill_null(pl.Series(um)).to_numpy()))
        for name, cfg in cfgs.items():
            feats = [f for f in ab.feature_list(te.columns, cfg) if f != "pct"]  # never let the label be a feature
            assert "pct" not in feats and "grade" not in feats
            m = lgb.train(dict(objective="regression", learning_rate=0.05, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                               seed=0, verbose=-1, num_threads=6, categorical_feature=[c for c in ("segment", "kg_dtype", "kg_mfam") if c in feats]),
                          lgb.Dataset(tr.select(feats).to_numpy(), tr["pct"].to_numpy(), feature_name=feats, categorical_feature=[c for c in ("segment", "kg_dtype", "kg_mfam") if c in feats]), 200)
            res = res.with_columns(pl.Series(name, m.predict(te.select(feats).to_numpy())))
        out.append(res)
        print(f"fold {t0:%Y-%m}: train {tr.height}, test {te.height}", flush=True)
    R = pl.concat(out)
    y = R["pct"].to_numpy(); good = (y <= 0.5).astype(int)
    comp = R["CompetitionId"].to_numpy(); uc = np.unique(comp)
    rng = np.random.default_rng(0); groups = {c: np.flatnonzero(comp == c) for c in uc}
    boots = [rng.choice(len(uc), len(uc)) for _ in range(300)]
    rows = []
    bsd: dict[str, list[float]] = {}
    for name in ["user_mean", "user_dtype_mean", "P0", "P1 (KG)", "P2 (Wiki)", "P1+P2"]:
        p = R[name].to_numpy()
        rho = spearman(p, y)
        auc = roc_auc_score(good, -p)
        mae = float(np.mean(np.abs(p - y)))
        bs = []
        for b in boots:
            idx = np.concatenate([groups[uc[i]] for i in b]); bs.append(spearman(p[idx], y[idx]))
        bsd[name] = bs
        rows.append({"model": name, "Spearman": rho, "S_lo": float(np.percentile(bs, 2.5)), "S_hi": float(np.percentile(bs, 97.5)), "AUC_top50": auc, "MAE": mae})
    T = pl.DataFrame(rows)
    for m in ("P1 (KG)", "P1+P2"):  # paired: same competition resamples
        d = np.array(bsd[m]) - np.array(bsd["user_mean"])
        print(f"{m} - user_mean: Spearman diff {spearman(R[m].to_numpy(), y) - spearman(R['user_mean'].to_numpy(), y):+.3f}, 95% CI over competitions [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
    T.write_csv(REPO / "results" / "skill_test.csv")
    with pl.Config(tbl_cols=-1, float_precision=3, tbl_width_chars=160, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print(T)
