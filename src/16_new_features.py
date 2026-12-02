"""16: complementary features, all through AsOf(s). Usage: python src/16_new_features.py [split ...]  (default: train val test)

  vel_*  join velocity (trend popularity): teams that joined in the last 7/14/30 days before s, ratios, launch-week interest.
  knn_*  co-join ItemKNN on IDs: similarity of the candidate to the user's past competitions from "who joined what" before s
         (cosine and lift of the item-item co-occurrence matrix R^T R). Needs early joiners, so brand-new candidates get zeros.
  mkv_*  attribute-transition Markov: P(candidate's data type / metric family / host / segment | the user's last joined one),
         averaged over the last 3 joins, with smoothing, estimated from all users' consecutive joins before s.
Output: data/features/{vel,knn,mkv}_{split}.parquet keyed by (qid, CompetitionId).
"""
from __future__ import annotations

import importlib
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sps

sys.path.insert(0, str(Path(__file__).parent))
from asof import AsOf, data_dir, questions_dir  # noqa: E402

kg = importlib.import_module("04_kg")
FEAT = data_dir() / "features"
ATTRS = ["dtype", "mfam", "org", "segment"]


def static_attrs() -> pl.DataFrame:
    at = kg.item_attrs(AsOf(datetime(2100, 1, 1)))  # launch-time attributes only; used just for competitions already joined/launched before s
    return at.with_columns(pl.col("org").fill_null(-1)).select("CompetitionId", *ATTRS)


# ---------------------------------------------------------------------------------------------------------------- velocity
def velocity(a: AsOf) -> pl.DataFrame:
    s = a.s_dt
    teams = a.interactions().group_by("CompetitionId", "TeamId").agg(pl.col("FirstSubmitDate").min().alias("d"))
    items = a.items().select(pl.col("Id").alias("CompetitionId"), "EnabledDate")
    t = teams.join(items, on="CompetitionId")
    g = t.group_by("CompetitionId").agg(
        pl.len().alias("_n"),
        (pl.col("d") >= pl.lit(s - timedelta(days=7))).sum().alias("vel_j7"),
        (pl.col("d") >= pl.lit(s - timedelta(days=14))).sum().alias("vel_j14"),
        (pl.col("d") >= pl.lit(s - timedelta(days=30))).sum().alias("vel_j30"),
        (((pl.col("d") - pl.col("EnabledDate")).dt.total_days()) < 7).sum().alias("vel_early7"),
    )
    out = items.join(g, on="CompetitionId", how="left").with_columns(pl.col(c).fill_null(0) for c in ("_n", "vel_j7", "vel_j14", "vel_j30", "vel_early7"))
    days = (pl.lit(s) - pl.col("EnabledDate")).dt.total_days().clip(lower_bound=1)
    return out.with_columns(
        (pl.col("vel_j7") / (pl.col("_n") + 1)).alias("vel_ratio7"),
        (pl.col("vel_j7") / (pl.col("vel_j14") - pl.col("vel_j7") + 1)).alias("vel_trend"),
        (pl.col("_n") / days).alias("vel_rate"),
        (pl.col("vel_early7") / (pl.col("_n") + 1)).alias("vel_early_share"),
    ).drop("_n", "EnabledDate")


# ---------------------------------------------------------------------------------------------------------------- ItemKNN
def knn_snapshot(a: AsOf, qs: pl.DataFrame, imap: dict[int, int]) -> pl.DataFrame:
    inter = a.interactions().select("UserId", "CompetitionId").unique()
    users = inter.select("UserId").unique().with_row_index("u")
    inter = inter.join(users, on="UserId")
    r = inter["u"].to_numpy(); c = np.array([imap[x] for x in inter["CompetitionId"].to_list()])
    R = sps.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(users.height, len(imap)))
    C = (R.T @ R).toarray().astype(np.float32)
    n = np.diag(C).copy(); np.fill_diagonal(C, 0)
    nn = np.outer(n, n)
    cos = np.divide(C, np.sqrt(nn), out=np.zeros_like(C), where=nn > 0)
    lift = np.log1p(np.divide(C * users.height, nn, out=np.zeros_like(C), where=nn > 0))
    umap = dict(zip(users["UserId"].to_list(), users["u"].to_list()))
    rows = []
    for (qid, uid), g in qs.group_by(["qid", "UserId"], maintain_order=True):
        cands = g["CompetitionId"].to_list(); ci = np.array([imap[x] for x in cands])
        ui = umap.get(uid)
        if ui is None:
            P = np.array([], dtype=int)
        else:
            P = R.indices[R.indptr[ui]:R.indptr[ui + 1]]
        if len(P):
            sc, sl, cc = cos[np.ix_(P, ci)], lift[np.ix_(P, ci)], C[np.ix_(P, ci)]
            f = (sc.sum(0), sc.mean(0), sc.max(0), sl.sum(0), cc.sum(0))
        else:
            z = np.zeros(len(ci), dtype=np.float32); f = (z, z, z, z, z)
        for k, cand in enumerate(cands):
            rows.append((qid, cand, float(f[0][k]), float(f[1][k]), float(f[2][k]), float(f[3][k]), float(f[4][k]), float(n[ci[k]])))
    return pl.DataFrame(rows, schema=["qid", "CompetitionId", "knn_cos_sum", "knn_cos_mean", "knn_cos_max", "knn_lift_sum", "knn_cooc_sum", "knn_joiners"], orient="row")


# ---------------------------------------------------------------------------------------------------------------- Markov
def markov_snapshot(a: AsOf, qs: pl.DataFrame, at: pl.DataFrame, codes: dict[str, dict]) -> pl.DataFrame:
    h = a.interactions().group_by("UserId", "CompetitionId").agg(pl.col("FirstSubmitDate").min().alias("d")).sort(["UserId", "d"])
    pairs = h.with_columns(pl.col("CompetitionId").shift(1).over("UserId").alias("prev")).filter(pl.col("prev").is_not_null())
    att = {c: at[c].to_list() for c in ATTRS}; ids = at["CompetitionId"].to_list(); pos = {x: i for i, x in enumerate(ids)}
    prev_i = np.array([pos[x] for x in pairs["prev"].to_list()]); next_i = np.array([pos[x] for x in pairs["CompetitionId"].to_list()])
    users_q = set(qs["UserId"].unique().to_list())
    last = (h.filter(pl.col("UserId").is_in(list(users_q))).group_by("UserId").agg(pl.col("CompetitionId").tail(3).alias("last3")))
    last = dict(zip(last["UserId"].to_list(), last["last3"].to_list()))
    cols_out: dict[str, np.ndarray] = {}
    mats = {}
    for atr in ATTRS:
        code = np.array([codes[atr][v] for v in att[atr]]); K = len(codes[atr])
        T = np.zeros((K, K)); np.add.at(T, (code[prev_i], code[next_i]), 1)
        P = (T + 1) / (T.sum(1, keepdims=True) + K); marg = (T.sum(0) + 1) / (T.sum() + K)
        mats[atr] = (code, P, marg)
    rows = []
    for (qid, uid), g in qs.group_by(["qid", "UserId"], maintain_order=True):
        l3 = [pos[x] for x in last.get(uid, []) if x in pos]
        for cand in g["CompetitionId"].to_list():
            ci = pos[cand]; row = [qid, cand]
            for atr in ATTRS:
                code, P, marg = mats[atr]
                if l3:
                    p_last = P[code[l3[-1]], code[ci]]; p3 = float(np.mean([P[code[j], code[ci]] for j in l3])); same = float(code[l3[-1]] == code[ci])
                else:
                    p_last = p3 = marg[code[ci]]; same = 0.0
                row += [float(p_last), p3, same, float(marg[code[ci]])]
            rows.append(tuple(row))
    names = ["qid", "CompetitionId"] + [f"mkv_{k}_{atr}" for atr in ATTRS for k in ("p_last", "p3", "same", "marg")]
    return pl.DataFrame(rows, schema=names, orient="row")


def build(q: pl.DataFrame):
    at = static_attrs()
    imap = {x: i for i, x in enumerate(sorted(at["CompetitionId"].to_list()))}
    codes = {atr: {v: i for i, v in enumerate(sorted(set(at[atr].to_list()), key=str))} for atr in ATTRS}
    V, K, M = [], [], []
    for s in q["snapshot"].unique().sort():
        a = AsOf(s); qs = q.filter(pl.col("snapshot") == s).select("qid", "UserId", "CompetitionId")
        V.append(qs.select("qid", "CompetitionId").join(velocity(a), on="CompetitionId", how="left"))
        K.append(knn_snapshot(a, qs, imap)); M.append(markov_snapshot(a, qs, at, codes))
    return pl.concat(V), pl.concat(K), pl.concat(M)


if __name__ == "__main__":
    import time
    for sp in (sys.argv[1:] or ["train", "val", "test"]):
        t = time.time()
        v, k, m = build(pl.read_parquet(questions_dir() / f"{sp}.parquet"))
        for name, d in (("vel", v), ("knn", k), ("mkv", m)):
            d.write_parquet(FEAT / f"{name}_{sp}.parquet")
        print(f"[ok] {sp}: vel {v.width - 2} cols, knn {k.width - 2}, mkv {m.width - 2}; {v.height} rows; {time.time() - t:.0f}s", flush=True)
