"""04: P1 knowledge graph. Usage: python src/04_kg.py [split ...]  (default: train val)

Edges (all dated; AsOf(s) keeps only what is known before s):
  has_tag, data_type, uses_metric, metric_family, hosted_by (OrganizationId; HostName is empty in the dump),
  segment, reward_band           competition -> value          (known at launch)
  joined                         user -> competition, dated    (first submission)
  finished_pct                   user -> ENDED competition, rank percentile (only if deadline < s)
  teamed_with                    user -> user, dated           (shared team)
Reaches the model as features (this file) and, for the LLM track, as text paths (kg_text(), used by 09).
Output: data/features/kg_{split}.parquet keyed by (qid, CompetitionId); data/kg/edges.parquet (static edges).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import AsOf, data_dir, parquet_dir, questions_dir  # noqa: E402

DTYPES = ["tabular", "image", "text", "audio", "video", "time series", "mixed", "unknown"]
FAMILIES = ["binary", "multiclass", "regression", "ranking", "segmentation", "other"]

# --- hand mappings -------------------------------------------------------------------------------------------------
TAG_TO_DTYPE = {  # first match in DTYPE_PRIORITY wins
    "audio": "audio", "video": "video", "image": "image", "computer vision": "image", "image segmentation": "image",
    "text": "text", "nlp": "text", "linguistics": "text", "languages": "text", "time series analysis": "time series",
    "tabular": "tabular", "multimodal": "mixed",
}
DTYPE_PRIORITY = ["mixed", "audio", "video", "image", "text", "time series", "tabular"]
TITLE_DTYPE_HINT = [  # fallback when no tag gives a data type; applied to lower-cased title + subtitle, in this order
    ("video", r"\bvideo"),
    ("audio", r"\baudio|\bmusic|speech|\bsound|bird ?song|whale|acoustic"),
    ("image", r"\bimages?\b|photo|picture|vision|x-?ray|satellite|\bcells?\b|pixel|segmentation|object detection|visual|\bfaces?\b|handwrit|\bscans?\b|\bmri\b|\bct\b"),
    ("text", r"\btext|language|sentiment|tweet|twitter|document|essay|translation|\bquestions?\b|\bnlp\b|comment|toxic|\breviews?\b|wikipedia|source code|\bchat|\bprompt|\bllm|\bwords?\b"),
    ("time series", r"time.?series|forecast|earthquake|sensor|\bload\b|\bstock|demand|\bprice"),
]
METRIC_DTYPE_HINT = [(r"dice|openimages|iou|jaccard|segmentation|googleglobal|landmark", "image"), (r"bleu|rouge|wer|edit distance|levenshtein", "text")]
FAMILY_RULES = [  # evaluated in order on the lower-cased metric name
    ("ranking", r"map@|mean average precision|average precision at|ndcg|mrr|meanbesterror|googleglobalap|rank"),
    ("segmentation", r"dice|openimages|iou|jaccard|segmentation|intersection|mean ?f-?score|detection"),
    ("multiclass", r"multiclass|categorization accuracy|top.?k|accuracy|f-score \(macro\)|macro"),
    ("binary", r"area under|\bauc|roc|log ?loss|f-?score|f1|matthews|gini|precision|recall|binary"),
    ("regression", r"error|rmse|mae|mse|rmsle|smape|mape|r2|r-squared|correlation|crps|kappa|squared|deviance|\bloss\b"),
]


def metric_family(name: str | None) -> str:
    n = (name or "").lower()
    for fam, pat in FAMILY_RULES:
        if re.search(pat, n):
            return fam
    return "other"


def reward_band(v) -> str:
    if v is None or v == 0:
        return "none"
    return "<10k" if v < 10_000 else "<50k" if v < 50_000 else "<100k" if v < 100_000 else "100k+"


def item_attrs(a: AsOf) -> pl.DataFrame:
    """One row per competition launched before s: dtype, mfam, Metric, org, segment, reward band (+ cand tag count)."""
    items = a.items()
    tg = a.tags().with_columns(pl.col("TagName").replace_strict(TAG_TO_DTYPE, default=None).alias("d")).filter(pl.col("d").is_not_null())
    dt = tg.group_by("CompetitionId").agg(pl.col("d").unique().alias("ds"))
    dmap = {r["CompetitionId"]: next((d for d in DTYPE_PRIORITY if d in r["ds"]), None) for r in dt.to_dicts()}
    rows = []
    for r in items.select("Id", "Metric", "OrganizationId", "HostSegmentTitle", "RewardQuantity", "Title", "Subtitle").to_dicts():
        d = dmap.get(r["Id"])
        if d is None:
            txt = f"{r['Title'] or ''} {r['Subtitle'] or ''}".lower()
            d = next((v for v, pat in TITLE_DTYPE_HINT if re.search(pat, txt)), None)
        if d is None:
            d = next((v for pat, v in METRIC_DTYPE_HINT if re.search(pat, (r["Metric"] or "").lower())), "unknown")
        rows.append({"CompetitionId": r["Id"], "dtype": d, "mfam": metric_family(r["Metric"]), "metric": r["Metric"],
                     "org": r["OrganizationId"], "segment": r["HostSegmentTitle"], "rband": reward_band(r["RewardQuantity"])})
    return pl.DataFrame(rows, schema={"CompetitionId": pl.Int64, "dtype": pl.Utf8, "mfam": pl.Utf8, "metric": pl.Utf8, "org": pl.Int64, "segment": pl.Utf8, "rband": pl.Utf8})


ATTRS = ["dtype", "mfam", "metric", "org", "segment"]


def kg_snapshot(a: AsOf, qs: pl.DataFrame) -> pl.DataFrame:
    """KG features for all (user, candidate) rows of one snapshot. qs: qid, UserId, CompetitionId."""
    attrs = item_attrs(a)
    users = qs.select("UserId").unique()
    hist = a.history().join(users, on="UserId")  # UserId, CompetitionId, FirstSubmitDate, Pct (null unless ended), DeadlineDate
    h = hist.join(attrs, on="CompetitionId")
    out = qs.select("qid", "UserId", "CompetitionId").join(attrs, on="CompetitionId")
    for c in ATTRS:
        agg = h.filter(pl.col(c).is_not_null()).group_by("UserId", c).agg(
            pl.len().alias(f"kg_n_{c}"), pl.col("Pct").mean().alias(f"kg_meanpct_{c}"), pl.col("Pct").min().alias(f"kg_bestpct_{c}"),
            (pl.col("Pct") <= 0.5).sum().alias(f"kg_top50_{c}"),
        )
        out = out.join(agg, on=["UserId", c], how="left").with_columns(pl.col(f"kg_n_{c}").fill_null(0), pl.col(f"kg_top50_{c}").fill_null(0))
    # tag paths: user -> past competition -> tag -> candidate
    tags = a.tags()
    ut = h.select("UserId", "CompetitionId").join(tags, on="CompetitionId").group_by("UserId", "TagName").len().rename({"len": "u_tag_n"})
    ct = out.select("qid", "UserId", "CompetitionId").join(tags, on="CompetitionId")
    tp = ct.join(ut, on=["UserId", "TagName"], how="left").group_by("qid", "CompetitionId").agg(
        pl.col("u_tag_n").sum().fill_null(0).alias("kg_tag_paths"), pl.col("u_tag_n").is_not_null().sum().alias("kg_tags_seen"), pl.len().alias("kg_cand_tags"))
    out = out.join(tp, on=["qid", "CompetitionId"], how="left").with_columns(pl.col("kg_tag_paths").fill_null(0), pl.col("kg_tags_seen").fill_null(0), pl.col("kg_cand_tags").fill_null(0))
    # teammates (teamed_with) who joined the candidate before s
    inter = a.interactions()
    mine = inter.join(users, on="UserId").select("UserId", "TeamId")
    tm = (mine.join(inter.select("TeamId", pl.col("UserId").alias("Mate")), on="TeamId").filter(pl.col("UserId") != pl.col("Mate")).select("UserId", "Mate").unique())
    n_mates = tm.group_by("UserId").len().rename({"len": "kg_n_teammates"})
    mate_join = tm.join(inter.select(pl.col("UserId").alias("Mate"), "CompetitionId").unique(), on="Mate").group_by("UserId", "CompetitionId").len().rename({"len": "kg_mates_joined_cand"})
    out = (out.join(n_mates, on="UserId", how="left").join(mate_join, on=["UserId", "CompetitionId"], how="left")
           .with_columns(pl.col("kg_n_teammates").fill_null(0), pl.col("kg_mates_joined_cand").fill_null(0)))
    # user skill / activity
    s_dt = a.s_dt
    usr = hist.group_by("UserId").agg(
        pl.col("Pct").count().alias("kg_u_n_finished"), pl.col("Pct").mean().alias("kg_u_meanpct"), pl.col("Pct").min().alias("kg_u_bestpct"),
        (pl.col("Pct") <= 0.1).sum().alias("kg_u_top10"), ((pl.lit(s_dt) - pl.col("FirstSubmitDate").max()).dt.total_days()).alias("kg_u_days_since_join"),
        (pl.col("FirstSubmitDate") >= pl.lit(s_dt) - pl.duration(days=90)).sum().alias("kg_u_joins_90d"),
    )
    out = out.join(usr, on="UserId", how="left")
    out = out.with_columns(
        pl.col("dtype").replace_strict({d: i for i, d in enumerate(DTYPES)}, default=-1).cast(pl.Int8).alias("kg_dtype"),
        pl.col("mfam").replace_strict({d: i for i, d in enumerate(FAMILIES)}, default=-1).cast(pl.Int8).alias("kg_mfam"),
        pl.col("rband").replace_strict({"none": 0, "<10k": 1, "<50k": 2, "<100k": 3, "100k+": 4}, default=-1).cast(pl.Int8).alias("kg_rband"),
    )
    keep = ["qid", "CompetitionId"] + [c for c in out.columns if c.startswith("kg_")]
    return out.select(keep)


def build(q: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for s in q["snapshot"].unique().sort():
        parts.append(kg_snapshot(AsOf(s), q.filter(pl.col("snapshot") == s)))
    return pl.concat(parts)


def export_edges() -> None:
    """Static competition edges for the report's §4 example / inspection."""
    a = AsOf(__import__("datetime").datetime(2100, 1, 1))  # all items; static launch-time edges only
    at = item_attrs(a)
    rows = []
    for r in at.to_dicts():
        c = f"C{r['CompetitionId']}"
        rows += [(c, "data_type", r["dtype"]), (c, "uses_metric", r["metric"]), (c, "segment", r["segment"]), (c, "reward_band", r["rband"])]
        rows.append((r["metric"], "metric_family", r["mfam"]))
        if r["org"] is not None:
            rows.append((c, "hosted_by", f"org{r['org']}"))
    tg = a.tags()
    rows += [(f"C{r['CompetitionId']}", "has_tag", r["TagName"]) for r in tg.to_dicts()]
    (data_dir() / "kg").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=["head", "relation", "tail"], orient="row").unique().write_parquet(data_dir() / "kg" / "edges.parquet")
    print("edges:", len(set(rows)), " dtype share:", at["dtype"].value_counts().sort("count", descending=True).to_dicts(), " family:", at["mfam"].value_counts().sort("count", descending=True).to_dicts())


if __name__ == "__main__":
    export_edges()
    (data_dir() / "features").mkdir(parents=True, exist_ok=True)
    for sp in (sys.argv[1:] or ["train", "val"]):
        df = build(pl.read_parquet(questions_dir() / f"{sp}.parquet"))
        df.write_parquet(data_dir() / "features" / f"kg_{sp}.parquet")
        print(f"[ok] kg {sp}: {df.height} rows x {df.width} cols")


# --- KG as text for the LLM track ------------------------------------------------------------------------------------
def _short(m: str | None, n: int = 28) -> str:
    m = (m or "unknown metric").strip() or "unknown metric"
    return m if len(m) <= n else m[: n - 1] + "…"


def _ctx(a: AsOf) -> dict:
    if getattr(a, "_kgctx", None) is None:
        at = item_attrs(a)
        a._kgctx = {"attrs": {r["CompetitionId"]: r for r in at.to_dicts()}, "hist": a.history(), "tags": a.tags(), "inter": a.interactions()}
    return a._kgctx


def kg_paths(a: AsOf, uid: int, cid: int, k: int = 5) -> list[str]:
    """The k strongest KG paths from user `uid` to candidate `cid` as one-line strings (known before a.s only)."""
    c = _ctx(a)
    at, cand = c["attrs"], c["attrs"][cid]
    h = c["hist"].filter(pl.col("UserId") == uid)
    scored: list[tuple[float, str]] = []
    for r in h.to_dicts():
        p = at.get(r["CompetitionId"])
        if p is None:
            continue
        shared = [n for n, ok in (("data type", p["dtype"] == cand["dtype"] and cand["dtype"] != "unknown"),
                                  ("metric family", p["mfam"] == cand["mfam"] and cand["mfam"] != "other"),
                                  ("metric", p["metric"] == cand["metric"] and bool(cand["metric"]))) if ok]
        if shared and r["Pct"] is not None:
            scored.append(((1 - r["Pct"]) * len(shared), f"you finished top {max(1, round(r['Pct'] * 100))}% in C{r['CompetitionId']} ({p['dtype']}, {_short(p['metric'])}); same {' + '.join(shared)}"))
    tg = c["tags"]
    ct = set(tg.filter(pl.col("CompetitionId") == cid)["TagName"].to_list())
    pc = set(h["CompetitionId"].to_list())
    for t in ct:
        n = tg.filter((pl.col("TagName") == t) & pl.col("CompetitionId").is_in(list(pc))).height
        if n:
            scored.append((0.15 * min(n, 6), f"{n} of your past competitions are tagged '{t}'"))
    if cand["org"] is not None:
        n = sum(1 for cc in pc if at.get(cc, {}).get("org") == cand["org"])
        if n:
            scored.append((0.5, f"you joined this host before ({n}x)"))
    inter = c["inter"]
    my_teams = inter.filter(pl.col("UserId") == uid)["TeamId"].to_list()
    mates = set(inter.filter(pl.col("TeamId").is_in(my_teams) & (pl.col("UserId") != uid))["UserId"].to_list()) if my_teams else set()
    if mates:
        n = inter.filter((pl.col("CompetitionId") == cid) & pl.col("UserId").is_in(list(mates)))["UserId"].n_unique()
        if n:
            scored.append((1.0 + 0.2 * n, f"{n} of your past teammates already joined it"))
    return [t for _, t in sorted(scored, key=lambda x: -x[0])[:k]]


def kg_candidate_line(a: AsOf, cid: int) -> str:
    r = _ctx(a)["attrs"][cid]
    return f"C{cid}: {r['dtype']}, {_short(r['metric'])} ({r['mfam']}), {r['segment']}"
