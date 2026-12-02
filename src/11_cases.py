"""11: case studies on the frozen test window: where KG (P1) helps, hurts, and where KG and Wiki (P2) differ most.
Users are anonymised ("user A/B/C"). Writes results/cases.md.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, AsOf, data_dir  # noqa: E402
from metrics import per_question  # noqa: E402

kg = importlib.import_module("04_kg")
SC = REPO / "results" / "scores"


def top(d: pl.DataFrame, qid: str, k: int = 3):
    return d.filter(pl.col("qid") == qid).sort(["score", "CompetitionId"], descending=[True, False]).head(k)


if __name__ == "__main__":
    q = pl.read_parquet(data_dir() / "questions" / "test.parquet")
    runs = {m: q.select("qid", "CompetitionId", "grade").join(pl.read_parquet(SC / f"lambdarank_{m}_final_test.parquet"), on=["qid", "CompetitionId"]) for m in ("p0", "p1", "p2")}
    pq = {m: per_question(d, 3).select("qid", pl.col("ndcg").alias(m)) for m, d in runs.items()}
    t = pq["p0"].join(pq["p1"], on="qid").join(pq["p2"], on="qid").join(q.select("qid", "UserId", "snapshot").unique(), on="qid")
    ngr = q.group_by("qid").agg((pl.col("grade") > 0).sum().alias("npos"), pl.col("grade").max().alias("gmax"))
    t = t.join(ngr, on="qid").with_columns((pl.col("p1") - pl.col("p0")).alias("d10"), (pl.col("p1") - pl.col("p2")).abs().alias("d12"))
    good = t.filter(pl.col("gmax") >= 2)
    cases = [("KG helps", good.sort("d10", descending=True).row(0, named=True)), ("KG hurts", good.sort("d10").row(0, named=True)), ("KG and Wiki differ most", good.sort("d12", descending=True).row(0, named=True))]
    items = {r["Id"]: r["Title"] for r in pl.read_parquet(data_dir() / "parquet" / "items.parquet").select("Id", "Title").to_dicts()}
    out = ["# Case studies (frozen test window; users anonymised)\n"]
    for i, (label, r) in enumerate(cases):
        a = AsOf(r["snapshot"])
        h = a.history().filter(pl.col("UserId") == r["UserId"]).sort("FirstSubmitDate", descending=True).head(6)
        grades = dict(zip(*[q.filter(pl.col("qid") == r["qid"])[c].to_list() for c in ("CompetitionId", "grade")]))
        out.append(f"## {label}: user {'ABC'[i]}, snapshot {r['snapshot']}\n")
        out.append(f"NDCG@3: P0 {r['p0']:.2f}, P1 (KG) {r['p1']:.2f}, P2 (Wiki) {r['p2']:.2f}. Candidates: {len(grades)}; joined within 30 days: " + ", ".join(f"{items[c][:40]} (grade {g})" for c, g in grades.items() if g > 0) + "\n")
        out.append("History (newest first): " + "; ".join(f"{items.get(x['CompetitionId'], '?')[:34]} ({'top %d%%' % max(1, round(x['Pct'] * 100)) if x['Pct'] is not None else 'result not yet known'})" for x in h.to_dicts()) + "\n")
        for m, name in (("p0", "P0 raw"), ("p1", "P1 KG"), ("p2", "P2 Wiki")):
            tp = top(runs[m], r["qid"])
            out.append(f"- {name} top 3: " + "; ".join(f"{items[c][:38]} [grade {grades[c]}]" for c in tp["CompetitionId"].to_list()))
        best = top(runs["p1"], r["qid"], 1)["CompetitionId"][0]
        out.append("\nKG paths for P1's top pick: " + (" | ".join(kg.kg_paths(a, r["UserId"], best, k=3)) or "(none)") + "\n")
    (REPO / "results" / "cases.md").write_text("\n".join(out))
    print("\n".join(out))
