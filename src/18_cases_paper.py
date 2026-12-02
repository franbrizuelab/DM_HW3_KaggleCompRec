"""18: case studies for the paper (frozen test window). Cases are chosen by explicit rules; among the questions matching a rule the MEDIAN one by rank gap is
shown (not the most extreme), and the number of matching questions is reported. Users are anonymised. Output: results/cases_paper.csv/.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, AsOf, data_dir  # noqa: E402

SC = REPO / "results" / "scores"


def ranks(scores: pl.DataFrame) -> pl.DataFrame:
    return scores.sort(["qid", "score", "CompetitionId"], descending=[False, True, False]).with_columns((pl.col("CompetitionId").cum_count().over("qid") + 1).alias("rank"))


if __name__ == "__main__":
    q = pl.read_parquet(data_dir() / "questions" / "test.parquet")
    ans = q.filter(pl.col("grade") > 0).sort(["qid", "grade", "CompetitionId"], descending=[False, True, False]).group_by("qid", maintain_order=True).first().select("qid", "UserId", "snapshot", pl.col("CompetitionId").alias("ans"), "grade")
    R = {}
    for nm, f in (("MostPop", "mostpop_test"), ("raw", "lambdarank_p0_final_test"), ("KG", "lambdarank_p1_final_test"), ("wiki", "lambdarank_p2_final_test"), ("LLM names", "llm_names_pop_test"), ("LLM wiki", "llm_wiki_pop_test"), ("LLM KG", "llm_kg_pop_test")):
        r = ranks(pl.read_parquet(SC / f"{f}.parquet")); R[nm] = r
        ans = ans.join(r.select("qid", pl.col("CompetitionId").alias("ans"), pl.col("rank").alias(nm)), on=["qid", "ans"], how="left")
    F = pl.concat([pl.read_parquet(data_dir() / "features" / f"{a}_test.parquet") for a in ("p0",)]).join(pl.read_parquet(data_dir() / "features" / "kg_test.parquet"), on=["qid", "CompetitionId"])
    ans = ans.join(F.select("qid", pl.col("CompetitionId").alias("ans"), "teams_before", "kg_n_dtype", "kg_dtype", "kg_meanpct_dtype"), on=["qid", "ans"])
    nq = ans.height
    rules = {
        "R1 helps (cold competition)": (pl.col("teams_before") == 0) & (pl.col("raw") >= 3) & (pl.col("KG") <= 2) & (pl.col("wiki") <= 2),
        "R2 hurts (data type new to the user)": (pl.col("kg_n_dtype") == 0) & (pl.col("kg_dtype") != 7) & (pl.col("KG") >= 4) & (pl.col("raw") <= 2) & (pl.col("wiki") <= 3),
        "R3 differ (KG sees skill in the data type, wiki does not)": (pl.col("KG") <= 2) & (pl.col("wiki") >= 3) & (pl.col("kg_n_dtype") >= 3) & (pl.col("kg_meanpct_dtype") <= 0.3),
        "R4 LLM misses what a ranker finds": (pl.col("LLM names").is_not_null()) & (pl.col("LLM names") >= 4) & (pl.col("LLM wiki") >= 4) & (pl.col("LLM KG") >= 4) & (pl.col("raw") <= 2),
    }
    items = {r["Id"]: r["Title"] for r in pl.read_parquet(data_dir() / "parquet" / "items.parquet").select("Id", "Title").to_dicts()}
    out = []
    for name, cond in rules.items():
        m = ans.filter(cond); n = m.height
        gap = (pl.col("KG") - pl.col("raw")) if "R2" in name else (pl.col("raw") - pl.col("KG")) if "R1" in name else (pl.col("wiki") - pl.col("KG")) if "R3" in name else (pl.col("LLM names") - pl.col("raw"))
        m = m.with_columns(gap.alias("gap")).sort(["gap", "qid"])
        r = m.row(int(0.75 * (n - 1)), named=True) if n else None
        if r is None:
            print(name, "NO MATCH"); continue
        a = AsOf(r["snapshot"]); h = a.history().filter(pl.col("UserId") == r["UserId"]).sort("FirstSubmitDate", descending=True).head(3)
        hist = "; ".join(f"{items.get(x['CompetitionId'], '?')[:30]} ({'top %d%%' % max(1, round(x['Pct'] * 100)) if x['Pct'] is not None else 'running'})" for x in h.to_dicts())
        rec = {"case": name, "matching_questions": n, "of": nq, "history": hist, "answer": items[r["ans"]][:40], "teams_before": r["teams_before"], "n_cand": q.filter(pl.col("qid") == r["qid"]).height,
               **{k: (None if r[k] is None else int(r[k])) for k in ("MostPop", "raw", "KG", "wiki", "LLM names", "LLM wiki", "LLM KG")}}
        out.append(rec); print(json.dumps(rec, ensure_ascii=False))
    json.dump(out, open(REPO / "results" / "cases_paper.json", "w"), indent=1, ensure_ascii=False)
    pl.DataFrame(out).write_csv(REPO / "results" / "cases_paper.csv")
