"""09b: parse LLM outputs into rankings and score files. Usage: python src/09_llm_eval.py SPLIT PROMPTS.jsonl OUTPUTS.jsonl [--tag NAME]

For each (question, variant): extract the JSON list, map ids back to competitions, append any missing candidates in MostPop order
(spec), and write results/scores/llm_{variant}{tag}_{split}.parquet (qid, CompetitionId, score) for the sampled questions only.
Reports parse failures, how often candidates were missing/duplicated, and token/time means (cost table inputs).
Evaluate on the sample with: python src/10_evaluate.py SPLIT --restrict llm_names{tag}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO  # noqa: E402

SC = REPO / "results" / "scores"


def parse_ranking(text: str, n: int):
    """-> (list of 1-based ids in ranked order without duplicates/out-of-range, parse_ok)."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\[.*\]", t, flags=re.S)
    ids: list[int] = []
    if m:
        try:
            arr = json.loads(m.group(0))
            ids = [int(x["id"]) for x in arr if isinstance(x, dict) and "id" in x]
        except Exception:
            ids = []
    if not ids:  # truncated / malformed JSON: recover ids in order of appearance
        ids = [int(x) for x in re.findall(r'"id"\s*:\s*(\d+)', t)]
        if not ids:
            return [], False
    seen, out = set(), []
    for i in ids:
        if 1 <= i <= n and i not in seen:
            seen.add(i); out.append(i)
    return out, True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("prompts"); ap.add_argument("outputs"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    prompts = {r["id"]: r for r in map(json.loads, open(a.prompts))}
    outs = {r["id"]: r for r in map(json.loads, open(a.outputs))}
    pop = pl.read_parquet(SC / f"mostpop_{a.split}.parquet")
    popd = {(r["qid"], r["CompetitionId"]): r["score"] for r in pop.to_dicts()}
    rows, stats = {}, {}
    for pid, o in outs.items():
        p = prompts[pid]; v = p["variant"]; cand = p["cand"]
        ranked, ok = parse_ranking(o["text"], len(cand))
        order = [cand[i - 1] for i in ranked]
        rest = sorted([c for c in cand if c not in order], key=lambda c: -popd.get((p["qid"], c), 0))
        order += rest
        s = stats.setdefault(v, {"n": 0, "parse_fail": 0, "missing_any": 0, "missing_total": 0, "prompt_tokens": 0, "out_tokens": 0})
        s["n"] += 1; s["parse_fail"] += (not ok); s["missing_any"] += bool(rest); s["missing_total"] += len(rest)
        s["prompt_tokens"] += o["prompt_tokens"]; s["out_tokens"] += o["out_tokens"]
        for pos, c in enumerate(order):
            rows.setdefault(v, []).append((p["qid"], c, float(len(order) - pos)))
    for v, r in rows.items():
        pl.DataFrame(r, schema=["qid", "CompetitionId", "score"], orient="row").write_parquet(SC / f"llm_{v}{a.tag}_{a.split}.parquet")
    for v, s in stats.items():
        s.update({"parse_fail_rate": s["parse_fail"] / s["n"], "missing_rate": s["missing_any"] / s["n"], "mean_prompt_tokens": s["prompt_tokens"] / s["n"], "mean_out_tokens": s["out_tokens"] / s["n"]})
    (REPO / "results" / "llm" / f"parse_stats{a.tag}_{a.split}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({v: {k: round(x, 3) for k, x in s.items() if k.startswith(("parse_fail_rate", "missing_rate", "mean_"))} | {"n": s["n"]} for v, s in stats.items()}, indent=2))
