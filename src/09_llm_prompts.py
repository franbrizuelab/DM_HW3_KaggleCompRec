"""09a: build LLM-reranker prompts. Usage: python src/09_llm_prompts.py SPLIT N [--seed 0]

Writes data/llm/{split}_{N}.jsonl, one line per (question, variant): {"id": "<qid>|<variant>", "qid", "variant", "cand": [CompetitionId in prompt order], "prompt"}.
Three variants, identical user history, differing ONLY in the candidate description:
  names : "C123: <title>"
  wiki  : title + the first lines of the candidate's wiki page (P2), capped
  kg    : KG candidate line + the strongest KG paths (P1), capped
The per-candidate text is capped (CAP chars) so the three prompts stay within about +-500 tokens of each other (spec).
Candidate order in the prompt is a seeded shuffle per question (no MostPop-order bias). Everything is read through AsOf(snapshot).
The test split must only be built after the settings are frozen.
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import AsOf, data_dir, questions_dir  # noqa: E402

kg = importlib.import_module("04_kg")
CAP = 300        # max characters of per-candidate description (about 75 tokens)
HIST = 8         # past competitions shown, newest first
VARIANTS = ["names", "wiki", "kg"]

TEMPLATE = """You recommend Kaggle competitions. Use only the information below.

[User history] Past competitions, newest first:
{history}

[Candidates]
{cands}

[Task] Rank ALL candidates by how likely this user is to join AND finish in the top half of the private leaderboard.
Give one short reason (max 15 words) for each, using only the information above.

[Format] Reply with only a JSON list, best first: [{{"id": 1, "reason": "..."}}, ...]. "id" is the candidate's # number (an integer from 1 to {n}); include every # number exactly once."""


def wiki_text(cid: int) -> str:
    f = data_dir() / "wiki" / f"{cid}.md"
    if not f.exists():
        return ""
    lines = [ln.strip() for ln in f.read_text().splitlines()[1:] if ln.strip()]
    return " ".join(lines)[:CAP]


def history_lines(a: AsOf, uid: int) -> str:
    it = a.items().select(pl.col("Id").alias("CompetitionId"), "Title")
    h = a.history().filter(pl.col("UserId") == uid).join(it, on="CompetitionId", how="left").sort("FirstSubmitDate", descending=True).head(HIST)
    out = []
    for r in h.to_dicts():
        res = f"finished top {max(1, round(r['Pct'] * 100))}%" if r["Pct"] is not None else "result not yet known"
        out.append(f"  C{r['CompetitionId']} {kg._short(r['Title'], 60)} ({res})")
    return "\n".join(out) or "  (none)"


def build(split: str, n: int, seed: int, pop: bool = False) -> list[dict]:
    q = pl.read_parquet(questions_dir() / f"{split}.parquet")
    qs = q.select("qid", "UserId", "snapshot").unique().sort("qid")
    rng = random.Random(seed)
    # stratified: equal share per snapshot
    per_snap = {}
    for r in qs.to_dicts():
        per_snap.setdefault(r["snapshot"], []).append(r)
    take = []
    snaps = sorted(per_snap)
    for i, s in enumerate(snaps):
        k = n // len(snaps) + (1 if i < n % len(snaps) else 0)
        take += rng.sample(per_snap[s], min(k, len(per_snap[s])))
    out = []
    for s in snaps:
        a = AsOf(s)
        titles = {r["Id"]: r["Title"] for r in a.items().select("Id", "Title").to_dicts()}
        popd = dict(zip(*[a.popularity()[c].to_list() for c in ("CompetitionId", "TeamsBefore")]))
        left = {r["Id"]: (r["DeadlineDate"] - a.s_dt).days for r in a.items().select("Id", "DeadlineDate").to_dicts()}
        for r in [t for t in take if t["snapshot"] == s]:
            cands = q.filter(pl.col("qid") == r["qid"])["CompetitionId"].to_list()
            random.Random(f"{seed}-{r['qid']}").shuffle(cands)
            hist = history_lines(a, r["UserId"])
            for v in VARIANTS:
                lines = []
                for i, c in enumerate(cands, 1):
                    title = kg._short(titles.get(c, "?"), 70)
                    if v == "names":
                        d = f"C{c}: {title}"
                    elif v == "wiki":
                        d = f"C{c}: {title}. {wiki_text(c)}"
                    else:
                        paths = "; ".join(kg.kg_paths(a, r["UserId"], c, k=3))
                        d = f"{kg.kg_candidate_line(a, c)}. {title}. Paths: {paths}"[: CAP + 90]
                    if pop:  # same cue for every variant: teams that joined before s, days to deadline (both in P0 as well)
                        d += f" [{popd.get(c, 0)} teams joined so far; {left.get(c, 0)} days left]"
                    lines.append(f"  #{i} {d}")
                prompt = TEMPLATE.format(history=hist, cands="\n".join(lines), n=len(cands))
                out.append({"id": f"{r['qid']}|{v}", "qid": r["qid"], "variant": v, "cand": cands, "prompt": prompt})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("n", type=int); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pop", action="store_true", help="add the popularity cue to every candidate"); ap.add_argument("--name", default="")
    a = ap.parse_args()
    rows = build(a.split, a.n, a.seed, a.pop)
    (data_dir() / "llm").mkdir(parents=True, exist_ok=True)
    path = data_dir() / "llm" / f"{a.split}_{a.n}{a.name}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    # token statistics with the real Qwen3 tokenizer
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        stats = {}
        for v in VARIANTS:
            ls = [len(tok(r["prompt"]).input_ids) for r in rows if r["variant"] == v]
            stats[v] = (sum(ls) / len(ls), min(ls), max(ls))
        print("prompt tokens (mean, min, max):", {k: tuple(round(x) for x in t) for k, t in stats.items()})
        m = {k: t[0] for k, t in stats.items()}
        print("max mean-gap between variants:", round(max(m.values()) - min(m.values())), "tokens (spec: within about +-500)")
    except Exception as e:  # tokenizer download optional
        print("token stats skipped:", e)
    print(f"wrote {len(rows)} prompts ({len(rows) // 3} questions x 3 variants) -> {path}")
