"""05: P2 LLM Wiki. One Markdown page per item competition, written once by a local LLM (Ollama, qwen3:8b).

Inputs are launch-time fields only: title, subtitle, host, segment, metric, reward, team size, tags, overview and
dataset description. NO forum posts, ranks, totals or dates after launch. Each page is built once, so it must not
contain information from after the competition's own launch.

Usage: python src/05_wiki.py [--limit N] [--workers 4]
Resumable: existing pages in data/wiki/ are skipped. Log: results/wiki_log.jsonl (tokens + seconds per page).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, data_dir, parquet_dir  # noqa: E402

MODEL = "qwen3:8b"
URL = "http://127.0.0.1:11434/api/generate"
WIKI = data_dir() / "wiki"
LOG = REPO / "results" / "wiki_log.jsonl"

PROMPT = """You write one short wiki page about a Kaggle competition, using ONLY the facts below.
Do not use any outside knowledge, memory of this competition, its results, winners or leaderboard. If a field cannot be
determined from the facts, write "unknown".

FACTS
Title: {title}
Subtitle: {subtitle}
Segment: {segment}
Host: {host}
Metric: {metric} ({direction})
Reward: {reward}
Max team size: {team}
Tags: {tags}
Overview: {overview}
Data description: {data}

Write exactly this Markdown and nothing else (no preamble, no extra sections), each field one line:
# C{cid}: {title}
Task: <one sentence: what is predicted, from what>
Data: <one of: tabular, image, text, audio, time series, video, graph, mixed, unknown>  |  Metric: {metric}, {direction}
Domain: <two to four words, e.g. finance, medical imaging, NLP, geoscience, games, unknown>
Suits: <one sentence: what kind of model or skill suits this competition>
"""


def clean(s: str | None, n: int) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s[:n] + (" ..." if len(s) > n else "") or "unknown"


def facts(row: dict, tags: list[str]) -> dict:
    hi = row.get("EvaluationAlgorithmIsMax")
    direction = "unknown direction" if hi in (None, "") else ("higher is better" if str(hi).lower() == "true" else "lower is better")
    rw = row.get("RewardQuantity")
    reward = "unknown" if rw is None else f"{rw:,.0f} {row.get('RewardType') or ''}".strip()
    return dict(
        cid=row["Id"], title=clean(row["Title"], 150), subtitle=clean(row.get("Subtitle"), 300),
        segment=row.get("HostSegmentTitle") or "unknown", host=clean(row.get("HostName"), 80),
        metric=clean(row.get("EvaluationAlgorithmName"), 80), direction=direction, reward=reward,
        team=row.get("MaxTeamSize") or "unknown", tags=", ".join(tags) or "none",
        overview=clean(row.get("Overview"), 2500), data=clean(row.get("DatasetDescription"), 1000),
    )


def generate(prompt: str) -> dict:
    body = {"model": MODEL, "prompt": prompt, "stream": False, "think": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 260, "seed": 0}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=900))
    d["wall_s"] = time.time() - t
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    WIKI.mkdir(parents=True, exist_ok=True)
    items = pl.read_parquet(parquet_dir() / "items.parquet").sort("EnabledDate")
    tags = (pl.read_parquet(parquet_dir() / "competition_tags.parquet").group_by("CompetitionId").agg(pl.col("TagName"))
            if (parquet_dir() / "competition_tags.parquet").exists() else pl.DataFrame({"CompetitionId": [], "TagName": []}))
    tmap = dict(zip(tags["CompetitionId"].to_list(), tags["TagName"].to_list()))
    rows = [r for r in items.to_dicts() if not (WIKI / f"{r['Id']}.md").exists()]
    if a.limit:
        rows = rows[-a.limit:]  # most recent first-N for the quality check
    print(f"{len(rows)} pages to write ({items.height} items total)", flush=True)
    lock, done, t0 = threading.Lock(), 0, time.time()

    def work(r):
        f = facts(r, tmap.get(r["Id"], []))
        d = generate(PROMPT.format(**f))
        text = d["response"].strip()
        if not text.startswith("# C"):  # keep page well-formed; the header is deterministic
            text = f"# C{f['cid']}: {f['title']}\n" + text
        (WIKI / f"{r['Id']}.md").write_text(text + "\n")
        return {"id": r["Id"], "prompt_tokens": d.get("prompt_eval_count"), "out_tokens": d.get("eval_count"),
                "wall_s": round(d["wall_s"], 2), "model": MODEL}

    with ThreadPoolExecutor(a.workers) as ex, open(LOG, "a") as lg:
        futs = [ex.submit(work, r) for r in rows]
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as e:  # keep going; rerun later fills the gaps
                print("ERR", e, flush=True); continue
            with lock:
                lg.write(json.dumps(rec) + "\n"); lg.flush(); done += 1
                if done % 25 == 0 or done == len(rows):
                    el = time.time() - t0
                    print(f"{done}/{len(rows)}  {el/60:.1f} min  ETA {(el/done)*(len(rows)-done)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
