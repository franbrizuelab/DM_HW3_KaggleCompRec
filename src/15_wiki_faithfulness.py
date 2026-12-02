"""15: Wiki faithfulness on 50 sampled pages (spec 8.1). Layer 1 (automatic, all 50): format, Metric line and direction vs the source
fields, allowed data type, and "ungrounded" content words = words in the Task/Domain/Suits lines that do not occur in the input text
the LLM was given (title, subtitle, metric, tags, overview, dataset description). Layer 2 (manual): flagged pages are read against the
source; see results/wiki_faithfulness_review.md. Output results/wiki_faithfulness.csv
"""
from __future__ import annotations

import importlib
import random
import re
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, data_dir, parquet_dir  # noqa: E402

wiki = importlib.import_module("05_wiki")
STOP = set("the and for with from that this are was were will can may using use used into over under such than then their them they have has had not but all any more most other some each per via also based about which what when where who whom how its it's our you your out new".split())
TYPES = {"tabular", "image", "text", "audio", "time series", "video", "graph", "mixed", "unknown"}


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 4 and w not in STOP}


def stem(w: str) -> str:
    return re.sub(r"(ing|ed|es|s|ly)$", "", w)


if __name__ == "__main__":
    items = {r["Id"]: r for r in pl.read_parquet(parquet_dir() / "items.parquet").to_dicts()}
    ct = pl.read_parquet(parquet_dir() / "competition_tags.parquet").group_by("CompetitionId").agg(pl.col("TagName"))
    tags = dict(zip(ct["CompetitionId"].to_list(), ct["TagName"].to_list()))
    files = sorted((data_dir() / "wiki").glob("*.md"))
    sample = random.Random(0).sample(files, 50)
    rows = []
    for f in sample:
        cid = int(f.stem); page = f.read_text()
        src = wiki.facts(items[cid], tags.get(cid, []))
        src_text = " ".join(str(v) for v in src.values()).lower()
        src_stems = {stem(w) for w in words(src_text)}
        lines = {k: v.strip() for k, v in (ln.split(":", 1) for ln in page.splitlines()[1:] if ":" in ln and not ln.startswith("#"))}
        task, dom, suits = lines.get("Task", ""), lines.get("Domain", ""), lines.get("Suits", "")
        data_line = next((ln for ln in page.splitlines() if ln.startswith("Data:")), "")
        m = re.match(r"Data:\s*(.*?)\s*\|\s*Metric:\s*(.*?),\s*(.*)$", data_line)
        dtype, metric, direction = (m.group(1).strip().lower(), m.group(2).strip(), m.group(3).strip()) if m else ("", "", "")
        ung = sorted({w for w in words(" ".join([task, dom, suits])) if stem(w) not in src_stems})
        nums_ung = sorted({n for n in re.findall(r"\d+", " ".join([task, dom, suits])) if n not in src_text})
        rows.append({"id": cid, "format_ok": all(k in lines for k in ("Task", "Domain", "Suits")) and bool(m), "dtype": dtype, "dtype_allowed": dtype in TYPES,
                     "metric_matches_source": metric.lower() == src["metric"].lower(), "direction": direction, "direction_expected": src["direction"],
                     "direction_ok": direction == src["direction"], "n_words": len(words(" ".join([task, dom, suits]))), "n_ungrounded": len(ung),
                     "ungrounded": " ".join(ung), "ungrounded_numbers": " ".join(nums_ung), "title": src["title"][:60]})
    T = pl.DataFrame(rows)
    T.write_csv(REPO / "results" / "wiki_faithfulness.csv")
    n = T.height
    print(f"pages {n} | format ok {T['format_ok'].sum()} | data type in allowed set {T['dtype_allowed'].sum()} | metric line equals source {T['metric_matches_source'].sum()} | direction equals source {T['direction_ok'].sum()}")
    print(f"ungrounded content words per page: mean {T['n_ungrounded'].mean():.2f}, median {T['n_ungrounded'].median()}, share of words ungrounded {T['n_ungrounded'].sum() / T['n_words'].sum():.1%}; pages with an ungrounded number: {(T['ungrounded_numbers'] != '').sum()}")
    with pl.Config(tbl_rows=60, tbl_width_chars=200, fmt_str_lengths=70, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print(T.filter((pl.col("n_ungrounded") >= 3) | ~pl.col("metric_matches_source") | ~pl.col("direction_ok") | (pl.col("ungrounded_numbers") != "") | ~pl.col("format_ok")).select("id", "title", "metric_matches_source", "direction_ok", "n_ungrounded", "ungrounded", "ungrounded_numbers"))
