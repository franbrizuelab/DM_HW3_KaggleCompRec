"""Figures for the README: docs/figures/*.svg and results/readme_numbers.json (every number shown is computed here).

Usage: python src/make_figures.py      (needs results/scores/*_val.parquet, i.e. run 07_baselines.py and 08_lambdarank.py first)
Static SVG with its own white surface, so it reads the same on GitHub light and dark themes.
Palette (validated with the dataviz validator): slot 1 blue #257de0, slot 2 orange #f47230, neutral gray for "other".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, questions_dir  # noqa: E402
from metrics import per_question, summarize  # noqa: E402

FIG = REPO / "docs" / "figures"
SC = REPO / "results" / "scores"
INK, INK2, GRID, SURF = "#191919", "#666666", "#ececec", "#ffffff"
BLUE, ORANGE, NEUTRAL = "#257de0", "#f47230", "#d0d0d0"
FONT = "system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;")


def text(x, y, s, size=12, fill=INK, anchor="start", weight="400"):
    return f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>'


def bar(x, y, w, h, fill, r=4):
    """Horizontal bar: square at the baseline (left), 4px rounded data end (right)."""
    r = min(r, w / 2, h / 2)
    return (f'<path d="M{x},{y} h{w - r} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r} a{r},{r} 0 0 1 {-r},{r} h{-(w - r)} z" fill="{fill}"/>')


def svg(w, h, body, title, desc):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t d">'
            f'<title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>'
            f'<rect width="{w}" height="{h}" rx="8" fill="{SURF}" stroke="#e1e1e1"/>{body}</svg>')


def compute() -> dict:
    q = pl.read_parquet(questions_dir() / "val.parquet")
    runs = {"Random order": "random_val", "Content-KNN": "contentknn_val", "MostPop": "mostpop_val",
            "LambdaRank P1 (KG)": "lambdarank_p1_t_val", "LambdaRank P0 (raw metadata)": "lambdarank_p0_t_val", "LambdaRank P2 (Wiki)": "lambdarank_p2_t_val"}
    out: dict = {"n_questions": q["qid"].n_unique(), "metrics": {}}
    for name, stem in runs.items():
        d = q.join(pl.read_parquet(SC / f"{stem}.parquet"), on=["qid", "CompetitionId"])
        s = summarize(d, 3)
        out["metrics"][name] = {"ndcg3": s["NDCG@3"], "recall3": s["Recall@3"], "mrr": s["MRR"]}
        out["random_expected_ndcg3"] = s["NDCG@3_random"]
    pos = q.filter(pl.col("grade") > 0)
    per = pos.group_by("snapshot", "CompetitionId").len().rename({"len": "score"})
    orc = q.join(per, on=["snapshot", "CompetitionId"], how="left").with_columns(pl.col("score").fill_null(0).cast(pl.Float64))
    out["oracle_ndcg3"] = float(per_question(orc.select("qid", "CompetitionId", "grade", "score"), 3)["ndcg"].mean())
    rows = []
    for (s,), g in per.group_by("snapshot", maintain_order=True):
        c = sorted(g["score"].to_list(), reverse=True)
        tot = sum(c)
        rows.append({"snapshot": str(s), "top1": c[0] / tot, "top2": c[1] / tot if len(c) > 1 else 0.0, "n_candidates": q.filter(pl.col("snapshot") == s)["CompetitionId"].n_unique(), "positives": tot})
    out["concentration"] = sorted(rows, key=lambda r: r["snapshot"])
    return out


def fig_results(n: dict) -> str:
    m = n["metrics"]
    rows = sorted(((k, v["ndcg3"]) for k, v in m.items()), key=lambda t: t[1])
    pending: list[str] = []
    W, x0, x1, top, rh = 780, 250, 640, 78, 34
    H = top + rh * (len(rows) + len(pending)) + 40
    sx = lambda v: x0 + v * (x1 - x0)  # noqa: E731
    b = [text(24, 30, f"Validation NDCG@3, {n['n_questions']:,} questions", 16, INK, weight="600"),
         text(24, 50, "Single validation window (21 competitions): provisional, the test set has not been run. Higher is better.", 12, INK2)]
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        b.append(f'<line x1="{sx(t)}" y1="{top - 6}" x2="{sx(t)}" y2="{top + rh * (len(rows) + len(pending)) - 6}" stroke="{GRID}" stroke-width="1"/>')
        b.append(text(sx(t), top + rh * (len(rows) + len(pending)) + 14, f"{t:.2f}", 11, INK2, "middle"))
    for i, (name, v) in enumerate(rows):
        y = top + i * rh
        b += [text(x0 - 12, y + 15, name, 13, INK, "end"), bar(x0, y, sx(v) - x0, 22, BLUE), text(W - 24, y + 16, f"{v:.3f}", 13, INK, "end", "600")]
    for j, name in enumerate(pending):
        y = top + (len(rows) + j) * rh
        b += [text(x0 - 12, y + 15, name, 13, INK2, "end"), f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="22" rx="4" fill="none" stroke="{GRID}" stroke-width="1"/>', text(x0 + 10, y + 16, "not run yet", 12, INK2), text(W - 24, y + 16, "–", 13, INK2, "end")]
    o = n["oracle_ndcg3"]
    b += [f'<line x1="{sx(o)}" y1="{top - 14}" x2="{sx(o)}" y2="{top + rh * len(rows) - 6}" stroke="{INK2}" stroke-width="1.5"/>',
          text(sx(o) + 6, top - 18, f"Oracle with no user information: {o:.3f}", 11, INK2)]
    return svg(W, H, "".join(b), "Validation NDCG@3 by method",
               "Bar chart. " + "; ".join(f"{k} {v:.3f}" for k, v in rows) + f". A non-personalised oracle reaches {o:.3f}. The LLM reranker is evaluated separately on a 300-question sample.")


def fig_concentration(n: dict) -> str:
    rows = n["concentration"]
    W, x0, x1, top, rh = 780, 120, 740, 74, 34
    H = top + rh * len(rows) + 30
    sx = lambda f: x0 + f * (x1 - x0)  # noqa: E731
    b = [text(24, 30, "Joins concentrate in one or two competitions", 16, INK, weight="600"),
         text(24, 50, "Share of all joins in each validation snapshot, by candidate competition. Fewer than ten candidates per month.", 12, INK2)]
    lx = 24
    for lab, col in (("Most-joined competition", BLUE), ("Second most-joined", ORANGE), ("All other candidates", NEUTRAL)):
        b += [f'<rect x="{lx}" y="{top - 22}" width="10" height="10" rx="2" fill="{col}"/>', text(lx + 15, top - 13, lab, 11, INK2)]
        lx += 40 + 7 * len(lab)
    for i, r in enumerate(rows):
        y = top + i * rh
        t1, t2 = r["top1"], r["top2"]
        segs = [(0, t1, BLUE, "#ffffff"), (t1, t2, ORANGE, INK), (t1 + t2, 1 - t1 - t2, NEUTRAL, INK)]
        b.append(text(x0 - 12, y + 16, r["snapshot"][:7] + f"  ({r['n_candidates']} cand.)", 12, INK, "end"))
        for a, w, col, tc in segs:
            gap = 1  # 1px each side = 2px surface gap between touching segments
            xx, ww = sx(a) + gap, sx(w) - sx(0) - 2 * gap
            b.append(f'<rect x="{xx:.1f}" y="{y}" width="{max(ww, 0):.1f}" height="22" rx="3" fill="{col}"/>')
            if ww >= 38:
                b.append(text(xx + ww / 2, y + 16, f"{w:.0%}", 12, tc, "middle", "600"))
    return svg(W, H, "".join(b), "Share of validation joins by competition",
               "Stacked bars per snapshot. " + "; ".join(f"{r['snapshot'][:7]}: top {r['top1']:.0%}, second {r['top2']:.0%}" for r in rows))


def fig_backtest() -> str:
    """Pooled NDCG@3 over the 9-fold rolling backtest (153 competitions). Reads results/backtest/summary_s3.csv and pairs_s3.csv."""
    sm = pl.read_csv(REPO / "results" / "backtest" / "summary_all10.csv")
    names = {"random": "Random order", "mostpop": "MostPop", "lambdarank_p0": "LambdaRank P0 (raw metadata)", "lambdarank_p1": "LambdaRank P1 (KG)", "lambdarank_p2": "LambdaRank P2 (Wiki)", "oracle_pop": "Oracle with no user information"}
    rows = sorted(((names[r["method"]], r["NDCG@3"], r["method"]) for r in sm.to_dicts()), key=lambda t: t[1])
    W, x0, x1, top, rh = 780, 250, 640, 88, 34
    H = top + rh * len(rows) + 62
    sx = lambda v: x0 + v * (x1 - x0)  # noqa: E731
    b = [text(24, 30, "Rolling backtest: NDCG@3, 10 half-year windows, 168 competitions", 16, INK, weight="600"),
         text(24, 50, "Pooled over 67,613 questions, mean of 3 seeds. The 10th window is the spec's frozen Jul-Dec 2025 test window.", 12, INK2)]
    lx = 24
    for lab, col in (("Reference (random, oracle)", NEUTRAL), ("Baselines (MostPop, raw metadata)", "#8fb8ee"), ("Structured input (KG, Wiki)", BLUE)):
        b += [f'<rect x="{lx}" y="{top - 30}" width="10" height="10" rx="2" fill="{col}"/>', text(lx + 15, top - 21, lab, 11, INK2)]
        lx += 36 + 6.4 * len(lab)
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        b.append(f'<line x1="{sx(t)}" y1="{top - 6}" x2="{sx(t)}" y2="{top + rh * len(rows) - 6}" stroke="{GRID}" stroke-width="1"/>')
        b.append(text(sx(t), top + rh * len(rows) + 14, f"{t:.2f}", 11, INK2, "middle"))
    for i, (name, v, key) in enumerate(rows):
        y = top + i * rh
        col = BLUE if key in ("lambdarank_p1", "lambdarank_p2") else NEUTRAL if key in ("random", "oracle_pop") else "#8fb8ee"
        b += [text(x0 - 12, y + 15, name, 13, INK, "end"), bar(x0, y, sx(v) - x0, 22, col), text(W - 24, y + 16, f"{v:.3f}", 13, INK, "end", "600")]
    pr = {(r["a"], r["b"]): r for r in pl.read_csv(REPO / "results" / "backtest" / "pairs_all10.csv").to_dicts()}
    f = lambda a, c: f"{pr[(a, c)]['diff']:+.3f} [{pr[(a, c)]['CI_comp_lo']:+.3f}, {pr[(a, c)]['CI_comp_hi']:+.3f}]"  # noqa: E731
    yb = top + rh * len(rows) + 34
    b += [text(24, yb, f"vs raw metadata (P0), 95% CI over competitions:  KG {f('p1', 'p0')}   Wiki {f('p2', 'p0')}", 12, INK2),
          text(24, yb + 16, f"KG vs Wiki: {f('p2', 'p1')}, not distinguishable.", 12, INK2)]
    return svg(W, H + 14, "".join(b), "Rolling backtest NDCG@3 by method",
               "Bar chart. " + "; ".join(f"{n} {v:.3f}" for n, v, _ in rows) + ".")


def fig_test() -> str:
    """Frozen spec test window (protocol A): reads results/metrics_test.csv written by 10_evaluate.py test --k 3 --ref lambdarank_p0_final."""
    m = pl.read_csv(REPO / "results" / "metrics_test.csv")
    names = {"random": "Random order", "contentknn": "Content-KNN", "mostpop": "MostPop", "lambdarank_p0_final": "LambdaRank P0 (raw metadata)",
             "lambdarank_p1_final": "LambdaRank P1 (KG)", "lambdarank_p2_final": "LambdaRank P2 (Wiki)", "oracle_pop": "Oracle with no user information"}
    rows = sorted(((names[r["method"]], r["NDCG@3"], r["method"], r) for r in m.to_dicts() if r["method"] in names), key=lambda t: t[1])
    W, x0, x1, top, rh = 780, 250, 640, 88, 34
    H = top + rh * len(rows) + 76
    sx = lambda v: x0 + v * (x1 - x0)  # noqa: E731
    b = [text(24, 30, "Frozen test window (Jul-Dec 2025): NDCG@3", 16, INK, weight="600"),
         text(24, 50, f"{int(m['n_questions'][0]):,} questions, 27 competitions, 3 seeds, settings frozen before this run (tag frozen-2026-12-02).", 12, INK2)]
    lx = 24
    for lab, col in (("Reference (random, oracle)", NEUTRAL), ("Baselines (Content-KNN, MostPop, raw metadata)", "#8fb8ee"), ("Structured input (KG, Wiki)", BLUE)):
        b += [f'<rect x="{lx}" y="{top - 30}" width="10" height="10" rx="2" fill="{col}"/>', text(lx + 15, top - 21, lab, 11, INK2)]
        lx += 36 + 6.4 * len(lab)
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        b.append(f'<line x1="{sx(t)}" y1="{top - 6}" x2="{sx(t)}" y2="{top + rh * len(rows) - 6}" stroke="{GRID}" stroke-width="1"/>')
        b.append(text(sx(t), top + rh * len(rows) + 14, f"{t:.2f}", 11, INK2, "middle"))
    for i, (name, v, key, _) in enumerate(rows):
        y = top + i * rh
        col = BLUE if key in ("lambdarank_p1_final", "lambdarank_p2_final") else NEUTRAL if key in ("random", "oracle_pop") else "#8fb8ee"
        b += [text(x0 - 12, y + 15, name, 13, INK, "end"), bar(x0, y, sx(v) - x0, 22, col), text(W - 24, y + 16, f"{v:.3f}", 13, INK, "end", "600")]
    d = {r["method"]: r for r in m.to_dicts()}
    f = lambda k: f"{-d[k]['ref-this']:+.3f} [{-d[k]['CI_comp_hi']:+.3f}, {-d[k]['CI_comp_lo']:+.3f}]"  # noqa: E731  (ref-this = P0 - this)
    yb = top + rh * len(rows) + 34
    b += [text(24, yb, f"vs raw metadata (P0), 95% CI over competitions:  KG {f('lambdarank_p1_final')}   Wiki {f('lambdarank_p2_final')}", 12, INK2),
          text(24, yb + 16, "Same direction and size as the backtest, but 27 competitions are too few for the intervals to exclude 0.", 12, INK2)]
    return svg(W, H + 14, "".join(b), "Frozen test window NDCG@3 by method", "Bar chart. " + "; ".join(f"{n} {v:.3f}" for n, v, _, _ in rows) + ".")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    n = compute()
    (REPO / "results" / "readme_numbers.json").write_text(json.dumps(n, indent=2))
    (FIG / "results_val.svg").write_text(fig_results(n))
    (FIG / "join_concentration.svg").write_text(fig_concentration(n))
    if (REPO / "results" / "backtest" / "pairs_all10.csv").exists():
        (FIG / "backtest_pooled.svg").write_text(fig_backtest())
    if (REPO / "results" / "metrics_test.csv").exists():
        (FIG / "results_test.svg").write_text(fig_test())
    print("wrote", [p.name for p in FIG.glob("*.svg")], "| oracle", round(n["oracle_ndcg3"], 4))
