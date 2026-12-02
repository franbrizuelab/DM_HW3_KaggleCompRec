"""Writes report/figs/pipeline_v3.svg: an editable SVG of the pipeline figure (same layout as report/figs/pipeline_v3.tex).
Units: 1 cm of the TikZ drawing = 40 px. Text is real <text> with text-anchor=middle, so any font substitution stays centred."""
from pathlib import Path

K = 40.0
X0, Y1 = -0.5, 6.65
FONT = "Latin Modern Sans, DejaVu Sans, Arial, sans-serif"
INK, GREY, LANE_F, LANE_S = "#191919", "#6B6B6B", "#F8F8F8", "#C9C9C9"
COL = {"raw": ("#00B894", "#D6F4EC"), "kg": ("#257DE0", "#D9E8FB"), "wiki": ("#F47230", "#FDE3D4"), "llm": ("#6A4CE2", "#E4DFFA"),
       "gb": ("#3D4A5C", "#E3E7ED"), "grey": (GREY, "#EDEDED"), "white": (GREY, "#FFFFFF")}
out: list[str] = []


def X(x): return round((x - X0) * K, 1)
def Y(y): return round((Y1 - y) * K, 1)


def rect(cx, cy, w, h, kind, id_, r=5, sw=1.2):
    s, f = COL[kind]
    out.append(f'<rect id="{id_}" x="{X(cx - w / 2)}" y="{Y(cy + h / 2)}" width="{round(w * K, 1)}" height="{round(h * K, 1)}" rx="{r}" fill="{f}" stroke="{s}" stroke-width="{sw}"/>')


def text(cx, cy, runs, size=10, anchor="middle"):
    """runs: str or list of (string, dict(weight, style, family, color))."""
    if isinstance(runs, str): runs = [(runs, {})]
    spans = ""
    for t, o in runs:
        st = f'font-weight="{o.get("w", "normal")}" font-style="{o.get("i", "normal")}" fill="{o.get("c", INK)}"' + (f' font-family="{o["f"]}"' if "f" in o else "") + (f' font-size="{o["s"]}"' if "s" in o else "")
        spans += f'<tspan {st}>{t}</tspan>'
    out.append(f'<text xml:space="preserve" x="{X(cx)}" y="{Y(cy)}" font-size="{size}" text-anchor="{anchor}" dominant-baseline="central">{spans}</text>')


B = {"w": "bold"}; I = {"i": "italic"}; M = {"f": "DejaVu Sans Mono, monospace", "w": "bold"}; G = {"c": GREY}


def box(cx, cy, w, h, kind, id_, lines):
    out.append(f'<g id="{id_}">'); rect(cx, cy, w, h, kind, id_ + "-rect")
    for dy, runs, size in lines: text(cx, cy + dy, runs, size)
    out.append("</g>")


def chip(cx, cy, w, h, kind, id_, lines):
    box(cx, cy, w, h, kind, id_, lines)


def line(pts, arrow=False, id_=None):
    d = "M " + " L ".join(f"{X(x)} {Y(y)}" for x, y in pts)
    idattr = f'id="{id_}" ' if id_ else ""
    mk = ' marker-end="url(#ah)"' if arrow else ""
    out.append(f'<path {idattr}d="{d}" fill="none" stroke="{GREY}" stroke-width="2.4" stroke-linejoin="miter"{mk}/>')


def lane(x0, x1, id_):
    out.append(f'<rect id="{id_}" x="{X(x0)}" y="{Y(6.45)}" width="{round((x1 - x0) * K, 1)}" height="{round(11.0 * K, 1)}" rx="6" fill="{LANE_F}" stroke="{LANE_S}" stroke-width="1"/>')


S = -2.8  # the TikZ scope shift used for everything right of the stack
lane(-0.3, 9.6, "band-built-in-advance"); lane(10.0, 27.4, "band-at-each-recommendation")
text(4.65, 6.1, [("BUILT IN ADVANCE", {"w": "bold", "c": GREY}), ("  once per snapshot date ", {"c": GREY, "s": 9.5}), ("s", {"c": GREY, "i": "italic", "s": 9.5})], 12)
text(18.7, 6.1, [("AT EACH RECOMMENDATION", {"w": "bold", "c": GREY}), ("  per user ", {"c": GREY, "s": 9.5}), ("u", {"c": GREY, "i": "italic", "s": 9.5}), (" and date ", {"c": GREY, "s": 9.5}), ("s", {"c": GREY, "i": "italic", "s": 9.5})], 12)

box(1.7, 2.3, 3.4, 1.3, "grey", "meta-kaggle", [(0.17, [("Meta Kaggle", B)], 11.5), (-0.2, "7 tables", 9.5)])
box(1.7, 0, 3.4, 1.6, "grey", "asof-views", [(0.4, [("asof(", M), ("s", {"i": "italic", "w": "bold"}), (")", M), (" views", {})], 11.5), (0.0, [("rows dated before ", {}), ("s", I)], 9.5), (-0.36, "unfinished ranks hidden", 9.5)])
line([(1.7, 1.65), (1.7, 0.8)], True, "arrow-mk-asof")

box(9.3 + S, 0, 4.4, 4.7, "white", "representations", [(1.95, [("Three representations", B)], 11.5)])
for y, k, n, sub, id_ in ((0.85, "raw", "P0  Raw metadata", "8 item columns", "p0"), (-0.3, "kg", "P1  Knowledge graph", "dated edges, paths", "p1"), (-1.45, "wiki", "P2  LLM wiki", "681 pages by Qwen3-8B", "p2")):
    chip(9.3 + S, y, 3.9, 0.9, k, "rep-" + id_, [(0.17, [(n, B)], 10), (-0.17, sub, 9.5)])
line([(3.4, 0), (4.3, 0)], True, "arrow-asof-representations")
box(8.0 + S, 4.6, 5.8, 1.2, "grey", "train-split", [(0.17, [("Train split", B), (": 79k past questions", {})], 11.5), (-0.2, "snapshots 2019–2024, grades 0–3", 9.5)])

line([(11.5 + S, 0), (12.0 + S, 0)], False, "bus-trunk"); line([(12.0 + S, -2.65), (12.0 + S, 2.65)], False, "bus-rail")
line([(12.0 + S, 2.65), (13.6 + S, 2.65)], True, "arrow-to-numeric"); line([(12.0 + S, -2.65), (13.6 + S, -2.65)], True, "arrow-to-text")

box(16.4 + S, 0, 4.6, 1.3, "grey", "question", [(0.17, [("Question", B), (": user ", {}), ("u", I), (", date ", {}), ("s", I)], 11.5), (-0.2, [("N", I), (" open candidates (3–11, median 9)", {})], 9.5)])
line([(16.4 + S, 0.65), (16.4 + S, 1.25)], True, "arrow-q-numeric"); line([(16.4 + S, -0.65), (16.4 + S, -1.25)], True, "arrow-q-text")

box(16.4 + S, 2.65, 5.6, 2.8, "white", "numeric-features", [(1.1, [("Numeric features", B)], 11.5), (0.7, "one row per (user, candidate)", 9.5)])
for y, k, t, id_ in ((2.82, "raw", "P0: the 8 item columns", "nf-p0"), (2.27, "kg", "P1: P0 + 34 KG features", "nf-p1"), (1.72, "wiki", "P2: P0 + wiki similarity", "nf-p2")):
    chip(16.4 + S, y, 5.0, 0.46, k, id_, [(0, t, 9.5)])
box(16.4 + S, -2.65, 5.6, 2.8, "white", "text-prompt", [(1.1, [("Text prompt", B)], 11.5), (0.7, "last 8 competitions + shuffled candidates", 9.5)])
for y, k, t, id_ in ((-2.48, "raw", "P0: titles only", "tp-p0"), (-3.03, "kg", "P1: KG line + paths (300 chars)", "tp-p1"), (-3.58, "wiki", "P2: wiki text (300 chars)", "tp-p2")):
    chip(16.4 + S, y, 5.0, 0.46, k, id_, [(0, t, 9.5)])

box(22.1 + S, 2.65, 3.8, 2.0, "gb", "lightgbm", [(0.45, [("LightGBM LambdaRank", B)], 11.5), (0.0, [("trained", I), (", 3 seeds", {})], 9.5), (-0.35, "all 8,188 test questions", 9.5)])
box(22.1 + S, -2.65, 3.8, 2.0, "llm", "qwen", [(0.45, [("Qwen3-8B, zero-shot", B)], 11.5), (0.0, [("no training", I), (", temperature 0", {})], 9.5), (-0.35, "600 test questions", 9.5)])
box(26.55 + S, 2.65, 3.6, 1.4, "grey", "top3-ranking", [(0.17, [("Top-3 ranking", B)], 11.5), (-0.2, "sorted by score", 9.5)])
box(26.55 + S, -2.65, 3.6, 1.4, "grey", "top3-reasons", [(0.17, [("Top-3 + reasons", B)], 11.5), (-0.2, "omitted ones: MostPop order", 9.5)])
for y in (2.65, -2.65):
    line([(19.2 + S, y), (20.2 + S, y)], True, f"arrow-input-model-{y}"); line([(24.0 + S, y), (24.75 + S, y)], True, f"arrow-model-output-{y}")

line([(10.9 + S, 4.6), (22.1 + S, 4.6)], False, "train-line"); line([(22.1 + S, 4.6), (22.1 + S, 3.65)], True, "train-arrow")
out.append(f'<rect x="{X(16.4 + S - 1.15)}" y="{Y(4.6 + 0.14)}" width="{round(2.3 * K, 1)}" height="{round(0.28 * K, 1)}" fill="{LANE_F}"/>')
text(16.4 + S, 4.6, [("fits the ranker (once)", {"c": GREY})], 9)

W, H = round((27.6 - X0) * K, 1), round((Y1 + 4.75) * K, 1)
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">\n'
       f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="{GREY}"/></marker></defs>\n'
       f'<rect width="{W}" height="{H}" fill="white"/>\n' + "\n".join(out) + "\n</svg>\n")
p = Path(__file__).resolve().parent.parent / "report" / "figs" / "pipeline_v3.svg"
p.write_text(svg, encoding="utf-8"); print("wrote", p, f"{W}x{H}px")
