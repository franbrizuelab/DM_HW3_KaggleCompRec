"""Paper-sized versions of the figures actually used in report/main.tex -> report/figs/*.pdf (+ PNG previews next to them).
Drawn at the exact ACL column width (3.0 in) with 6.5-7 pt fonts and no title (the LaTeX caption carries it).
Usage: python src/paper_figs.py [name ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import polars as pl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import extra_figs as E  # noqa: E402
from extra_figs import AXIS, C, GRID, INK, INK2, RES, REPO, spread  # noqa: E402

OUT = REPO / "report" / "figs"
W = 3.0
mpl.rcParams.update({"font.size": 6.8, "axes.titlesize": 7, "axes.labelsize": 6.8, "xtick.labelsize": 6.3, "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "grid.linewidth": 0.5})
REG: dict = {}


def fig(name):
    def deco(f):
        REG[name] = f
        return f
    return deco


def save(f, name):
    OUT.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    f.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, facecolor="white", dpi=200)
    plt.close(f); print("wrote", name, flush=True)


def t(ax, x, y, s, **kw):
    ax.text(x, y, s, color=kw.pop("color", INK2), fontsize=kw.pop("fontsize", 6.2), **kw)


@fig("cold")
def _():
    T = E.cold_table(); order = ["no team yet", "1-99 teams", "100+ teams"]; f, ax = plt.subplots(figsize=(W, 1.95)); w = 0.2
    for j, (m, nm) in enumerate((("mostpop", "MostPop"), ("lambdarank_p0", "raw"), ("lambdarank_p1", "KG"), ("lambdarank_p2", "wiki"))):
        x = np.arange(3) + (j - 1.5) * w; v = [T.filter(pl.col("bucket") == b)[m][0] for b in order]
        ax.bar(x, v, width=w - 0.03, color=E.MCOL[m], edgecolor="white", linewidth=0.8, label=nm)
        for xi, vi in zip(x, v):
            t(ax, xi, vi + 0.012, f"{vi:.2f}", ha="center", fontsize=5.0, color=INK)
    ax.set_xticks(range(3), [f"{b}\n(n={int(T.filter(pl.col('bucket') == b)['questions'][0]):,})" for b in order]); ax.set_ylabel("NDCG@3"); ax.set_ylim(0, 0.95); ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=0.9, columnspacing=0.9, handletextpad=0.4)
    save(f, "cold")


@fig("forest")
def _():
    p = pl.read_csv(E.BT / "pairs_all10.csv"); nm = {"p0": "raw", "p1": "KG", "p2": "wiki", "mostpop": "MostPop"}
    order = [("p1", "p0"), ("p2", "p0"), ("p2", "p1"), ("p0", "mostpop"), ("p1", "mostpop"), ("p2", "mostpop")]; f, ax = plt.subplots(figsize=(W, 1.75))
    for i, (a, b) in enumerate(order[::-1]):
        r = p.filter((pl.col("a") == a) & (pl.col("b") == b)).row(0, named=True); sig = r["CI_comp_lo"] > 0 or r["CI_comp_hi"] < 0; col = C["P1"] if sig else AXIS
        ax.plot([r["CI_comp_lo"], r["CI_comp_hi"]], [i, i], color=col, lw=1.6, zorder=2); ax.plot(r["diff"], i, "o", ms=4.6, color=C["P1"] if sig else INK2, mec="white", mew=0.8, zorder=3)
        t(ax, 0.175, i, f"{r['diff']:+.3f}  {r['folds_a_wins']}/{r['folds']}", va="center", color=INK, fontsize=6)
    ax.axvline(0, color=INK, lw=0.8); ax.set_yticks(range(6), [f"{nm[a]} $-$ {nm[b]}" for a, b in order[::-1]]); ax.set_xlim(-0.04, 0.30); ax.set_xticks([0, 0.05, 0.1, 0.15]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("$\\Delta$NDCG@3, 95% CI over competitions"); t(ax, 0.175, 5.65, "$\\Delta$  windows won", fontsize=5.8)
    save(f, "forest")


@fig("slices")
def _():
    s = pl.read_csv(RES / "slices.csv").filter(pl.col("protocol") == "backtest, 10 windows")
    nm = {"hist_3_5": "3-5 past comps.", "hist_gt10": ">10 past comps.", "featured_research": "Featured+Research", "playground": "Playground", "novel_host": "new host", "novel_dtype": "new data type"}
    order = ["hist_3_5", "hist_gt10", "featured_research", "playground", "novel_host", "novel_dtype"]; f, ax = plt.subplots(figsize=(W, 2.05))
    for i, k in enumerate(order[::-1]):
        r = s.filter(pl.col("slice") == k).row(0, named=True)
        for off, key, col in ((0.15, "P1-P0", C["P1"]), (-0.15, "P2-P0", C["P2"])):
            ax.plot([r[key + "_lo"], r[key + "_hi"]], [i + off] * 2, color=col, lw=1.5, zorder=2); ax.plot(r[key], i + off, "o", ms=4.3, color=col, mec="white", mew=0.7, zorder=3)
    ax.axvline(0, color=INK, lw=0.8); ax.set_yticks(range(6), [f"{nm[k]} ({int(s.filter(pl.col('slice') == k)['questions'][0]) / 1000:.1f}k)" for k in order[::-1]]); ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.16, 0.56); ax.set_xlabel("NDCG@3 minus raw metadata (95% CI)")
    ax.plot([], [], "o", color=C["P1"], ms=4, label="KG"); ax.plot([], [], "o", color=C["P2"], ms=4, label="wiki"); ax.legend(loc="lower right", handletextpad=0.2)
    save(f, "slices")


@fig("cost")
def _():
    d = pl.read_csv(E.OUT / "data" / "res_cost_accuracy.csv").to_dicts(); cl = {"MostPop": C["MostPop"], "P0": C["P0"], "P1": C["P1"], "P2": C["P2"], "LLM names": C["LLM"], "LLM wiki": C["LLM"], "LLM KG": C["LLM"]}
    f, ax = plt.subplots(figsize=(W, 2.1))
    for r in d:
        ax.scatter(r["serve_s_per_q"], r["ndcg3_600q"], s=24, color=cl[r["method"]], edgecolor="white", linewidth=0.7, zorder=3)
    y = {r["method"]: r["ndcg3_600q"] for r in d}; x = {r["method"]: r["serve_s_per_q"] for r in d}
    t(ax, x["MostPop"] * 1.5, y["MostPop"], "MostPop (nothing to build)", va="center")
    t(ax, x["P0"] / 1.4, y["P0"], "raw metadata", va="center", ha="right")
    t(ax, x["P1"] / 1.5, y["P1"] + 0.008, "KG (build 2 s)", va="center", ha="right")
    t(ax, x["P2"] * 1.5, y["P2"] - 0.004, "wiki (build 40 min)", va="center", ha="left")
    t(ax, x["LLM names"] / 1.6, 0.382, "LLM, 3 prompt variants\n(no build; 166 ms on a rented L40S)", va="center", ha="right")
    ax.set_xscale("log"); ax.set_xlim(4e-7, 3); ax.set_ylim(0.34, 0.66); ax.set_xlabel("serving seconds per question (log scale)"); ax.set_ylabel("NDCG@3")
    save(f, "cost")


@fig("leak")
def _():
    d = json.load(open(RES / "leak_demo.json")); A, B = d["A_only_val_leaks"], d["B_leak_everywhere"]
    rows = [{"model": k, "clean": A[k]["clean"], "leaky": B[k]["leaky"]} for k in ("P0 raw metadata", "P1 KG")]; f, ax = plt.subplots(figsize=(W, 1.6)); w = 0.3
    for i, r in enumerate(rows):
        for off, key, col, tc in ((-w / 2, "clean", C["P1"], "white"), (w / 2, "leaky", C["P2"], INK)):
            ax.bar(i + off, r[key], width=w - 0.03, color=col, edgecolor="white", label=("features via asof(s)" if key == "clean" else "cutoff s+30 days (leaky)") if i == 0 else None)
            ax.text(i + off, 0.04, f"{r[key]:.3f}", ha="center", va="bottom", fontsize=6.3, color=tc, fontweight="bold", rotation=90)
    ax.axhline(0.764, color=INK2, lw=0.8, zorder=1); ax.text(1.62, 0.79, "no-user\noracle 0.764", ha="left", va="bottom", fontsize=5.8, color=INK2)
    ax.set_xticks(range(2), ["raw (P0)", "KG (P1)"]); ax.set_xlim(-0.5, 2.05); ax.set_ylim(0, 1.12); ax.set_ylabel("val. NDCG@3"); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=1, handlelength=0.9, handletextpad=0.4, bbox_to_anchor=(0.0, 1.04))
    save(f, "leak")


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(REG)):
        REG[n]()
