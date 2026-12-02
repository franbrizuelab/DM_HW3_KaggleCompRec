"""Extra figures (EDA + results) in docs/figures/extra/: SVG + PDF (+ a CSV "table view" with the plotted numbers for each).
Usage: python src/extra_figs.py [name ...]     (no argument = all)
Style follows the data-viz rules used for the README figures: white surface, hairline grid, thin marks, direct labels, text in ink colours
(never the series colour), method colours fixed across figures (KG blue, Wiki orange, raw metadata aqua, LLM violet, greys for baselines).
These are NOT yet used in the paper; docs/figures/extra/INDEX.md lists each figure, its takeaway and the space it would need.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import polars as pl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, AsOf, data_dir, parquet_dir  # noqa: E402

OUT = REPO / "docs" / "figures" / "extra"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#ececec", "#bdbdbd"
C = {"P0": "#00b894", "P1": "#257de0", "P2": "#f47230", "LLM": "#6a4ce2", "MostPop": "#8a8a8a", "Random": "#c4c4c4", "Oracle": "#4d4d4d"}
SEG = {"Featured": "#f2a600", "Research": "#ee7fac", "Playground": "#008a17"}
NAME = {"P0": "Raw metadata (P0)", "P1": "Knowledge graph (P1)", "P2": "LLM wiki (P2)", "MostPop": "MostPop", "Random": "Random", "Oracle": "No-user oracle"}
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": "white",
                     "axes.facecolor": "white", "svg.fonttype": "path", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8.5})
REG: dict = {}


def fig(name):
    def deco(f):
        REG[name] = f
        return f
    return deco


def save(f, name: str, table: pl.DataFrame, title: str | None = None, sub: str | None = None, top: float = 0.84):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "data").mkdir(exist_ok=True)
    if title:
        f.subplots_adjust(top=top)
        f.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", y=0.995)
    if sub:
        f.text(0.01, 0.945, sub, fontsize=8.5, color=INK2, ha="left", va="top")
    for ext in ("svg", "pdf", "png"):
        f.savefig(OUT / f"{name}.{ext}", dpi=140, bbox_inches="tight", facecolor="white")
    table.write_csv(OUT / "data" / f"{name}.csv")
    plt.close(f)
    print("wrote", name, flush=True)


def lab(ax, x, y, s, color=INK2, **kw):
    ax.text(x, y, s, color=color, fontsize=kw.pop("fontsize", 8.5), **kw)


def spread(ys: list[float], gap: float) -> list[float]:
    """Nudge label positions apart so neighbours are at least `gap` apart (keeps order)."""
    idx = sorted(range(len(ys)), key=lambda i: ys[i]); pos = [ys[i] for i in idx]
    for _ in range(50):
        moved = False
        for a, b in zip(range(len(pos) - 1), range(1, len(pos))):
            if pos[b] - pos[a] < gap:
                mid = (pos[a] + pos[b]) / 2; pos[a], pos[b] = mid - gap / 2, mid + gap / 2; moved = True
        if not moved:
            break
    out = [0.0] * len(ys)
    for k, i in enumerate(idx):
        out[i] = pos[k]
    return out


# ------------------------------------------------------------------------------------------------------------------------ data
def items() -> pl.DataFrame:
    return pl.read_parquet(parquet_dir() / "items.parquet").with_columns(pl.col("EnabledDate").dt.year().alias("year"))


def inter() -> pl.DataFrame:
    return pl.read_parquet(parquet_dir() / "interactions.parquet")


def feats(extra: tuple[str, ...] = ()) -> pl.DataFrame:
    F = data_dir() / "features"
    d = pl.concat([pl.read_parquet(F / f"p0_{s}.parquet").with_columns(pl.lit(s).alias("split")) for s in ("train", "val", "test")])
    for e in extra:
        d = d.join(pl.concat([pl.read_parquet(F / f"{e}_{s}.parquet") for s in ("train", "val", "test")]), on=["qid", "CompetitionId"], how="left")
    return d


# ======================================================================================================================== EDA
@fig("eda_launches_by_year")
def _():
    it = items().group_by("year", "HostSegmentTitle").len().sort("year")
    yrs = sorted(it["year"].unique().to_list()); f, ax = plt.subplots(figsize=(7.2, 3.4)); bot = np.zeros(len(yrs))
    for s in ("Featured", "Research", "Playground"):
        v = np.array([it.filter((pl.col("year") == y) & (pl.col("HostSegmentTitle") == s))["len"].sum() for y in yrs], float)
        ax.bar(yrs, v, bottom=bot, width=0.62, color=SEG[s], label=s, edgecolor="white", linewidth=1.5); bot += v
    for y, t in zip(yrs, bot):
        lab(ax, y, t + 1, f"{int(t)}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(yrs); ax.tick_params(axis="x", labelrotation=45); ax.set_ylabel("competitions launched"); ax.legend(ncol=3, loc="upper left"); ax.set_ylim(0, bot.max() * 1.15); ax.grid(axis="x", visible=False)
    save(f, "eda_launches_by_year", it, "681 item competitions by launch year and segment", "Featured, Research and Playground competitions that ended by the download date (2026-12-02).")


@fig("eda_user_history")
def _():
    n = inter().group_by("UserId").agg(pl.col("CompetitionId").n_unique().alias("k"))
    h = n.group_by("k").len().sort("k"); k = h["k"].to_numpy(); c = h["len"].to_numpy()
    f, ax = plt.subplots(figsize=(7.2, 3.4)); m = k <= 60
    ax.bar(k[m], c[m], width=0.8, color=[C["P1"] if x >= 3 else C["Random"] for x in k[m]]); ax.set_yscale("log")
    tot = n.height; el = int((n["k"] >= 3).sum())
    lab(ax, 3.6, c.max() * 0.55, f"eligible: at least 3 competitions\n{el:,} of {tot:,} users ({el / tot:.0%})", color=INK)
    ax.set_xlabel("item competitions joined by a user (clipped at 60)"); ax.set_ylabel("users (log scale)"); ax.grid(axis="x", visible=False)
    save(f, "eda_user_history", h, "Most users join very few competitions", "Number of distinct item competitions per user after cleaning; users with at least 3 are the ones we can personalise for.")


@fig("eda_popularity_longtail")
def _():
    j = inter().group_by("CompetitionId").agg(pl.col("UserId").n_unique().alias("n")).join(items().select(pl.col("Id").alias("CompetitionId"), "HostSegmentTitle"), on="CompetitionId").sort("n", descending=True)
    n = j["n"].to_numpy(); rank = np.arange(1, len(n) + 1); f, ax = plt.subplots(figsize=(7.2, 3.6))
    for s in SEG:
        m = (j["HostSegmentTitle"] == s).to_numpy(); ax.scatter(rank[m], n[m], s=22, color=SEG[s], edgecolor="white", linewidth=0.8, label=s, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("competition rank by users (log)"); ax.set_ylabel("users who joined (log)")
    top = max(1, round(0.05 * len(n))); share = n[:top].sum() / n.sum()
    lab(ax, 1.1, n.min() * 1.6, f"the top 5% of competitions ({top}) take {share:.0%} of all joins", color=INK)
    ax.legend(loc="upper right")
    save(f, "eda_popularity_longtail", j, "Popularity is a long tail", "Users per competition against popularity rank, coloured by segment. A few competitions draw most joins.")


@fig("eda_candidates_timeline")
def _():
    q = pl.concat([pl.read_parquet(data_dir() / "questions" / f"{s}.parquet").with_columns(pl.lit(s).alias("split")) for s in ("train", "val", "test")])
    g = q.group_by("snapshot", "split").agg(pl.col("CompetitionId").n_unique().alias("cands"), pl.col("qid").n_unique().alias("qs")).sort("snapshot")
    f, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    x = g["snapshot"].to_list()
    a1.bar(x, g["cands"].to_numpy(), width=24, color=C["Random"]); a1.axhline(10, color=INK2, lw=1); lab(a1, x[0], 16.2, "10 = threshold for reporting @5", va="bottom")
    a1.set_ylabel("candidates per snapshot"); a1.set_ylim(0, 19)
    a2.bar(x, g["qs"].to_numpy(), width=24, color=C["P1"]); a2.set_ylabel("questions per snapshot")
    for ax_ in (a1, a2):
        ax_.grid(axis="x", visible=False)
        for xs, t in ((g.filter(pl.col("split") == "val")["snapshot"].min(), "validation"), (g.filter(pl.col("split") == "test")["snapshot"].min(), "test")):
            ax_.axvline(xs, color=INK2, lw=1);
            if ax_ is a1:
                lab(ax_, xs, 17.6, (t + " ") if t == "validation" else (" " + t), ha="right" if t == "validation" else "left")
    save(f, "eda_candidates_timeline", g, "Few candidates per month, many users per question", "Open candidate competitions and questions per monthly snapshot; vertical lines mark where validation and test start.")


@fig("eda_grades_by_segment")
def _():
    d = feats().filter(pl.col("grade") > 0).group_by("segment", "grade").len()
    segs = {0: "Featured", 1: "Research", 2: "Playground"}; f, ax = plt.subplots(figsize=(7.2, 3.2))
    shades = {1: "#bcd7f7", 2: "#6aa7ea", 3: "#257de0"}; names = {1: "grade 1: joined, outside top 50% (or no rank)", 2: "grade 2: top 50%", 3: "grade 3: top 10%"}
    rows = []
    for i, s in enumerate((2, 1, 0)):
        t = d.filter(pl.col("segment") == s); tot = t["len"].sum(); left = 0.0
        for gr in (1, 2, 3):
            v = t.filter(pl.col("grade") == gr)["len"].sum() / tot; rows.append({"segment": segs[s], "grade": gr, "share": v, "n": int(tot)})
            ax.barh(i, v, left=left, height=0.55, color=shades[gr], edgecolor="white", linewidth=1.5, label=names[gr] if i == 0 else None)
            if v > 0.07:
                lab(ax, left + v / 2, i, f"{v:.0%}", color=INK, ha="center", va="center", fontsize=8.5)
            left += v
    ax.set_yticks(range(3), [f"{segs[s]} (n={int(d.filter(pl.col('segment') == s)['len'].sum()):,})" for s in (2, 1, 0)]); ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of joined (user, competition) pairs"); ax.legend(ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    save(f, "eda_grades_by_segment", pl.DataFrame(rows), "Relevance grades by segment", "Grade mix of joined (user, competition) pairs is similar across segments; grade 1 also holds joins with no private rank.")


@fig("eda_late_submissions")
def _():
    it = pl.read_parquet(parquet_dir() / "items.parquet").select(pl.col("Id").alias("CompetitionId"), "DeadlineDate", "EnabledDate")
    tm = pl.read_parquet(parquet_dir() / "Teams.parquet").select(pl.col("Id").alias("TeamId"), "CompetitionId").join(pl.read_parquet(parquet_dir() / "team_first_submit.parquet").select("TeamId", "FirstSubmitDate"), on="TeamId").join(it, on="CompetitionId")
    d = tm.with_columns(((pl.col("FirstSubmitDate") - pl.col("DeadlineDate")).dt.total_days()).alias("d"))
    late = (d["d"] > 0).mean(); pre = (tm["FirstSubmitDate"] < tm["EnabledDate"]).mean()
    h = d.filter((pl.col("d") >= -150) & (pl.col("d") <= 150)).with_columns((pl.col("d") // 5 * 5).alias("b")).group_by("b").len().sort("b")
    f, ax = plt.subplots(figsize=(7.2, 3.4)); b = h["b"].to_numpy()
    ax.bar(b, h["len"].to_numpy(), width=4.2, color=[C["P1"] if x <= 0 else C["P2"] for x in b])
    ax.axvline(0, color=INK, lw=1.2); lab(ax, 4, h["len"].max() * 0.9, f"{late:.1%} of teams first submit\nAFTER the deadline (dropped)", color=INK)
    lab(ax, -146, h["len"].max() * 0.9, "inside the competition (kept)", color=INK)
    ax.set_xlabel("days from the competition deadline to the team's first submission (5-day bins, clipped at +-150)"); ax.set_ylabel("teams"); ax.grid(axis="x", visible=False)
    save(f, "eda_late_submissions", h, "A quarter of 'participation' is late submissions", f"Teams' first submission vs the deadline. {late:.1%} of teams (25.6% of user-team pairs) first submit after the end; {pre:.2%} before launch.")


@fig("eda_attribute_coverage")
def _():
    kg = importlib.import_module("04_kg"); at = kg.item_attrs(AsOf(__import__("datetime").datetime(2100, 1, 1)))
    f, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.2)); rows = []
    for ax, col, title in ((a1, "dtype", "data type"), (a2, "mfam", "metric family")):
        v = at[col].value_counts().sort("count"); labels = v[col].to_list(); cnt = v["count"].to_numpy()
        cols = [C["Random"] if l in ("unknown", "other") else C["P1"] for l in labels]
        ax.barh(range(len(cnt)), cnt, color=cols, height=0.6); ax.set_yticks(range(len(cnt)), labels); ax.grid(axis="y", visible=False); ax.set_title(title, fontsize=10)
        for i, c_ in enumerate(cnt):
            lab(ax, c_ + 3, i, f"{c_} ({c_ / cnt.sum():.0%})", va="center", fontsize=8); rows += [{"attribute": col, "value": labels[i], "competitions": int(c_)}]
        ax.set_xlim(0, cnt.max() * 1.35)
    save(f, "eda_attribute_coverage", pl.DataFrame(rows), "How much of the KG can be filled in", "Hand-built mappings from tags, title keywords and metric names; grey = unknown or other (custom metrics).", top=0.76)


@fig("eda_cold_start_share")
def _():
    d = feats().with_columns(pl.col("snapshot").dt.year().alias("y"))
    g = d.group_by("y").agg((pl.col("teams_before") == 0).mean().alias("cand_cold")).join(d.filter(pl.col("grade") > 0).group_by("y").agg((pl.col("teams_before") == 0).mean().alias("joined_cold")), on="y").sort("y")
    ys = g["y"].to_numpy(); w = 0.36; f, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.bar(ys - w / 2, g["cand_cold"], width=w - 0.04, color=C["MostPop"], label="candidate rows with no team yet", edgecolor="white", linewidth=1)
    ax.bar(ys + w / 2, g["joined_cold"], width=w - 0.04, color=C["P1"], label="joined competitions with no team yet", edgecolor="white", linewidth=1)
    for y, a_, b_ in zip(ys, g["cand_cold"], g["joined_cold"]):
        lab(ax, y - w / 2, a_ + 0.01, f"{a_:.0%}", ha="center", fontsize=7.5); lab(ax, y + w / 2, b_ + 0.01, f"{b_:.0%}", ha="center", fontsize=7.5)
    ax.set_xticks(ys); ax.set_ylabel("share"); ax.set_ylim(0, 0.75); ax.legend(loc="upper left"); ax.grid(axis="x", visible=False)
    save(f, "eda_cold_start_share", g, "Cold start is real, but mostly for candidates users do not pick", "Per year: share of candidate rows with zero teams at the snapshot, and share of the competitions users actually joined that had zero teams.")


@fig("eda_join_timing")
def _():
    d = feats().with_columns((pl.col("days_since_launch") / (pl.col("days_since_launch") + pl.col("days_to_deadline"))).alias("el")).filter(pl.col("el").is_between(0, 1))
    bins = np.linspace(0, 1, 21); f, ax = plt.subplots(figsize=(7.2, 3.4)); rows = []
    for nm, m, col in (("all candidates", d["grade"] >= 0, C["MostPop"]), ("joined within 30 days", d["grade"] > 0, C["P1"])):
        h, _ = np.histogram(d.filter(m)["el"].to_numpy(), bins=bins); h = h / h.sum(); ax.step(bins[:-1], h, where="post", color=col, lw=2.2, label=nm)
        rows += [{"series": nm, "elapsed_from": a, "share": b} for a, b in zip(bins[:-1], h)]
    ax.set_xlabel("share of the competition's duration already elapsed at the snapshot"); ax.set_ylabel("share of rows"); ax.legend(loc="upper right"); ax.grid(axis="x", visible=False)
    save(f, "eda_join_timing", pl.DataFrame(rows), "When in a competition do people join?", "Distribution of competition age at the snapshot, for all candidate rows and for those that were joined in the next 30 days.")


@fig("eda_experience_vs_skill")
def _():
    x = inter().drop_nulls("Pct").sort("UserId", "FirstSubmitDate").with_columns(pl.col("CompetitionId").cum_count().over("UserId").add(1).alias("k"))
    b = x.with_columns(pl.col("k").cut([2, 5, 10, 20, 50], labels=["1-2", "3-5", "6-10", "11-20", "21-50", "51+"]).alias("bk")).group_by("bk").agg(pl.col("Pct").mean().alias("m"), pl.col("Pct").std().alias("s"), pl.len().alias("n"), (pl.col("Pct") <= 0.1).mean().alias("top10"))
    order = ["1-2", "3-5", "6-10", "11-20", "21-50", "51+"]; b = b.with_columns(pl.col("bk").cast(pl.Utf8)); b = pl.DataFrame([b.filter(pl.col("bk") == o).row(0, named=True) for o in order])
    f, ax = plt.subplots(figsize=(7.2, 3.4)); xs = range(len(order)); se = 1.96 * b["s"] / np.sqrt(b["n"])
    ax.errorbar(xs, b["m"], yerr=se, color=C["P1"], lw=2, marker="o", ms=6, mec="white", capsize=3)
    for i, (m_, n_) in enumerate(zip(b["m"], b["n"])):
        lab(ax, i, m_ + 0.012, f"{m_:.2f}", ha="center", color=INK); lab(ax, i, 0.02, f"n={n_:,}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(list(xs), order); ax.set_ylim(0, 0.62); ax.set_xlabel("order of the competition in the user's own history"); ax.set_ylabel("mean finish percentile (lower = better)"); ax.grid(axis="x", visible=False)
    save(f, "eda_experience_vs_skill", b, "Experience and results", "Mean private-leaderboard percentile of competitions by how many the user had joined before (selection effects apply: weaker users stop earlier).")



# ======================================================================================================================== RESULTS
BT = REPO / "results" / "backtest"
RES = REPO / "results"
MCOL = {"mostpop": C["MostPop"], "lambdarank_p0": C["P0"], "lambdarank_p1": C["P1"], "lambdarank_p2": C["P2"], "oracle_pop": C["Oracle"]}


@fig("res_per_window_lines")
def _():
    d = pl.concat([pl.read_csv(BT / "per_fold_s3.csv"), pl.read_csv(BT / "per_fold_s3t.csv")]).sort("fold")
    folds = sorted(d["fold"].unique().to_list()); lab_x = [f"{f[:4]} H{1 if f[5:] == '01' else 2}" for f in folds]; xs = np.arange(len(folds))
    f, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.axvspan(len(folds) - 1.5, len(folds) - 0.5, color="#f6f6f6", zorder=0)
    ser = (("oracle_pop", "no-user oracle", ":"), ("lambdarank_p2", "LLM wiki (P2)", "-"), ("lambdarank_p1", "Knowledge graph (P1)", "-"), ("lambdarank_p0", "Raw metadata (P0)", "-"), ("mostpop", "MostPop", "-"))
    ends = []
    for m, nm, ls in ser:
        y = np.array([d.filter((pl.col("fold") == fo) & (pl.col("method") == m))["ndcg3"][0] for fo in folds])
        ax.plot(xs, y, color=MCOL[m], lw=2 if m != "oracle_pop" else 1.4, ls=ls, marker="o" if m != "oracle_pop" else None, ms=6, mec="white", mew=1.2, label=nm, zorder=3); ends.append(y[-1])
    for (m, nm, ls), yy, y0 in zip(ser, spread(ends, 0.028), ends):
        lab(ax, xs[-1] + 0.2, yy, nm, va="center", fontsize=8.5)
    ax.set_xticks(xs, lab_x, rotation=35, ha="right"); ax.set_xlim(-0.3, len(folds) + 1.7); ax.set_ylabel("NDCG@3"); ax.grid(axis="x", visible=False)
    lab(ax, len(folds) - 1, ax.get_ylim()[1] - 0.004, "frozen test", ha="center", va="top", fontsize=8)
    save(f, "res_per_window_lines", d, "KG and wiki beat raw metadata in every window", "NDCG@3 of each method in each half-year backtest window (3 seeds). The shaded window is the frozen test window.", top=0.82)


@fig("res_forest_pairs")
def _():
    p = pl.read_csv(BT / "pairs_all10.csv"); nm = {"p0": "raw metadata", "p1": "KG", "p2": "wiki", "mostpop": "MostPop"}
    order = [("p1", "p0"), ("p2", "p0"), ("p2", "p1"), ("p0", "mostpop"), ("p1", "mostpop"), ("p2", "mostpop")]
    f, ax = plt.subplots(figsize=(7.2, 3.5)); rows = []
    for i, (a, b) in enumerate(order[::-1]):
        r = p.filter((pl.col("a") == a) & (pl.col("b") == b)).row(0, named=True); sig = r["CI_comp_lo"] > 0 or r["CI_comp_hi"] < 0
        ax.plot([r["CI_comp_lo"], r["CI_comp_hi"]], [i, i], color=C["P1"] if sig else AXIS, lw=2.2, zorder=2)
        ax.plot(r["diff"], i, "o", ms=8, color=C["P1"] if sig else INK2, mec="white", mew=1.5, zorder=3)
        lab(ax, 0.215, i, f"{r['diff']:+.3f}   {r['folds_a_wins']}/{r['folds']} windows", va="center", color=INK); rows.append(r)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(6), [f"{nm[a]} minus {nm[b]}" for a, b in order[::-1]]); ax.set_xlim(-0.05, 0.36); ax.grid(axis="y", visible=False)
    ax.set_xlabel("difference in NDCG@3, 95% CI resampling competitions (168 clusters)")
    save(f, "res_forest_pairs", pl.DataFrame(rows), "Both structured inputs beat raw metadata; wiki vs KG is a tie", "Pairwise differences over the ten-window backtest. Blue = interval excludes zero.")


@fig("res_slices_forest")
def _():
    s = pl.read_csv(RES / "slices.csv").filter(pl.col("protocol") == "backtest, 10 windows")
    nm = {"hist_3_5": "users with 3-5 past competitions", "hist_gt10": "users with more than 10", "novel_dtype": "data type the user never tried", "playground": "Playground",
          "featured_research": "Featured + Research", "novel_host": "host the user never entered"}
    order = ["hist_3_5", "hist_gt10", "featured_research", "playground", "novel_host", "novel_dtype"]
    f, ax = plt.subplots(figsize=(7.4, 3.9)); rows = []
    for i, k in enumerate(order[::-1]):
        r = s.filter(pl.col("slice") == k).row(0, named=True)
        for off, key, col in ((0.14, "P1-P0", C["P1"]), (-0.14, "P2-P0", C["P2"])):
            ax.plot([r[key + "_lo"], r[key + "_hi"]], [i + off] * 2, color=col, lw=2.2, zorder=2); ax.plot(r[key], i + off, "o", ms=7.5, color=col, mec="white", mew=1.3, zorder=3)
        rows.append(r)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(6), [f"{nm[k]}  (n={int(s.filter(pl.col('slice') == k)['questions'][0]):,})" for k in order[::-1]]); ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.16, 0.62); ax.set_xlabel("NDCG@3 minus raw metadata, 95% CI resampling competitions")
    lab(ax, 0.61, 5.35, "Playground: 38 competitions,\ninterval is wide", ha="right", va="top", fontsize=7.5)
    ax.plot([], [], "o", color=C["P1"], label="knowledge graph (P1)"); ax.plot([], [], "o", color=C["P2"], label="LLM wiki (P2)"); ax.legend(loc="lower right")
    save(f, "res_slices_forest", pl.DataFrame(rows), "Where structure helps, and where it hurts", "Gain over raw metadata by slice (pooled backtest). Left of the line is a loss: unfamiliar data types.", top=0.82)


@fig("res_ablation")
def _():
    a = pl.read_csv(RES / "ablation_kg.csv"); groups = ["dtype", "mfam", "metric", "host", "segment", "tags", "team", "user", "rband"]
    gl = {"dtype": "data type", "mfam": "metric family", "metric": "metric", "host": "host", "segment": "segment", "tags": "tag paths", "team": "teammates", "user": "user skill / activity", "rband": "reward band"}
    add = {g: a.filter(pl.col("config") == f"P0_plus_{g}").row(0, named=True) for g in groups}; drop = {g: a.filter(pl.col("config") == f"P1_minus_{g}").row(0, named=True) for g in groups}
    order = sorted(groups, key=lambda g: add[g]["vsP0"]); f, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.8), sharey=True); rows = []
    for ax, dd, key, col, ttl, sign in ((a1, add, "vsP0", C["P1"], "adding one group to raw metadata", 1), (a2, drop, "vsP1", C["P1"], "removing one group from the full KG", -1)):
        for i, g in enumerate(order):
            r = dd[g]; lo, hi = (r[key + "_lo"], r[key + "_hi"]) if sign == 1 else (-r[key + "_hi"], -r[key + "_lo"]); v = sign * r[key]
            ax.plot([lo, hi], [i, i], color=col, lw=2, zorder=2); ax.plot(v, i, "o", ms=7, color=col, mec="white", mew=1.2, zorder=3)
            rows.append({"panel": ttl, "group": g, "effect": v, "lo": lo, "hi": hi})
        ax.axvline(0, color=INK, lw=1); ax.set_title(ttl, fontsize=9.5); ax.grid(axis="y", visible=False)
    a1.set_yticks(range(len(order)), [gl[g] for g in order]); a1.set_xlabel("gain in NDCG@3"); a2.set_xlabel("NDCG@3 lost when the group is removed")
    save(f, "res_ablation", pl.DataFrame(rows), "No single KG feature group carries the gain", "22 ablation runs over the backtest (1 seed); whiskers are 95% CIs over competitions and most include zero.", top=0.80)


@fig("res_leak_demo")
def _():
    import json
    d = json.load(open(RES / "leak_demo.json")); A, B = d["A_only_val_leaks"], d["B_leak_everywhere"]
    rows = [{"model": k, "clean": A[k]["clean"], "leaky": B[k]["leaky"]} for k in ("P0 raw metadata", "P1 KG")]
    f, ax = plt.subplots(figsize=(7.0, 3.6)); w = 0.32
    for i, r in enumerate(rows):
        for off, key, col, nm in ((-w / 2, "clean", C["P1"], "features built with asof(s): clean"), (w / 2, "leaky", C["P2"], "features built with cutoff s+30 days: leaky")):
            ax.bar(i + off, r[key], width=w - 0.03, color=col, edgecolor="white", label=nm if i == 0 else None); ax.text(i + off, r[key] + 0.02, f"{r[key]:.3f}", ha="center", va="bottom", color=INK, fontweight="bold", fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=5)
    ax.axhline(0.764, color=INK2, lw=1.2, zorder=1); ax.text(0.5, 0.80, "oracle with no user information: 0.764", ha="center", va="bottom", fontsize=8, color=INK2, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xticks(range(2), ["raw metadata (P0)", "knowledge graph (P1)"]); ax.set_ylim(0, 1.12); ax.set_ylabel("validation NDCG@3"); ax.grid(axis="x", visible=False); ax.legend(loc="upper left")
    save(f, "res_leak_demo", pl.DataFrame(rows), "Why every feature goes through asof(s)", "A pipeline that leaks the next 30 days into its features: the KG ranker looks almost perfect, raw metadata barely moves.")


@fig("res_skill_test")
def _():
    t = pl.read_csv(RES / "skill_test.csv"); nm = {"user_mean": "user's mean past percentile", "user_dtype_mean": "user's mean in this data type", "P0": "raw metadata ranker", "P1 (KG)": "KG ranker", "P2 (Wiki)": "wiki ranker", "P1+P2": "KG + wiki ranker"}
    col = {"user_mean": C["MostPop"], "user_dtype_mean": C["MostPop"], "P0": C["P0"], "P1 (KG)": C["P1"], "P2 (Wiki)": C["P2"], "P1+P2": C["P1"]}
    t = t.sort("Spearman"); f, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, r in enumerate(t.to_dicts()):
        ax.plot([r["S_lo"], r["S_hi"]], [i, i], color=col[r["model"]], lw=2.2); ax.plot(r["Spearman"], i, "o", ms=8, color=col[r["model"]], mec="white", mew=1.5); lab(ax, r["S_hi"] + 0.01, i, f"{r['Spearman']:.3f}", va="center", color=INK)
    ax.set_yticks(range(t.height), [nm[m] for m in t["model"]]); ax.set_xlim(0, 0.47); ax.set_xlabel("Spearman correlation with the true finish percentile (95% CI over competitions)"); ax.grid(axis="y", visible=False)
    save(f, "res_skill_test", t, "Skill is mostly general", "Predicting how well a user finishes in a competition they did join: the KG adds only a little over the user's average.")


@fig("res_test_by_month")
def _():
    d = pl.read_csv(RES / "per_snapshot_test.csv").sort("snapshot"); xs = np.arange(d.height); lab_x = [s_[:7] for s_ in d["snapshot"].to_list()]
    f, ax = plt.subplots(figsize=(7.2, 3.7)); ser = (("oracle_pop", "no-user oracle", C["Oracle"], ":"), ("lambdarank_p2_final", "LLM wiki (P2)", C["P2"], "-"), ("lambdarank_p1_final", "Knowledge graph (P1)", C["P1"], "-"), ("lambdarank_p0_final", "Raw metadata (P0)", C["P0"], "-"), ("mostpop", "MostPop", C["MostPop"], "-"))
    for col, nm, c, ls in ser:
        ax.plot(xs, d[col], color=c, lw=2 if ls == "-" else 1.4, ls=ls, marker="o" if ls == "-" else None, ms=6, mec="white", mew=1.2, zorder=3)
    for (col, nm, c, ls), yy in zip(ser, spread([d[col][-1] for col, *_ in ser], 0.032)):
        lab(ax, xs[-1] + 0.15, yy, nm, va="center", fontsize=8.5)
    ax.set_xticks(xs, lab_x); ax.set_xlim(-0.2, d.height + 1.5); ax.set_ylabel("NDCG@3"); ax.grid(axis="x", visible=False)
    save(f, "res_test_by_month", d, "The frozen test window, month by month", "NDCG@3 per snapshot. Sep 2025 is hard for everyone; from Oct the methods converge.")


def cold_table() -> pl.DataFrame:
    """NDCG@3 per bucket of the JOINED competition's prior teams, pooled 10-window backtest (question counts restricted to those windows)."""
    from metrics import bootstrap_diff_by, cluster_keys, per_question
    sc = pl.concat([pl.read_parquet(f) for t in ("_s3", "_s3t") for f in sorted(BT.glob(f"scores_*{t}.parquet"))])
    p0 = feats().filter(pl.col("grade") > 0).sort(["qid", "grade"], descending=[False, True]).group_by("qid", maintain_order=True).first().select("qid", "teams_before")
    bucket = p0.with_columns(pl.when(pl.col("teams_before") == 0).then(pl.lit("no team yet")).when(pl.col("teams_before") < 100).then(pl.lit("1-99 teams")).otherwise(pl.lit("100+ teams")).alias("b")).select("qid", "b")
    runs = {m: sc.filter(pl.col("method") == m).select("qid", "CompetitionId", "grade", "score") for m in ("mostpop", "lambdarank_p0", "lambdarank_p1", "lambdarank_p2")}
    in_bt = runs["mostpop"].select("qid").unique()
    key = cluster_keys(runs["mostpop"].select("qid", "CompetitionId", "grade")); rows = []
    for bk in ["no team yet", "1-99 teams", "100+ teams"]:
        ids = bucket.filter(pl.col("b") == bk).join(in_bt, on="qid")["qid"]; sub = {m: d.filter(pl.col("qid").is_in(ids.implode())) for m, d in runs.items()}
        r = {"bucket": bk, "questions": int(ids.n_unique())}
        for m, d in sub.items():
            r[m] = float(per_question(d, 3)["ndcg"].mean())
        for m in ("lambdarank_p1", "lambdarank_p2"):
            bb = bootstrap_diff_by(sub[m], sub["lambdarank_p0"], key, "cluster", 3); r[m + "_minus_p0"], r[m + "_lo"], r[m + "_hi"] = bb["diff"], bb["ci_lo"], bb["ci_hi"]
        rows.append(r)
    return pl.DataFrame(rows)


@fig("res_cold_start_buckets")
def _():
    T = cold_table(); order = ["no team yet", "1-99 teams", "100+ teams"]; f, ax = plt.subplots(figsize=(7.4, 3.8)); w = 0.2
    for j, (m, nm) in enumerate((("mostpop", "MostPop"), ("lambdarank_p0", "Raw metadata (P0)"), ("lambdarank_p1", "Knowledge graph (P1)"), ("lambdarank_p2", "LLM wiki (P2)"))):
        x = np.arange(3) + (j - 1.5) * w
        ax.bar(x, [T.filter(pl.col("bucket") == b)[m][0] for b in order], width=w - 0.025, color=MCOL[m], edgecolor="white", label=nm)
        for xi, b in zip(x, order):
            lab(ax, xi, T.filter(pl.col("bucket") == b)[m][0] + 0.01, f"{T.filter(pl.col('bucket') == b)[m][0]:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(3), [f"{b}\n(n={int(T.filter(pl.col('bucket') == b)['questions'][0]):,})" for b in order]); ax.set_ylabel("NDCG@3"); ax.set_ylim(0, 0.95); ax.grid(axis="x", visible=False); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax.set_xlabel("teams already in the competition that the user joined (at the snapshot)")
    save(f, "res_cold_start_buckets", T, "Does structure help brand-new competitions?", "Questions grouped by how many teams the JOINED competition already had at the snapshot; pooled 10-window backtest (67,613 questions). Structure roughly doubles NDCG@3 for brand-new competitions.", top=0.82)


@fig("res_cost_accuracy")
def _():
    import time
    from datetime import datetime  # noqa: F401
    feat = importlib.import_module("06_features"); kgm = importlib.import_module("04_kg")
    q = pl.read_parquet(data_dir() / "questions" / "test.parquet"); nq = q["qid"].n_unique(); t = {}
    t0 = time.time(); feat.p0(q); t["p0"] = (time.time() - t0) / nq
    t0 = time.time(); kgm.build(q); t["kg"] = (time.time() - t0) / nq
    t0 = time.time(); feat.wiki(q); t["wiki"] = (time.time() - t0) / nq
    import lightgbm as lgb
    F = data_dir() / "features"; te = pl.read_parquet(F / "p0_test.parquet").join(pl.read_parquet(F / "kg_test.parquet"), on=["qid", "CompetitionId"]).join(pl.read_parquet(F / "wiki_test.parquet"), on=["qid", "CompetitionId"])
    tr = pl.read_parquet(F / "p0_train.parquet").join(pl.read_parquet(F / "kg_train.parquet"), on=["qid", "CompetitionId"]).join(pl.read_parquet(F / "wiki_train.parquet"), on=["qid", "CompetitionId"]).sort("qid", "CompetitionId")
    skip = {"qid", "UserId", "snapshot", "CompetitionId", "grade", "Metric", "metric_code"}
    pred = {}
    for nm, cols in (("p0", lambda c: not c.startswith(("kg_", "wiki_"))), ("p1", lambda c: not c.startswith("wiki_")), ("p2", lambda c: not c.startswith("kg_"))):
        fs = [c for c in tr.columns if c not in skip and cols(c)]; g = tr.group_by("qid", maintain_order=True).len()["len"].to_numpy()
        m = lgb.train(dict(objective="lambdarank", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, verbose=-1, num_threads=6), lgb.Dataset(tr.select(fs).to_numpy(), tr["grade"].to_numpy(), group=g), 120)
        X = te.select(fs).to_numpy(); t0 = time.time(); m.predict(X); pred[nm] = (time.time() - t0) / nq
    serve = {"MostPop": 1e-6, "P0": t["p0"] + pred["p0"], "P1": t["p0"] + t["kg"] + pred["p1"], "P2": t["p0"] + t["wiki"] + pred["p2"]}
    acc = {"MostPop": 0.491, "P0": 0.578, "P1": 0.609, "P2": 0.608, "LLM names": 0.395, "LLM wiki": 0.382, "LLM KG": 0.373}   # frozen test, the same 600 questions
    llm_s = 0.166
    f, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    build = {"MostPop": 0.5, "P0": 0.5, "P1": 2, "P2": 2358 + 7.5 + 32, "LLM names": 0.5, "LLM wiki": 2358 + 7.5, "LLM KG": 2}
    cl = {"MostPop": C["MostPop"], "P0": C["P0"], "P1": C["P1"], "P2": C["P2"], "LLM names": C["LLM"], "LLM wiki": C["LLM"], "LLM KG": C["LLM"]}
    side = {"P1": "left", "P2": "right"}
    for k, y in acc.items():
        a1.scatter(build[k], y, s=64, color=cl[k], edgecolor="white", linewidth=1.3, zorder=3); lab(a1, build[k] * 1.3, y, k, va="center", fontsize=8.5)
        sx = serve.get(k, llm_s); a2.scatter(sx, y, s=64, color=cl[k], edgecolor="white", linewidth=1.3, zorder=3)
        if side.get(k) == "left":
            lab(a2, sx / 1.3, y, k, va="center", ha="right", fontsize=8.5)
        else:
            lab(a2, sx * 1.3, y, k, va="center", fontsize=8.5)
    a1.set_xscale("log"); a2.set_xscale("log"); a1.set_xlim(0.3, 4e4); a2.set_xlim(2e-7, 60)
    a1.set_xlabel("one-time build seconds (log scale)"); a2.set_xlabel("serving seconds per question (log scale)"); a1.set_ylabel("NDCG@3 (frozen test, same 600 questions)")
    a1.set_title("build once (left edge = nothing to build)", fontsize=9.5); a2.set_title("serve one question (LLM: rented L40S; about 7 s locally, estimate)", fontsize=9.5)
    rows = [{"method": k, "ndcg3_600q": acc[k], "build_s": build[k], "serve_s_per_q": serve.get(k, llm_s)} for k in acc]
    save(f, "res_cost_accuracy", pl.DataFrame(rows), "What each method costs", "Accuracy against one-time build time (left) and per-question serving time (right). The LLM is the slowest to serve and the least accurate of the learned methods.", top=0.80)
    print("measured seconds/question:", {k: f"{v:.2e}" for k, v in {**t, **{'predict_' + k: v for k, v in pred.items()}}.items()})



@fig("res_ext_methods")
def _():
    t = pl.read_csv(RES / "ext_methods_pre_freeze_9.csv"); b = pl.read_csv(RES / "ext_by_cold_bucket.csv")
    LW = "#f2a600"   # lightweight interaction-based family
    fam = {"P0": C["P0"], "P1": C["P1"], "P2": C["P2"], "PALL": INK, "P3": LW, "P3+M": LW, "P0+K": LW, "P0+M": LW, "P0+V": LW, "TrendPop7": LW, "TrendPop14": LW, "ItemKNN_cos": LW, "ItemKNN_cooc": LW}
    nm = {"P0": "raw metadata (P0)", "P1": "knowledge graph (P1)", "P2": "LLM wiki (P2)", "PALL": "everything (PALL)", "P3": "raw + velocity + ItemKNN (P3)", "P3+M": "P3 + attribute Markov", "P0+K": "raw + ItemKNN", "P0+M": "raw + attribute Markov", "P0+V": "raw + join velocity", "TrendPop7": "TrendPop (joins in last 7 days)", "TrendPop14": "TrendPop (last 14 days)", "ItemKNN_cos": "ItemKNN cosine (standalone)", "ItemKNN_cooc": "ItemKNN co-occurrence"}
    t = t.filter(pl.col("config").is_in(list(nm))).sort("NDCG@3")
    f, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, r in enumerate(t.to_dicts()):
        c = fam[r["config"]]; lo, hi = (r["vsP0_lo"], r["vsP0_hi"]) if r["vsP0"] is not None else (None, None)
        a1.plot(r["NDCG@3"], i, "o", ms=8, color=c, mec="white", mew=1.4, zorder=3); lab(a1, r["NDCG@3"] + 0.004, i, f"{r['NDCG@3']:.3f}", va="center", color=INK, fontsize=8)
    a1.set_yticks(range(t.height), [nm[c] for c in t["config"]]); a1.set_xlim(0.50, 0.67); a1.set_xlabel("pooled NDCG@3, 9 pre-freeze windows (3 seeds)"); a1.grid(axis="y", visible=True); a1.set_title("all methods", fontsize=9.5)
    a1.plot([], [], "o", color=LW, label="lightweight interaction-based"); a1.plot([], [], "o", color=C["P1"], label="KG / wiki / raw metadata ranker"); a1.legend(loc="lower right")
    show = ["P0", "P1", "P2", "P3", "P0+M", "TrendPop7", "PALL"]; cols = ["1_no team yet", "2_1-99 teams", "3_100+ teams"]; lab_c = ["no team yet\n(7,419 q)", "1-99 teams\n(5,710 q)", "100+ teams\n(54,484 q)"]
    short = {"P0": "raw metadata", "P1": "KG", "P2": "wiki", "P3": "velocity + ItemKNN", "P0+M": "raw + Markov", "TrendPop7": "TrendPop", "PALL": "everything"}
    ys = {}
    for c in show:
        y = [b.filter(pl.col("config") == c)[k][0] for k in cols]; ys[c] = y
        a2.plot(range(3), y, color=fam[c], lw=2, marker="o", ms=7, mec="white", mew=1.2, zorder=3)
    for c, yy in zip(show, spread([ys[c][2] for c in show], 0.026)):
        lab(a2, 2.1, yy, short[c], va="center", fontsize=8, color=INK2)
    a2.set_xticks(range(3), lab_c); a2.set_xlim(-0.2, 3.4); a2.set_ylabel("NDCG@3"); a2.set_title("by how many teams the joined competition already had", fontsize=9.5); a2.grid(axis="x", visible=False)
    save(f, "res_ext_methods", t, "Interaction signals win where history exists, structure wins where it does not", "Post-freeze, exploratory. Left: pooled NDCG@3. Right: split by the joined competition's prior teams; the best single input flips from KG/wiki (cold) to velocity + ItemKNN (warm).", top=0.80)


if __name__ == "__main__":
    names = sys.argv[1:] or list(REG)
    for n in names:
        REG[n]()
