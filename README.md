# Which Kaggle competition should you enter next?

**Knowledge graph vs. LLM wiki vs. raw metadata for cold-start competition recommendation**
NYCU Data Mining, HW3 · **Group 13** · work in progress · deadline 2026-12-14

> **Status (2026-12-02): all experiments are finished, including the single frozen test run (settings tagged `frozen-2026-12-02` before it). What remains is writing: a bibliography check, the ethics statement, polishing and slides.**
> [Plan and timeline](PLAN.md) · [Paper draft source](report/main.tex) · spec: course handout (not in this repo)

## TL;DR

| | |
|---|---|
| **Goal** | Tell an experienced Kaggler which open Kaggle competition to enter next: one they will actually join and finish well in (top half of the leaderboard, ideally the top 10%). |
| **Input** | The user's past competitions (results, teammates) plus what is known when a new competition launches: title, metric, tags, host, reward. A new competition has no results or participants yet. |
| **Output** | A ranked shortlist of the currently open competitions (we score the top 3). The LLM version adds a one-line reason for each pick. |
| **Methods** | Describe each competition three ways: a plain table (**raw metadata**), a **knowledge graph** linking competitions, metrics, data types, hosts and users, or a **wiki page** written by a local LLM. Feed each to the same ranker (LightGBM) and to an LLM reranker (Qwen3-8B), and compare with simple baselines (random, most popular, content similarity). A strict time split means no model ever sees the future. |
| **Expectations** | The knowledge graph should help most for users with little history and for unfamiliar data types, at some build cost. Honest caveat: popularity already predicts most joins, so the gain may be small or absent. Either answer is reported with confidence intervals. |
| **So far** | Across a 10-window rolling backtest (168 competitions, including the frozen Jul-Dec 2025 test window) both the **knowledge graph** and the **wiki** features beat raw metadata in **every** window (NDCG@3 0.614 and 0.621 vs 0.558), and the wiki is not distinguishable from the graph. On the frozen test window alone the same ordering holds (0.566 / 0.565 vs 0.527) but 27 competitions are too few for the intervals to exclude zero. A zero-shot 8B LLM reranker stays far below the trained ranker, and structure does _not_ help for data types the user has never tried. |

## The question

Experienced Kagglers have one to three months to spend and many open competitions to choose from. Every new competition arrives with **no interaction history**, so collaborative filtering cannot score it. Only launch-time information exists: title, metric, tags, host, reward, and the user's own past results.

**Research question.** For brand-new competitions, does structuring [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle) into a **knowledge graph (KG)** rank better than **raw metadata** or an **LLM-written wiki**, and what does each cost?

The same ranker (LightGBM LambdaRank) and the same candidates are used for every representation; only the input representation changes. A local LLM reranker (Qwen3-8B) is a second track.

## Task in one picture

```mermaid
flowchart LR
    S["Snapshot date s<br/>(1st of each month)"] --> C["Candidates<br/>open item competitions,<br/>deadline ≥ s+21 days,<br/>not yet joined"]
    U["User u<br/>≥ 3 past competitions"] --> Q["Question: rank the candidates"]
    C --> Q
    Q --> L["Label, 30 days later<br/>grade 0: not joined<br/>1: joined<br/>2: top 50%<br/>3: top 10% of private LB"]
    Q --> M["Metric: NDCG@3<br/>(median ≈ 8 candidates)"]
```

Everything a model sees is built by `asof(s)`, which returns only rows dated **before** `s` and hides the final rank of any competition not yet ended. Leakage is tested ([`tests/test_leakage.py`](tests/test_leakage.py)).

## Pipeline

```mermaid
flowchart LR
    MK[("Meta Kaggle<br/>7 tables")] --> AS["asof(s)<br/>time filter"]
    AS --> P0["P0 raw metadata"]
    AS --> P1["P1 knowledge graph<br/>paths + features"]
    AS --> P2["P2 LLM wiki<br/>Qwen3-8B pages"]
    P0 --> R["LightGBM<br/>LambdaRank"]
    P1 --> R
    P2 --> R
    P1 --> LLM["LLM reranker<br/>(600-question sample)"]
    P2 --> LLM
    R --> E["NDCG@3, CIs,<br/>slices, cost"]
    LLM --> E
```

| | Representation | What the model sees |
|---|---|---|
| **P0** | Raw metadata (baseline) | segment, metric, reward, team size, days since launch / to deadline, teams so far, user's #past competitions |
| **P1** | Knowledge graph (main method) | P0 + user→past competition→tag→candidate paths, finish percentile per data type / metric family / host, teammates who joined |
| **P2** | LLM wiki (baseline) | P0 + similarity between the candidate's wiki page and the user's past pages |

<details>
<summary>A real KG example (a validation question, snapshot 2025-06-01, candidate C102335)</summary>

```text
C102335: time series, CMI_2025 (other), Featured
  Path: 6 of your past competitions are tagged 'health'
  Path: you finished top 20% in C53666 (time series, Event Detection AP); same data type
  Path: you finished top 28% in C57236 (time series, Mean Absolute Error); same data type
  Path: you joined this host before (2x)
  Path: 3 of your past competitions are tagged 'time series analysis'
```
The user's three newest competitions add no finish percentile: they had not ended before the snapshot, so their ranks are hidden.
</details>

## Data

Built from Meta Kaggle (Apache 2.0), downloaded **2026-12-02**.

| | |
|---|---|
| Item competitions (Featured 329, Research 189, Playground 163) | **681** |
| Users with ≥ 3 joined competitions | **79,053** |
| Interactions · sparsity | 561,936 · 98.96% |
| Questions: train / val / test | 78,951 / 5,804 / 8,188 |
| Distinct candidate competitions: train / val / **test** | 244 / 21 / **27** |
| Median candidates per question | 8 (val), 9 (test), so **NDCG@3** is the main metric |

Two data problems found and handled (details in [§ Deviations](#deviations-from-the-spec-and-data-findings)): `ScoreFirstSubmittedDate` is empty for every team, and **25.6% of interactions were late submissions** made after a competition ended.

## Results so far (provisional)

### Headline: rolling-origin backtest, 168 competitions

A single window has only 21 to 27 competitions, which is too few to separate methods. We therefore also move the test window: ten half-year windows from 2021 to the end of 2025, training only on the past (with questions whose labels were not yet known purged). The tenth window is the spec's frozen Jul-Dec 2025 test window.

<img src="docs/figures/backtest_pooled.svg" alt="Bar chart of pooled NDCG@3 over ten backtest windows: random 0.328, MostPop 0.509, LambdaRank on raw metadata 0.558, on the knowledge graph 0.614, on the wiki 0.621; an oracle with no user information reaches 0.670." width="780">

| Comparison (NDCG@3) | Difference | 95% CI, resampling competitions | Windows won |
|---|---|---|---|
| KG (P1) − raw metadata (P0) | **+0.056** | [+0.028, +0.089] | 10 of 10 |
| Wiki (P2) − raw metadata (P0) | **+0.063** | [+0.032, +0.094] | 10 of 10 |
| Wiki (P2) − KG (P1) | +0.007 | [−0.019, +0.030] | 6 of 10 |
| Raw metadata (P0) − MostPop | +0.049 | [−0.006, +0.098] | 7 of 10 |
| KG (P1) − MostPop | +0.105 | [+0.063, +0.151] | 10 of 10 |
| Wiki (P2) − MostPop | +0.112 | [+0.068, +0.158] | 10 of 10 |

One fixed configuration for every feature set, 3 seeds, 67,613 questions. Intervals resample competitions, the unit a method has to generalise over; resampling users (the spec's default) gives far narrower intervals that overstate certainty.

### Frozen test window (spec protocol, run once)

Settings, input hashes and the evaluation plan were committed and tagged (`frozen-2026-12-02`, [`results/frozen_config.json`](results/frozen_config.json)) before this run. Models are trained on the train split only, early-stopped on validation, 3 seeds.

<img src="docs/figures/results_test.svg" alt="Bar chart of NDCG@3 on the frozen test window: random 0.256, Content-KNN 0.377, MostPop 0.427, LambdaRank on raw metadata 0.527, on the wiki 0.565, on the knowledge graph 0.566; an oracle with no user information reaches 0.638." width="780">

<details>
<summary>Table view</summary>

| Method | NDCG@3 | NDCG@5 | HitRate@1 | MRR |
|---|---|---|---|---|
| Random order (expected 0.256) | 0.256 | see `results/metrics_test_k5.csv` | 0.140 | 0.351 |
| Content-KNN | 0.377 | | 0.256 | 0.454 |
| MostPop | 0.427 | | 0.271 | 0.482 |
| LambdaRank P0 (raw metadata) | 0.527 | | 0.355 | 0.559 |
| LambdaRank P2 (wiki) | 0.565 | | 0.410 | 0.599 |
| LambdaRank P1 (KG) | 0.566 | | 0.427 | 0.603 |
| Oracle with no user information (uses the labels) | 0.638 | | 0.461 | 0.652 |

Versus raw metadata, 95% CI over competitions: KG +0.039 [−0.029, +0.108], wiki +0.038 [−0.022, +0.111]. Resampling users (the spec's default) would give intervals that exclude zero, but with 27 competitions that overstates certainty. The same test window run through the backtest's fixed configuration gives P0 0.525, wiki 0.565, KG 0.568.
</details>

### Single validation window (21 competitions)

<img src="docs/figures/results_val.svg" alt="Bar chart of validation NDCG@3: Random 0.283, Content-KNN 0.367, MostPop 0.656, LambdaRank P1 KG 0.722, LambdaRank P0 raw metadata 0.750, LambdaRank P2 Wiki 0.759; a non-personalised oracle reaches 0.764." width="780">

<details>
<summary>Table view</summary>

| Method | NDCG@3 | HitRate@1 |
|---|---|---|
| Random order (expected 0.286) | 0.283 | 0.146 |
| Content-KNN | 0.367 | 0.247 |
| MostPop | 0.656 | 0.388 |
| LambdaRank P1 (KG), tuned | 0.722 | 0.521 |
| LambdaRank P0 (raw), tuned | 0.750 | 0.586 |
| LambdaRank P2 (wiki), tuned | 0.759 | 0.584 |
| Oracle with no user information (uses the labels) | 0.764 | 0.586 |

Each feature set got the same 8-configuration grid, selected on this window. On this one window the KG looked worse than raw metadata, which the backtest above shows was window-specific.
</details>

### LLM reranker (Qwen3-8B, zero-shot)

Same 600 questions of the **frozen test window**, three prompt variants that differ only in how each candidate is described (the history and a "teams joined so far" cue are identical; mean prompt length gap between variants 526 tokens, a little above the spec's "about 500"):

| Method (600 test questions) | NDCG@3 | HitRate@1 |
|---|---|---|
| Random order | 0.245 | 0.140 |
| Content-KNN | 0.355 | 0.248 |
| **LLM, KG paths** | 0.373 | 0.220 |
| **LLM, wiki text** | 0.382 | 0.233 |
| **LLM, names only** | 0.395 | 0.247 |
| MostPop | 0.491 | 0.325 |
| LambdaRank P0 (raw metadata) | 0.578 | 0.395 |
| LambdaRank P2 (wiki) | 0.608 | 0.458 |
| LambdaRank P1 (KG) | 0.609 | 0.440 |
| Oracle with no user information | 0.682 | 0.497 |

The 8B model stays close to Content-KNN, far below MostPop and the trained rankers, and richer candidate text does not help (the validation sample showed the same: 0.496 / 0.454 / 0.442 for names / wiki / KG; without the popularity cue 0.300 / 0.333 / 0.352). No answer failed to parse; 11-18% of answers left at least one candidate out, which was appended in MostPop order as the spec prescribes. Generation took about 0.17 s per prompt on one rented L40S (vLLM, bf16), against an estimated 6-9 s locally; see the [cost table](results/cost_table.md).

### Slices (spec 7.2)

A question belongs to a slice by its joined candidate or by the user. NDCG@3 over the pooled 10-window backtest (the frozen test window alone has the same signs but intervals that include zero); 95% CIs resample competitions.

| Slice | Questions | Competitions | MostPop | P0 raw | P1 KG | P2 wiki | KG − P0 | Wiki − P0 |
|---|---|---|---|---|---|---|---|---|
| Users with 3-5 past competitions | 22,567 | 165 | 0.492 | 0.544 | 0.615 | 0.616 | **+0.070** [+0.033, +0.113] | **+0.072** [+0.036, +0.114] |
| Users with more than 10 | 28,300 | 167 | 0.531 | 0.573 | 0.614 | 0.625 | **+0.042** [+0.013, +0.070] | **+0.053** [+0.026, +0.082] |
| Joined data type never tried by the user | 11,480 | 146 | 0.515 | **0.603** | 0.525 | 0.564 | **−0.078** [−0.114, −0.046] | **−0.039** [−0.071, −0.008] |
| Featured + Research | 64,541 | 159 | 0.530 | 0.571 | 0.617 | 0.624 | **+0.046** [+0.019, +0.076] | **+0.052** [+0.024, +0.082] |
| Playground | 3,072 | 38 | 0.077 | 0.276 | 0.551 | 0.568 | +0.275 [+0.017, +0.459] | +0.292 [+0.005, +0.537] |
| Joined host never entered by the user | 50,864 | 167 | 0.536 | 0.569 | 0.590 | 0.601 | +0.021 [−0.006, +0.054] | **+0.033** [+0.004, +0.062] |

Structure helps most for users with little history (+0.070 vs +0.042) and for Playground, where popularity fails (MostPop 0.077). **It does worse, not better, when the user is trying a data type they have never entered**: the KG and wiki features lean on the user's history, which says nothing about a new data type, while raw metadata still carries popularity. This contradicts our initial expectation and is reported as such.

### Complementary methods (post-freeze, exploratory)

Four lightweight additions, all built through `asof(s)` and evaluated on the 9 pre-freeze windows (3 seeds, fixed config, competition-clustered CIs); the frozen test window is reported separately in the CSVs because these were added after the freeze.

**Methods:** Join-velocity popularity (TrendPop), Co-join ItemKNN, Hybrid ranker (P3 = raw metadata + velocity + ItemKNN), Attribute-transition Markov.

| Method | Pooled NDCG@3 | vs raw metadata (95% CI over competitions) |
|---|---|---|
| Everything: raw + KG + wiki + velocity + ItemKNN + Markov | **0.641** | +0.079 [+0.046, +0.116] |
| Wiki (P2) / KG (P1) | 0.629 / 0.620 | +0.066 / +0.058 |
| **Hybrid P3 (raw + velocity + ItemKNN)** | **0.613** | **+0.050 [+0.008, +0.099]** |
| P3 + attribute Markov | 0.608 | +0.046 |
| raw + ItemKNN / raw + Markov / raw + velocity | 0.597 / 0.594 / 0.583 | +0.035 / +0.032 / +0.021 (CIs include 0) |
| **TrendPop** (no training: joins in the last 7 days) | **0.577** | +0.015 (CI includes 0) |
| Raw metadata (P0) | 0.562 | |
| ItemKNN alone (cosine) | 0.543 | −0.020 |

<img src="docs/figures/extra/res_ext_methods.svg" alt="Left: pooled NDCG@3 of all methods. Right: NDCG@3 by how many teams the joined competition already had; knowledge graph and wiki win for competitions with no team yet, velocity plus ItemKNN wins for established ones." width="900">

**What it shows.** The methods are complementary. For the 80% of questions whose joined competition already has 100+ teams, a training-free "joins in the last 7 days" rule (0.674) already matches the KG and wiki rankers (0.678) and beats the raw-metadata ranker (0.635); velocity + ItemKNN reaches 0.689 and the full stack 0.710. For competitions with no team yet (11% of questions), interaction signals are blind (TrendPop 0.067, P3 0.245) and content wins: KG and wiki reach about 0.40, the attribute-transition Markov 0.336, against 0.176 for raw metadata. On the frozen test window (41.6% cold candidates) velocity and ItemKNN add nothing (P3 0.524 vs P0 0.525) while KG and wiki still win, as this predicts. Full tables: `results/ext_methods_*.csv`, `results/ext_by_cold_bucket.csv`.

### What we have learned so far

1. **The task is mostly "which competition is hot this month."** In every validation snapshot the top two competitions receive 46-96% of all joins:

<img src="docs/figures/join_concentration.svg" alt="Stacked bars per validation snapshot: the most-joined competition takes 25% to 67% of joins, the second 18% to 31%, all others the rest." width="780">

<details>
<summary>Table view</summary>

| Snapshot | Candidates | Most-joined | 2nd | All others |
|---|---|---|---|---|
| 2025-01 | 10 | 38% | 18% | 44% |
| 2025-02 | 8 | 51% | 30% | 18% |
| 2025-03 | 7 | 67% | 29% | 4% |
| 2025-04 | 7 | 35% | 25% | 41% |
| 2025-05 | 9 | 25% | 22% | 54% |
| 2025-06 | 8 | 64% | 31% | 5% |
</details>

2. **Personalisation headroom is small.** An oracle that knows the true future join counts but uses no user information scores 0.764 on validation and 0.674 over the backtest. Gains from user-specific structure must come from the gap above that.
3. **Structure helps, but only a many-competition evaluation shows it.** The first validation window suggested the KG was worse than raw metadata; across 168 competitions the KG and the wiki both win in all ten windows, including the frozen test window. The wiki is not distinguishable from the KG.
4. **A zero-shot 8B LLM does not help.** It needs the popularity cue just to reach 0.44-0.50, stays far below MostPop and the trained ranker, and richer text (wiki, KG) does not improve it.
5. **User-level confidence intervals are too optimistic.** On validation, P0 − MostPop is +0.094 with a user-level 95% CI of [+0.086, +0.101] but [−0.037, +0.221] when resampling competitions.
6. **Ranker over-fits to competition identity.** High-cardinality competition columns (such as the metric name) let it memorise per-competition popularity; dropping that column raised every ranker.
7. **The boundary-label leak we worried about is negligible here.** Purging training questions whose labels were not yet known at the split date removes 564 of 78,951 questions and moves validation NDCG@3 by −0.006 (P0), +0.006 (P1) and −0.003 (P2). We apply it anyway.
8. **Leakage would have been catastrophic for the KG.** Rebuilding every feature with a cutoff of s + 30 days (the spec's leak demo) lifts the KG ranker from 0.716 to **0.994** validation NDCG@3, because the user's own in-window joins leak into the history features; raw metadata moves only +0.009, bounded by the 0.764 oracle. This is why every feature goes through `asof(s)`.
9. **The KG helps mainly by describing the new competition, not through user paths.** In 22 parallel ablations (feature-group drop-one and add-one, one seed) no single group is critical (drop-one effects −0.018 to +0.009 NDCG@3; most intervals include 0). The largest losses come from removing candidate-descriptive groups (segment, host, reward band). Adding KG to the wiki features gains nothing (0.626 vs 0.623).
10. **Structure does _not_ help for unfamiliar data types.** On questions whose joined competition has a data type the user never tried, raw metadata beats the KG by 0.078 NDCG@3 (and the wiki by 0.039): history-based structure has nothing to say about a new data type.
11. **Skill is mostly general.** Predicting the finish percentile of competitions a user did join, the KG's skill features reach Spearman 0.366 (AUC 0.684 for a top-half finish) against 0.112 without them, but a plain "user's mean past percentile" already gets 0.341 (AUC 0.667); the KG gain over it is +0.025 [+0.007, +0.041]. A per-data-type mean is _worse_ than the overall mean (0.292).
12. **The wiki is largely faithful but not perfect.** On 50 sampled pages the format, metric line and direction are correct on 50/50 and no page contains a number absent from its source; reading the five highest-risk pages found two supported, one plausible-but-unsupported inference and one error (a game labelled "Data: text"). None of the LLM's 16,117 one-line reasons cites a number missing from its prompt. See [`results/wiki_faithfulness_review.md`](results/wiki_faithfulness_review.md) and [`results/cases.md`](results/cases.md).

## Progress

| Step | State | |
|---|---|---|
| Environment, data download, cleaning, frozen question files | done | `▰▰▰▰▰▰▰▰▰▰` |
| Leakage-safe `asof` views + tests (mutation-checked, passing on the real data) | done | `▰▰▰▰▰▰▰▰▰▰` |
| Baselines (random, MostPop, Content-KNN), evaluator with competition-clustered CIs | done | `▰▰▰▰▰▰▰▰▰▰` |
| P0 raw metadata, P1 knowledge graph, P2 wiki (681 pages, 40 min, 0 errors) rankers | done | `▰▰▰▰▰▰▰▰▰▰` |
| Rolling-origin backtest (168 competitions, 3 seeds) and the single frozen test run | done | `▰▰▰▰▰▰▰▰▰▰` |
| LLM reranker: prompts, rented-GPU runner, parser, validation runs | done on validation; test run pending | `▰▰▰▰▰▰▰▱▱▱` |
| KG ablations (22 configs, parallel on Modal), real-data leakage run, leak demo, skill test | done | `▰▰▰▰▰▰▰▰▰▰` |
| Freeze and tag settings; single frozen test run | done | `▰▰▰▰▰▰▰▰▰▰` |
| LLM test run (600 questions), slices, cost table, case studies, wiki faithfulness check | done | `▰▰▰▰▰▰▰▰▰▰` |
| Paper (8 pages, all results filled in; names, bibliography check and polish pending) | in progress | `▰▰▰▰▰▰▰▰▱▱` |

### More figures

Exploratory data analysis and extra result figures (19, with their numbers as CSVs and notes on how each could be used) are in [`docs/figures/extra/INDEX.md`](docs/figures/extra/INDEX.md); the space plan for the paper is in [`docs/paper_space_plan.md`](docs/paper_space_plan.md).

## Repository layout

```text
src/
  asof.py            time-filtered views of every table (the leakage guard)
  01_convert.py      CSV → Parquet, schema check          02_items_users.py  cleaning, interactions
  03_questions.py    snapshots, candidates, grades        04_kg.py           P1 edges, features, KG text
  05_wiki.py         P2 pages via Ollama                  06_features.py     P0 feature matrix
  07_baselines.py    random, MostPop, Content-KNN         08_lambdarank.py   LightGBM LambdaRank
  08c_ablate.py      KG ablations (parallel)              12_leak_demo.py    leak demo (cutoff s+30d)
  13_skill_test.py   finish-percentile skill test
  10_evaluate.py     metrics, clustered CIs               metrics.py         NDCG, Recall, MRR, HitRate@1, coverage
  08b_backtest.py    rolling-origin backtest              11_backtest_pairs.py  pairwise comparisons
  05b_embed.py       wiki embeddings (CPU)                09_llm_prompts.py / 09_llm_eval.py  LLM prompts, parser
modal_runner/        vLLM batch runner for a rented GPU (Modal); no credentials in the repo
  make_figures.py    figures in this README          extra_figs.py      19 EDA and result figures
  16_new_features.py join velocity, co-join ItemKNN, attribute-transition features (in progress)
tests/test_leakage.py   timestamp test + "poison" test (scramble the future, nothing may change)
data/questions/         frozen train / val / test question files (committed)
data/wiki/              the 681 wiki pages (committed)      data/kg/  static KG edges
results/                metric tables and logs              docs/figures/  README figures
report/                 ACL-format paper source (compiles to a PDF)
PLAN.md                 work packages, rates, timeline
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install polars duckdb pyarrow lightgbm scikit-learn shap kaggle pytest
for f in Competitions Teams TeamMemberships CompetitionTags Tags Users Submissions; do
  .venv/bin/kaggle datasets download kaggle/meta-kaggle -f $f.csv -p data/raw; done     # needs ~/.kaggle/kaggle.json
echo 2026-12-02 > data/raw/DOWNLOAD_DATE.txt
.venv/bin/python src/01_convert.py && .venv/bin/python src/02_items_users.py && .venv/bin/python src/03_questions.py
.venv/bin/python src/07_baselines.py val && .venv/bin/python src/10_evaluate.py val --k 3
.venv/bin/python src/06_features.py p0 train val && .venv/bin/python src/04_kg.py train val
.venv/bin/python src/08_lambdarank.py p0 --drop metric_code --tag _t       # then p1 with --min-leaf 400 --leaves 12
.venv/bin/python src/05b_embed.py && .venv/bin/python src/06_features.py wiki train val
.venv/bin/python src/08b_backtest.py --seeds 0 1 2 --tag _s3 && .venv/bin/python src/11_backtest_pairs.py --tag _s3
.venv/bin/python src/09_llm_prompts.py val 300 --pop --name _pop        # then: modal run modal_runner/llm_batch.py --inp data/llm/val_300_pop.jsonl --out results/llm/val_300_pop_out.jsonl
.venv/bin/python src/make_figures.py                                       # README figures
env -u KCR_DATA .venv/bin/python -m pytest tests                           # leakage tests on synthetic data
(cd report && xelatex main && bibtex main && xelatex main && xelatex main)   # the paper (XeLaTeX: the author names use a CJK font)
```

The wiki pages come from a local Ollama server (`qwen3:8b`, temperature 0, thinking off): `python src/05_wiki.py`.

## Deviations from the spec and data findings

1. **`Teams.ScoreFirstSubmittedDate` is empty for every team** in this dump. A team's first-submission date is the earliest `SubmissionDate` in `Submissions.csv`.
2. **Late submissions** (an extra cleaning rule): `Submissions.csv` includes submissions made after the deadline, up to years later, and a few before launch. 25.6% of user-team interactions fell outside [launch, deadline] and are dropped.
3. Benchmark teams are dropped. Interaction time is the team's first submission, so a teammate who joined late inherits the team's date.
4. `Competitions.csv` has the full `Overview` and `DatasetDescription`, so wiki pages are built from full text.
5. Median candidates per question is 8–9 (< 10), so NDCG@3 is the main metric; NDCG@5 is also computed.
6. 24% of competitions have no tag and `HostName` is empty for all of them (the host edge uses `OrganizationId`); there are 228 distinct metric names, mapped to families by rules.

## Limitations (so far)

- Validation and test contain only 21 and 27 distinct competitions, so differences between methods rest on few items.
- Questions keep only users who join something in the window: the task is "which competition", not "whether to compete".
- Tags and overviews may be edited after launch (a small leakage risk); the wiki prompt forbids outside knowledge but cannot guarantee it.
- The headline backtest uses one fixed configuration per feature set and no per-window tuning; validation numbers were selected on the validation window itself.
- The frozen test window has only 27 competitions, so its intervals are wide; the backtest is the better-powered evidence.
- The LLM track is a zero-shot 8B model on a 300-question validation sample.

## Data and credits

Meta Kaggle © Kaggle, Apache 2.0. User IDs are Kaggle's pseudonymous numeric IDs; no individual is analysed. Team: **Group 13**: 李尚哲, 呂丞頤, 黃駿甯, 吳美真, 孫傅康, 傅維雨, 張凱華, 李玠廷.
