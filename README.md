# Which Kaggle competition should you enter next?

**Knowledge graph vs. LLM wiki vs. raw metadata for cold-start competition recommendation**
NYCU Data Mining, HW3 · **Group 13** · work in progress · deadline 2026-12-14

> **Status (2026-12-02): about half of the experiments are done. Everything below marked _provisional_ is validation-only; the frozen test set has not been run yet.**
> [Plan and timeline](PLAN.md) · [Paper draft source](report/main.tex) · spec: course handout (not in this repo)

## TL;DR

| | |
|---|---|
| **Goal** | Tell an experienced Kaggler which open Kaggle competition to enter next: one they will actually join and finish well in (top half of the leaderboard, ideally the top 10%). |
| **Input** | The user's past competitions (results, teammates) plus what is known when a new competition launches: title, metric, tags, host, reward. A new competition has no results or participants yet. |
| **Output** | A ranked shortlist of the currently open competitions (we score the top 3). The LLM version adds a one-line reason for each pick. |
| **Methods** | Describe each competition three ways: a plain table (**raw metadata**), a **knowledge graph** linking competitions, metrics, data types, hosts and users, or a **wiki page** written by a local LLM. Feed each to the same ranker (LightGBM) and to an LLM reranker (Qwen3-8B), and compare with simple baselines (random, most popular, content similarity). A strict time split means no model ever sees the future. |
| **Expectations** | The knowledge graph should help most for users with little history and for unfamiliar data types, at some build cost. Honest caveat: popularity already predicts most joins, so the gain may be small or absent. Either answer is reported with confidence intervals. |
| **So far** | _Provisional, validation only._ The raw-metadata ranker scores 0.750 NDCG@3 against 0.656 for "most popular"; the first knowledge-graph version is behind it at 0.722. |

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

## Results so far (provisional, validation only)

<img src="docs/figures/results_val.svg" alt="Bar chart of validation NDCG@3: Random 0.283, Content-KNN 0.367, MostPop 0.656, LambdaRank P1 KG 0.722, LambdaRank P0 raw metadata 0.750; a non-personalised oracle reaches 0.764. Wiki and LLM variants not run yet." width="780">

<details>
<summary>Table view</summary>

| Method | NDCG@3 | Recall@3 | MRR |
|---|---|---|---|
| Random order (expected 0.286) | 0.283 | 0.392 | 0.367 |
| Content-KNN | 0.367 | 0.465 | 0.445 |
| MostPop | 0.656 | 0.857 | 0.627 |
| LambdaRank P1 (KG), tuned | 0.722 | 0.871 | 0.709 |
| LambdaRank P0 (raw), tuned | 0.750 | 0.867 | 0.749 |
| LambdaRank P2 (wiki) | pending | | |
| LLM reranker (names / wiki / KG text) | pending | | |

Single validation window, tuned on an 8-configuration grid (same grid for every feature set). Not final.
</details>

### What we have learned so far

1. **The task is mostly "which competition is hot this month."** In every validation snapshot the top two competitions receive 46–96% of all joins:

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

2. **A non-personalised oracle** that knows the true future join counts scores 0.764. The raw-metadata ranker is already at 0.750, and it does not use user information (removing its one user feature changes NDCG@3 by only 0.007, within noise). Any benefit of personalisation, and so of the KG, has to come from the small gap above that.
3. **The first KG feature set is _not_ better than raw metadata** (0.722 vs 0.750). A diagnosis is planned. One cause already found: high-cardinality competition-level columns (e.g. the metric name) let the model memorise per-competition popularity in training, which does not transfer to new competitions.
4. **User-level bootstrap confidence intervals are too optimistic.** P0 − MostPop is +0.094 with 95% CI [+0.086, +0.101] when resampling users, but [−0.037, +0.221] when resampling competitions (16 clusters). With 21 validation and 27 test competitions, results need competition-level uncertainty.

## Progress

| Step | State | |
|---|---|---|
| Environment, data download, cleaning, frozen question files | done | `▰▰▰▰▰▰▰▰▰▰` |
| Leakage-safe `asof` views + tests (mutation-checked) | done on synthetic data; real-data run pending | `▰▰▰▰▰▰▰▰▱▱` |
| Baselines (random, MostPop, Content-KNN), evaluator | done | `▰▰▰▰▰▰▰▰▰▰` |
| P0 raw-metadata ranker | done | `▰▰▰▰▰▰▰▰▰▰` |
| P1 KG: build + first ranker | built; diagnosis pending | `▰▰▰▰▰▰▱▱▱▱` |
| P2 wiki: 681 pages with Qwen3-8B (40 min, 0 errors) | pages done; embeddings + ranker pending | `▰▰▰▰▰▰▱▱▱▱` |
| Evaluator upgrades (competition-clustered CIs, oracle, per-snapshot) | next | `▱▱▱▱▱▱▱▱▱▱` |
| Rolling-origin backtest (~150 competitions instead of 27) | planned | `▱▱▱▱▱▱▱▱▱▱` |
| LLM reranker track | planned | `▱▱▱▱▱▱▱▱▱▱` |
| Frozen single test run, slices, cost table, cases | planned | `▱▱▱▱▱▱▱▱▱▱` |
| Paper (skeleton compiled, numbers to fill in) | in progress | `▰▰▰▰▱▱▱▱▱▱` |

```mermaid
gantt
    title Schedule to the deadline
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d
    section Done
    Data, questions, baselines, P0, P1 first version, wiki pages :done, 2026-12-02, 1d
    section Next
    Evaluator, P2, backtest, KG diagnosis, leakage run :active, 2026-12-02, 1d
    LLM track, then freeze settings                    :2026-12-02, 1d
    Single test run (overnight)                        :2026-12-03, 1d
    Slices, cost, cases, faithfulness check            :2026-12-03, 1d
    section Paper
    Fill all results, full draft                       :2026-12-04, 2d
    Slides, rehearsal, buffer                          :2026-12-06, 4d
    Deadline                                           :milestone, 2026-12-14, 0d
```

## Repository layout

```text
src/
  asof.py            time-filtered views of every table (the leakage guard)
  01_convert.py      CSV → Parquet, schema check          02_items_users.py  cleaning, interactions
  03_questions.py    snapshots, candidates, grades        04_kg.py           P1 edges, features, KG text
  05_wiki.py         P2 pages via Ollama                  06_features.py     P0 feature matrix
  07_baselines.py    random, MostPop, Content-KNN         08_lambdarank.py   LightGBM LambdaRank
  10_evaluate.py     metrics, bootstrap                   metrics.py         NDCG, Recall, MRR, coverage
  make_figures.py    figures in this README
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
.venv/bin/python src/make_figures.py                                       # README figures
env -u KCR_DATA .venv/bin/python -m pytest tests                           # leakage tests on synthetic data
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
- Results above are validation-only and selected on that same set.

## Data and credits

Meta Kaggle © Kaggle, Apache 2.0. User IDs are Kaggle's pseudonymous numeric IDs; no individual is analysed. Team: **Group 13** (member names to be added).
