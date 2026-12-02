# Which Kaggle competition should you enter next?

**Knowledge graph vs. LLM wiki vs. raw metadata for cold-start competition recommendation**
NYCU Data Mining, HW3 · **Group 13**

> **Status:** experiments are finished, including the single frozen test run (settings tagged `frozen-2026-12-02` before it). The paper is in final polish.
> [Paper source](report/main.tex) · [Pipeline reference](docs/pipeline_reference.md) · [Plan](PLAN.md)

## TL;DR

| | |
|---|---|
| **Goal** | Tell an experienced Kaggler which open competition to enter next: one they will join and finish well in (top half of the leaderboard, ideally top 10%). |
| **Input** | The user's past competitions (results, teammates) and what is known at a new competition's launch: title, metric, tags, host, reward. A new competition has no results or participants yet. |
| **Output** | A ranked shortlist of the open competitions (we score the top 3). The LLM version adds a one-line reason per pick. |
| **Methods** | Describe each competition three ways: **raw metadata** (P0), a **knowledge graph** (P1) or an **LLM-written wiki** (P2). Feed each to the same ranker (LightGBM LambdaRank) and to a zero-shot LLM reranker (Qwen3-8B). |
| **Result** | Over a 10-window rolling backtest (168 competitions) the KG and the wiki beat raw metadata in **every** window (NDCG@3 0.614 and 0.621 vs 0.558); the wiki is as good as the KG and costs more to build. A zero-shot 8B LLM does not help. |

**Research question.** For brand-new competitions, does structuring [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle) into a knowledge graph rank better than raw metadata or an LLM-written wiki, and what does each cost? Everything a model sees is built by `asof(s)`, which returns only rows dated **before** the snapshot date `s` and hides the rank of any competition not yet ended ([leakage tests](tests/test_leakage.py)).

## Pipeline

![Pipeline: Meta Kaggle and asof(s) views feed three representations (P0 raw, P1 knowledge graph, P2 wiki); each becomes numeric features for LightGBM (trained on the train split) or a text prompt for Qwen3-8B (zero-shot); outputs are a top-3 ranking, or a top-3 with reasons.](docs/figures/pipeline.png)

| | Representation | LightGBM sees | The LLM prompt shows |
|---|---|---|---|
| **P0** | Raw metadata | 8 item columns: segment, metric, reward, team size, days since launch / to deadline, teams so far, user's #past competitions | titles only |
| **P1** | Knowledge graph | P0 + 34 features: user→past competition→tag→candidate paths, finish percentile per data type / metric family / host, teammates who joined | KG line + strongest paths |
| **P2** | LLM wiki | P0 + similarity between the candidate's wiki page and the user's past pages | wiki text |

A **question** is a (user, snapshot) pair: candidates are the open competitions (launched before `s`, deadline ≥ 21 days later, not joined yet); the grade comes from what the user joins in the next 30 days (0 not joined, 1 joined, 2 top 50%, 3 top 10% of the private leaderboard). Main metric: NDCG@3 (median 8–9 candidates).

## Data

Meta Kaggle (Apache 2.0), downloaded 2026-12-02.

| | |
|---|---|
| Item competitions | **681** (Featured 329, Research 189, Playground 163) |
| Users with ≥ 3 joined competitions | **79,053** (561,936 interactions, 98.96% sparse) |
| Questions: train / val / test | 78,951 / 5,804 / 8,188 |
| Distinct competitions: train / val / **test** | 244 / 21 / **27** |

Two data problems handled: `ScoreFirstSubmittedDate` is empty for every team, and 25.6% of interactions were late submissions made after the deadline (dropped). Details in [Deviations](#deviations-from-the-spec).

## Results

### Headline: rolling-origin backtest, 168 competitions

A single window has only 21–27 competitions, too few to separate methods, so we also move the test window: ten half-year windows (2021–2025), training only on the past, one fixed configuration, 3 seeds, 67,613 questions.

<img src="docs/figures/backtest_pooled.svg" alt="Pooled NDCG@3 over ten backtest windows: random 0.328, MostPop 0.509, raw metadata 0.558, knowledge graph 0.614, wiki 0.621." width="780">

| Comparison (NDCG@3) | Difference | 95% CI (resampling competitions) | Windows won |
|---|---|---|---|
| KG − raw metadata | **+0.056** | [+0.028, +0.089] | 10 / 10 |
| Wiki − raw metadata | **+0.063** | [+0.032, +0.094] | 10 / 10 |
| Wiki − KG | +0.007 | [−0.019, +0.030] | 6 / 10 |
| KG − MostPop | +0.105 | [+0.063, +0.151] | 10 / 10 |

Intervals resample **competitions**, the unit a method must generalise over; resampling users (the spec's default) gives far narrower intervals that overstate certainty.

### Frozen test window (run once, Jul–Dec 2025, 27 competitions)

| Method | NDCG@3 | HitRate@1 | MRR |
|---|---|---|---|
| Random order | 0.256 | 0.140 | 0.351 |
| Content-KNN | 0.377 | 0.256 | 0.454 |
| MostPop | 0.427 | 0.271 | 0.482 |
| LambdaRank P0 (raw) | 0.527 | 0.355 | 0.559 |
| LambdaRank P2 (wiki) | 0.565 | 0.410 | 0.599 |
| LambdaRank P1 (KG) | 0.566 | 0.427 | 0.603 |
| Oracle with no user information (uses the labels; reference only) | 0.638 | 0.461 | 0.652 |

KG − raw is +0.039 [−0.029, +0.108] and wiki − raw is +0.038 [−0.022, +0.111] (competition-clustered): the signs agree with the backtest, but 27 competitions are too few for the interval to exclude zero.

### LLM reranker (Qwen3-8B, zero-shot, 600 test questions)

| Method | NDCG@3 | HitRate@1 |
|---|---|---|
| LLM, KG paths / wiki text / names only | 0.373 / 0.382 / 0.395 | 0.220 / 0.233 / 0.247 |
| MostPop | 0.491 | 0.325 |
| LambdaRank raw / wiki / KG (same questions) | 0.578 / 0.608 / 0.609 | 0.395 / 0.458 / 0.440 |

The 8B model stays near Content-KNN, and richer candidate text does not help it. In a faithfulness audit of 20 reasons per variant (one rater), KG-path reasons were supported 16 times (3 partly, 1 not); wiki-text reasons only 2 (5 partly, 13 not), because the wiki invites invented alignments.

### Where structure helps, and where it does not (pooled backtest)

| Slice | KG − raw | Wiki − raw |
|---|---|---|
| Users with 3–5 past competitions | **+0.070** [+0.033, +0.113] | **+0.072** |
| Users with more than 10 | **+0.042** [+0.013, +0.070] | **+0.053** |
| Playground competitions | +0.275 [+0.017, +0.459] | +0.292 |
| Joined data type the user never tried | **−0.078** [−0.114, −0.046] | **−0.039** |
| Competition had **no team yet** at the snapshot (NDCG@3) | raw 0.18 → KG / wiki **0.40** | |

Structure helps most where history is thin or popularity fails, and it **hurts** when the user tries a new data type. Post-freeze, exploratory: a training-free "joins in the last 7 days" rule (TrendPop) reaches 0.577, a hybrid ranker of raw + join velocity + co-join ItemKNN 0.613, and stacking every feature family 0.641 (pooled NDCG@3).

### Cost

| | Build | Serving per question |
|---|---|---|
| Raw metadata | none | 0.2 ms |
| Knowledge graph | ≈ 17 s on a CPU, rules only | 0.4 ms |
| LLM wiki | 39 min on a local GPU (681 pages) | 0.7 ms |
| Qwen3-8B reranker | none | ≈ 0.17 s per prompt (rented L40S) |

## What we learned

1. **The task is mostly "which competition is hot this month."** In every validation snapshot the top two competitions take 46–96% of joins; an oracle that knows future join counts but no user scores 0.764 (validation) and 0.674 (backtest), so personalisation headroom is small.
2. **Only a many-competition evaluation shows the structure gain.** One validation window suggested the KG was worse than raw metadata; across 168 competitions it wins in all ten windows.
3. **Leakage would have been catastrophic for the KG.** Building features at cutoff `s + 30 days` lifts the KG ranker from 0.716 to **0.994** validation NDCG@3 (raw metadata +0.009), because the user's own in-window joins leak into the history features.
4. **The KG helps mainly by describing the new competition, not through user paths.** In 22 ablations no single feature group is critical.
5. **A zero-shot 8B LLM does not help**, even with the popularity cue it needs just to reach 0.44–0.50 on validation.
6. **Recommendation.** Deploy the KG ranker (as accurate as the wiki at seconds of build time); switch to a popularity or velocity score when the user's data type is new.

## Repository layout

```text
src/            asof.py (the leakage guard) · 01-03 data and questions · 04_kg.py · 05_wiki.py / 05b_embed.py
                06_features.py · 07_baselines.py · 08_lambdarank.py · 08b_backtest.py · 09_llm_*.py
                10_evaluate.py · 11-18 pairs, leak demo, skill test, slices, new features, cases
modal_runner/   vLLM batch runner for a rented GPU (Modal); no credentials in the repo
tests/          test_leakage.py: timestamp test + "poison" test (scramble the future, nothing may change)
data/           questions/ (frozen train / val / test) · wiki/ (681 pages) · kg/ (static edges)
results/        metric tables, frozen_config.json (hashes), LLM answers and parse stats
docs/           pipeline_reference.md · rubric_checklist.md · figures/
report/         ACL-format paper (main.tex, refs.bib, figs/)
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
env -u KCR_DATA .venv/bin/python -m pytest tests                           # leakage tests on synthetic data
(cd report && xelatex main && bibtex main && xelatex main && xelatex main)   # the paper
```

The wiki pages come from a local Ollama server (`qwen3:8b`, temperature 0, thinking off): `python src/05_wiki.py`. The paper's author block and contributions are read from local files (`report/authors.tex`, `report/contributions.tex`) that are not in the repo; placeholder versions are used when they are missing.

## Deviations from the spec

1. `Teams.ScoreFirstSubmittedDate` is empty for every team; a team's first-submission date is the earliest `SubmissionDate` in `Submissions.csv`.
2. Late submissions (an extra cleaning rule): 25.6% of user–team interactions fell outside [launch, deadline] and are dropped.
3. Benchmark teams are dropped; a teammate who joined late inherits the team's date.
4. 24% of competitions have no tag and `HostName` is empty for all of them (the host edge uses `OrganizationId`); 228 metric names are mapped to families by rules.

## Limitations

- Validation and test contain only 21 and 27 distinct competitions; the backtest is the better-powered evidence.
- Questions keep only users who join something in the window: the task is "which competition", not "whether to compete".
- Tags and overviews may be edited after launch (a small leakage risk); the wiki prompt forbids outside knowledge but cannot guarantee it.
- One fixed configuration per feature set in the backtest; validation numbers were selected on the validation window itself.
- The LLM track is a zero-shot 8B model on 600 questions, and the reasons audit has one rater.

## Data and credits

Meta Kaggle © Kaggle, Apache 2.0. User IDs are Kaggle's pseudonymous numeric IDs; no individual is analysed. Team: **Group 13**: 李尚哲, 呂丞頤, 黃駿甯, 吳美真, 孫傅康, 傅維雨, 張凱華, 李玠廷.
