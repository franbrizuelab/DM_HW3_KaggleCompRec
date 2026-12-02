# Kaggle competition recommender (HW3)

Spec: `../HW3_Spec_Kaggle_Competition_Recommender.md`. Data: Meta Kaggle (Apache 2.0), **downloaded 2026-12-02**
(dataset version last updated 2026-12-01). Single files only: Competitions, Teams, TeamMemberships, CompetitionTags,
Tags, Users, Submissions.

## Reproduce
```bash
python -m venv .venv && .venv/bin/pip install polars duckdb pyarrow lightgbm scikit-learn shap kaggle pytest
for f in Competitions Teams TeamMemberships CompetitionTags Tags Users Submissions; do
  .venv/bin/kaggle datasets download kaggle/meta-kaggle -f $f.csv -p data/raw; done   # needs ~/.kaggle/kaggle.json
echo 2026-12-02 > data/raw/DOWNLOAD_DATE.txt
.venv/bin/python src/01_convert.py && .venv/bin/python src/02_items_users.py && .venv/bin/python src/03_questions.py
.venv/bin/python src/07_baselines.py val && .venv/bin/python src/10_evaluate.py val --k 3
env -u KCR_DATA .venv/bin/python -m pytest tests          # synthetic leakage tests; KCR_DATA=<dir> runs them on real data
```

## Deviations from the spec / data findings (put these in §3 of the report)
1. **`Teams.ScoreFirstSubmittedDate` is 100% empty** in this dump. First-submission date = earliest `SubmissionDate` per
   team from `Submissions.csv` (spec risk-table fallback). 1.47M teams have one.
2. **Late submissions** (cleaning rule 6, not in the spec): `Submissions.csv` includes submissions made after the deadline
   (up to years later) and a few before launch. 25.6% of user-team interactions fell outside [launch, deadline] and are
   dropped; they are not users choosing to compete.
3. Benchmark teams (`IsBenchmark`) dropped. Interaction time = the team's first submission (a late-joining teammate gets the
   team's date; limitation).
4. `Competitions.csv` has full `Overview` / `DatasetDescription` text (median Overview ~1.5k chars), so Wiki pages need not
   be subtitle-only. Overview may be edited after launch (minor leakage risk to note in §8.1).
5. Median candidates per question is **8 (val) / 9 (test) < 10 -> report NDCG@3 as the main metric** (spec rule); @5 also
   computed. Question files are unchanged (widening the deadline window to 14 days is the spec's alternative).
6. 24% of items (163/681) have no tags; 228 distinct metric names (spec guessed ~30) for the hand-made `metric_family` map.
7. Segments in the data: Featured 329, Research 189, Playground 163 (after dropping unfinished competitions).
   Eligible users (>= 3 joined item competitions, whole period): 79,053 — far more than the spec's "few thousand".
