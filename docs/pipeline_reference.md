# Pipeline reference (what Figure 1 has to explain)

Sources: `report/main.tex` sections 3-6, `src/03_questions.py`, `04_kg.py`, `05_wiki.py`, `06_features.py`, `08_lambdarank.py`,
`09_llm_prompts.py`, `results/frozen_config.json`. Each stage is one thing a reader must be able to find in the figure.

| # | Stage | Facts |
|---|---|---|
| R1 | Source | Meta Kaggle dump, 7 tables, cleaned. |
| R2 | `asof(s)` view | One per monthly snapshot date `s`. Keeps only rows dated before `s`; hides the final rank of competitions not ended before `s`. |
| R3 | Questions | Per (user, `s`): candidates = open item competitions (launched before `s`, deadline at least 21 days after, not joined yet); grade 0-3 from what the user joins in the next 30 days. Train 78,951 / val 5,804 / test 8,188 questions; 3-11 candidates (test), median 9. |
| R4 | Three representations | P0 raw metadata (8 item columns, no links, no text). P1 knowledge graph (typed, dated edges; 34 ranker features; text paths). P2 LLM wiki (681 pages written once by Qwen3-8B from launch-time fields; MiniLM embeddings). |
| R5a | LightGBM input | One row per (user, candidate): **P0 = the 8 columns; P1 = P0 + 34 KG features; P2 = P0 + wiki similarity** (cumulative, not alternatives of equal size). |
| R5b | LLM input | One text prompt per question: user's last 8 competitions with finish %, then the candidates in shuffled order, each described by **names only | wiki text | KG line and paths** (capped at 300 characters), plus the shared "teams joined so far" cue. |
| R6a | LightGBM | **Trained** on the train questions (snapshots 2019-01..2024-12, purge of unknown labels), early stopping on validation NDCG@3, 3 seeds. Full test set. |
| R6b | Qwen3-8B | **Not trained**, zero-shot, bf16, temperature 0. 600 test questions. |
| R7a | Output of LightGBM | Scores sorted into a top-3 list. |
| R7b | Output of the LLM | JSON ids with a reason each; ids mapped back to competitions; omitted candidates (11-18%) appended in MostPop order; top-3 plus reasons. |
| R8 | Evaluation | NDCG@3 against the grades; frozen test run once (setup section, intentionally not in the figure). |

## Why boxes (the design rules the figure follows)

* A **box is a stage or an artefact**: something that exists, is produced by the previous step and is consumed by the next (a table set, a view, a representation, a feature matrix, a prompt, a model, a ranking). Plain text would hide that it is a hand-off.
* **Coloured chips inside a box** are the three alternatives (P0 green, P1 blue, P2 orange). They are chips, not boxes, because they are not stages: only one is used per run, and the colour carries the identity from the representation to the model input.
* **Arrows** are data flow only, drawn strictly horizontal or vertical.
* **Grey** = data and state, **slate** = the trained ranker, **violet** = the LLM.
* **Two bands** = time: built in advance (once per snapshot date, plus ranker training) vs. at each recommendation.

## Score of each version against the reference
(OK = shown correctly, ~ = partly or misleading, X = missing or wrong)

| | R1 | R2 | R3 | R4 | R5a | R5b | R6a | R6b | R7a | R7b |
|---|---|---|---|---|---|---|---|---|---|---|
| Paper figure now (`pipeline.tex`) | OK | ~ (reads as a static step) | ~ (user, s, candidates only) | ~ (P0-P2 never defined) | X (pills read as alternatives; P0 inside P1/P2 missing) | X (no text prompt, names-only missing) | X (no training) | X | OK | ~ (parsing only in caption) |
| v2 | OK | ~ | ~ | ~ (defined in tag, wiki author missing) | X | X | ~ (label "trained", no train data) | ~ | OK | ~ |
| v3 (`pipeline_v3.tex`) | OK | OK (once per `s`, rows before `s`, ranks hidden) | ~ (question box shows user, date, N; grades only appear on the train box, no 30-day window) | OK | OK | ~ (shows names/wiki/KG text and the 8-item history; the shared popularity cue is not drawn) | OK (trained on the train split, fit arrow) | OK (no training, 600 questions) | OK | OK |

Still not in v3: the popularity cue in the prompt, early stopping on validation, and the evaluation step (kept in the setup section on purpose).
