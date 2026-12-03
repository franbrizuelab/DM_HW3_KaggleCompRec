# Course rubric checklist (2026_NYCU_Data_Mining_HW3.txt) against `report/main.tex`

Build: `cd report && xelatex main && bibtex main && xelatex main && xelatex main` (XeLaTeX; names use a CJK font).
`report/authors.tex` (names and student IDs, gitignored) is required to produce the E3 PDF; without it the public placeholder is used.

## Hard rules
| Rule | Status |
|---|---|
| At most 6 pages excluding references; template margins and font untouched | OK: the body ends on page 6, references start there and finish on page 7 |
| `\usepackage[preprint]{acl}` | OK |
| Title, team ID, all names and student IDs, GitHub URL on page 1 below the title (no URL = score 0) | OK (with `authors.tex`) |
| Real, verifiable references, ACL style, `\citet`/`\citep` | OK: all 18 checked on dblp / arXiv / ACL Anthology / proceedings on 2026-12-02 |
| Figures and tables numbered, captioned, referenced | OK (4 tables + related-work table, 2 figures) |
| File names `HW3_<TeamID>.zip`, `HW3_<TeamID>_report.pdf`, `HW3_<TeamID>_presentation.pptx/.pdf` | TODO at submission; wrong names cost 5 points |
| Contributions of each member + AI usage before the references (counts toward the 6 pages) | Drafted: one bullet per member with student ID (spec: "One bullet per member"), in `report/contributions.tex` (gitignored); AI-usage paragraph in `main.tex`. Members must confirm their bullet |

## Sections (points)
| Section | Pts | Where | Notes |
|---|---|---|---|
| Abstract (<=150 words, we have 141) and Introduction | 7 | Abstract, 1 | users, decision, "good recommendation", research question, 3 contributions |
| Related work (>=3 works, differences, compact table) | 6 | 2, Table 1 | 6 rows |
| Task definition and data | 12 | 3, Table 2 (task card) | users, items, positives, I/O, time of recommendation, source, cleaning with reasons, long tail, test question |
| Data processing (main, baselines, processed example, fairness) | 12 | 4 | KG example and wiki example are real; fairness sentence on the extra overview text |
| Method (pipeline diagram "built in advance" / "at each recommendation", model input) | 13 | 5, Figure 1, prompt excerpt | |
| Experimental setup (split, validation, leakage, LLM memorisation, seeds, metrics, baselines and why) | 10 | 6 | prompt-length gap 526 tokens reported (guideline +-500) |
| Results (main table, bold best, +- std, bootstrap CI; win / where / why R1-R4) | 18 | 7, Table 3, Figure 2 | std over 3 seeds; LLM rows are one run on 600 questions |
| Analysis (cost, faithfulness, >=3 cases with ranks tied to R1-R4, error analysis) | 14 | 8, Tables 4 and 5 | 4 cases chosen by rule; reasons audit is 20 per variant by ONE rater (AI) |
| Conclusion and limitations | 5 | 9 | answers the research question with numbers, recommendation, next experiment |
| Contributions and AI use | 3 | last section | drafted, needs member confirmation |

## What the team still has to do or decide
1. Confirm or correct the AI-drafted contribution bullets (each member checks their own) and the AI-usage statement (it names Claude Code; edit to what is true for the team).
2. Spot-check the reasons audit (`results/reason_audit.csv`) yourselves; the paper says it was one AI rater. Replace the wording if you re-rate.
3. Student IDs are in `report/authors.tex` only (the repo is public). Do not commit that file or the PDF unless you decide to publish the IDs.
4. Slides (8 minutes, 30% of the grade) and the optional LLM TA Judge bonus (+6%); I could not open the judge page.
5. Check that the GitHub repo (code, question files, README) is accessible to the TA.

## Submission notes (added 2026-12-03)
- Build the E3 PDF locally, with `report/authors.tex` and `report/contributions.tex` present. A fresh clone only has the placeholder versions (`*.example.tex`) and shows "Member N" instead of names and IDs.
- Compiled PDF checked: 7 pages (body ends on page 6, references start on page 6), A4, fonts embedded, GitHub URL and all 8 IDs on page 1, no TODO text.
- LLM TA Judge (+6%): the spec only says "see the linked page"; that page is not in the text file and was not opened. Follow it and submit the same `HW3_<TeamID>_report.pdf`.
- Exact Team ID format (13, 013, Team13) is unknown; check on E3 before naming files.
- AI-usage paragraph says the team verified everything, but the reasons audit (`results/reason_audit.csv`) was rated by one AI rater (the paper says so). Spot-check it or reword.
- The README names the 8 members publicly; remove if the team does not want that.

## Open improvements
- Figure 1 (`report/figs/pipeline_v3.tex`, editable `pipeline_v3.svg`, generator `src/pipeline_svg.py`) prints at scale about 0.58, so box titles are about 4.5 pt and sub-lines about 3.5 pt. Planned fix: redraw at about 20x13 cm natural size with 6.5 pt titles and 5.5 pt sub-lines; about 4.5 cm of space is free on page 6.
- Untracked and not in the repo: LLM raw outputs `results/llm/*_out.jsonl` and `results/metrics_test_llm_names_pop.csv`; add them if the TA should be able to re-score the LLM rows without a GPU.
- Section 6 no longer says why some baselines were skipped (the rubric asks why baselines were chosen); restore one sentence if space allows.
- Slides (8 minutes, 30% of the grade, due 2026-12-14 23:59, talk 2026-12-15) not started. Suggested outline: question and cold-start setting, leakage-safe benchmark (leak demo 0.716 to 0.994), three representations (Figure 1), results (backtest 0.614 / 0.621 / 0.558, frozen test 0.566 / 0.565 / 0.527), LLM reranker below MostPop (0.37 to 0.40 vs 0.491), cost and recommendation, limitations.
