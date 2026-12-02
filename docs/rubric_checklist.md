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
| Contributions of each member + AI usage before the references (counts toward the 6 pages) | TODO: placeholders in the paper, the team must fill them |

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
| Contributions and AI use | 3 | last section | TODO |

## What the team still has to do or decide
1. Fill in the per-member contributions and confirm the AI-usage statement (it names Claude Code; edit to what is true for the team).
2. Spot-check the reasons audit (`results/reason_audit.csv`) yourselves; the paper says it was one AI rater. Replace the wording if you re-rate.
3. Student IDs are in `report/authors.tex` only (the repo is public). Do not commit that file or the PDF unless you decide to publish the IDs.
4. Slides (8 minutes, 30% of the grade) and the optional LLM TA Judge bonus (+6%); I could not open the judge page.
5. Check that the GitHub repo (code, question files, README) is accessible to the TA.
