# Paper space plan: what to trim to fit the new figures

State of `report/main.tex` (XeLaTeX, ACL format): **8 pages, 9 tables, 1 figure, about 2,970 words of prose (about 370 column lines)**.
One two-column page is about 110 column lines. Estimates below are in column lines; the page limit is not known to me, so tell me the limit and I will fit to it.

## Where the prose is now

| Section | Words | ~Lines |
|---|---|---|
| Introduction | 213 | 26 |
| Related work | 177 | 22 |
| Task and data (4 tables) | 507 | 63 |
| Data processing (KG, wiki, example) | 534 | 66 |
| Models and pipeline (1 figure) | 227 | 28 |
| Baselines and skipped models | 133 | 16 |
| Results (5 tables) | 525 | 65 |
| Analysis (faithfulness, cases, ablations, skill) | 371 | 46 |
| Conclusion, limitations, ethics | 279 | 34 |

## Trims, least damaging first

| # | Where | Proposal | Lines saved |
|---|---|---|---|
| 1 | Tables 2, 3, 4 (statistics, splits, grade counts) | Merge into one compact table; the grade mix is in `eda_grades_by_segment` and the repo | 14 |
| 2 | Related work | Cut from 177 to about 100 words (keep the 4 citations the argument needs) | 10 |
| 3 | Results, main comparison (363 words) | Keep one sentence per finding; the numbers live in the figures and Table 5 | 20 |
| 4 | Table 6 (pairwise) -> `res_forest_pairs` | Same information, adds the intervals visually | 10 (table) |
| 5 | Table 8 (slices, full width) -> `res_slices_forest` | Same information | 24 (table) |
| 6 | Table 9 (cost) + 71 words -> `res_cost_accuracy` | Figure shows build and serve cost against accuracy | 18 |
| 7 | Cases (141 words) | Keep one case in the text, the other two in `results/cases.md` | 9 |
| 8 | Wiki faithfulness paragraph | Halve it; the full review is in `results/wiki_faithfulness_review.md` | 8 |
| 9 | Models and pipeline | Pipeline figure to one column; trim text to about 170 words | 17 |
| 10 | Leakage control (159 words) | Shorten, add `res_leak_demo` | 8 |
| 11 | Ablations (129 words) and skill test (43 words) | Two sentences each; details in repo CSVs | 8 |
| 12 | Limitations (137 words) and conclusion (117) | Tighten by about a quarter | 9 |
| 13 | Data processing: KG and wiki descriptions | Shorten the KG edge list and wiki prompt description | 12 |
| 14 | Baselines and skipped models | One short paragraph | 6 |

Total available: about **150 lines, roughly 1.4 pages**, without dropping any result.

## What the figures cost (one column, 3.0 in wide, including the caption)

See `docs/figures/extra/INDEX.md` for every figure. Recommended set:

| Figure | Lines (1 col) | Replaces | Net |
|---|---|---|---|
| `res_cold_start_buckets` (new result: structure helps brand-new competitions, 0.18 to 0.40) | about 16 | nothing | +16 |
| `res_forest_pairs` | about 14 | Table 6 | +4 |
| `res_slices_forest` | about 16 | Table 8 | -8 |
| `res_cost_accuracy` | about 14 | Table 9 + text | -4 |
| `res_leak_demo` | about 15 | 3 lines of prose | +12 |
| `eda_late_submissions` (data-quality finding) | about 14 | 6 lines of prose | +8 |
| `res_per_window_lines` | about 19 | some backtest prose | +12 |
| `res_ablation`, `res_skill_test` (optional) | about 17 + 13 | about 17 lines of prose | +13 |

Adding all of these costs about **+50 net lines** before trimming; trims #1-#14 free about 150, so the paper would end up roughly **0.9 page shorter than now**.

## One thing to decide first

`res_cold_start_buckets` is not in the paper at all today and is the most direct answer to the research question. I would add it even if nothing else changes.

## Practical note

The figures are drawn at about 7 in wide. When you choose which to use, I will regenerate those at the exact column or page width with 7-8 pt fonts and write them as PDFs for LaTeX (a few minutes).
