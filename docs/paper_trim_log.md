# Paper trim log (first modification)

Before: commit `d35ec47`, `report/main_before_trim.pdf` (8 pages, 9 tables, 1 figure, about 3,125 prose words).
After: `report/main.pdf` (**7 pages, 4 tables, 6 figures, about 2,540 prose words**). Page 7 is about half references, so roughly half a page is free.

| Section | Words before | after | Change |
|---|---|---|---|
| Abstract | 158 | 123 | -35 |
| Introduction | 213 | 189 | -24 |
| Related work | 177 | 127 | -50 |
| Task and data | 506 | 346 | -160 |
| Data processing | 534 | 431 | -103 |
| Models and pipeline | 227 | 129 | -98 |
| Baselines and skipped | 133 | 87 | -46 |
| Results | 525 | 569 | +44 (new section 7.2) |
| Analysis | 371 | 265 | -106 |
| Conclusion | 117 | 134 | +17 (rewritten around the cold-start finding) |
| Limitations | 137 | 109 | -28 |

## Replaced by a figure (only where the chart is clearly better)

| Was | Now | Why the chart is better |
|---|---|---|
| Table: pairwise comparisons (6 rows) | Fig. 3 forest plot | shows each interval against zero; the "windows won" count stays as a label |
| Table: slices (full width, 6 rows) | Fig. 5 forest plot, one column | the negative slice (new data type) is visible at a glance; the levels (raw, MostPop columns) are dropped |
| Table: costs (6 rows) | Fig. 6 accuracy vs serving time | five orders of magnitude between rankers and the LLM; build costs moved into the labels |
| 5-sentence leak-demo paragraph | Fig. 1 | 0.716 -> 0.994 is the point |

## Removed as tables, kept as one sentence
Dataset statistics (5 numbers) and rows per grade (grade shares 37/46/16%). The question-files table stays.

## Cut from the text
- Header: the "NYCU Data Mining, HW3" line; names in one row. Abstract: the build-cost sentence; the abstract is shorter and now states the cold-start result.
- Introduction: contributions as one paragraph; "time not money" sentence.
- Related work: five paragraphs to two; all citations kept.
- Cleaning: the 6-item list became one paragraph (all facts kept).
- Leakage: the test descriptions shortened.
- KG: lists of data types and metric families, the count of competitions without an organisation, the Halide/Lux AI examples.
- Wiki and LLM text: prompt details, the 526-token length gap, the parser note (accepts #number or competition id), the "4-bit" statement (it was wrong: the run is bf16), the hardware paragraph (driver 535, Vulkan, 65 tokens/s).
- Baselines: shorter skipped-models list.
- Results: the purge sentence (564 of 78,951 questions, at most 0.006), the validation-window numbers except the headline.
- Analysis: faithfulness examples and fractions, the third case ("KG and Wiki differ"), the add-one ablation numbers, the AUC.
- Limitations: five bullets to four (and the 4-bit error fixed).

## Added
- Section 7.2 "Brand-new competitions and complementary methods": Fig. 4 (NDCG@3 by prior teams of the joined competition) and a paragraph on join velocity, co-join ItemKNN, P3 and attribute Markov (post-freeze, exploratory), text only.
- New conclusion.

## Still in the repo, not in the paper
`results/cost_table.md` (token counts, embedding and LightGBM times), `results/cases.md`, `results/wiki_faithfulness_review.md`, all ablation and slice CSVs, and the 20 extra figures in `docs/figures/extra/` (INDEX.md).
