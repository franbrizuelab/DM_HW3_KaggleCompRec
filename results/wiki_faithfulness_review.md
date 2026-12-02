# Wiki faithfulness review (50 pages, seed 0)

Layer 1, automatic, all 50 pages (`src/15_wiki_faithfulness.py`, `results/wiki_faithfulness.csv`):
- format correct (header, Task, Data/Metric, Domain, Suits): 50/50
- data type from the allowed set: 50/50 (one page says "unknown")
- Metric line equals the source metric string: 50/50 (the checker reported 49/50; the one miss, page 10014, is a parsing artifact: the metric name itself contains a comma)
- direction ("higher/lower is better") equals the source: 50/50 (same artifact)
- numbers in the page that are absent from the input: 0 pages
- content words of the Task/Domain/Suits lines that do not occur in the input text: mean 5.0 per page, 26.6% of such words; the examples are generic vocabulary (capable, handle, models, analytics, processing), not facts

Layer 2, manual: the five highest-risk pages (most ungrounded words, plus the flagged one) were read against their source fields.
| page | verdict |
|---|---|
| 4406 Denoising Dirty Documents | supported (subtitle "Remove noise from printed text", OCR link in the overview) |
| 10014 Flavours of Physics | supported (CERN, rare decay) |
| 19989 Global Wheat Detection | plausible but not supported by the source excerpt: "overlapping and varied orientations of wheat heads" |
| 40898 Lux AI 2022 - Beta | **unsupported claim**: "Data: text" for a game simulation; the source mentions no text data |
| 61446 SenNet + HOA | not individually read (listed by the automatic layer only) |

So among the pages read: 2 fully supported, 1 plausible-but-unsupported inference, 1 clear error. A full manual audit of all 50 was not done; do not extrapolate an error rate from five hand-picked pages.

Data type versus the independent KG mapping: both give a concrete type on 33 of 50 pages and agree on 29 (88%). The wiki gives a concrete type on 49 of 50 pages, the KG rules on 33. Of the four disagreements, PLAsTiCC (time series, light curves) and Wikipedia Image/Caption Matching (mixed) favour the wiki.

LLM reasons (`results/llm_reason_grounding.json`, 600 frozen test questions): 16,117 reasons; the share that cite a number is 2.5% (names), 6.4% (wiki), 36.4% (KG); **no reason cites a number that is absent from its prompt**. This does not check that a number is attached to the right competition.
