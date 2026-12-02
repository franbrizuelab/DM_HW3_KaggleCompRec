# HW3 plan: remaining work, rates, timeline

> **Newer status is in the section "Update (evening of Dec 2)" at the bottom; the tables below are the morning plan, kept as history.**

Written 2026-12-02 18:00 local. Deadline Dec 14 23:59; spec says freeze settings and run test once by **Dec 9**.
Numbers below are estimates unless marked "measured". Update this file as jobs finish.

## Why the plan changed (diagnostics run at ~17:55, validation set)

| Finding | Evidence | Consequence |
|---|---|---|
| Task is dominated by item-level popularity | top-2 competitions take 46-96% of joins per snapshot; a non-personalised oracle (true future join counts, no user info) gets NDCG@3 0.764; P0 gets 0.750 | personalisation headroom is only ~0.76 -> 1.0; any KG gain must come from there |
| P0 does not personalise | P0 without its one user feature: 0.744 vs 0.750 | P0 is effectively a popularity/attribute model |
| User-bootstrap CI is overconfident | P0 - MostPop: users [+0.086,+0.101] vs competitions [-0.037,+0.221] (16 clusters) | need competition-clustered CIs as primary |
| Val/test have very few distinct items | 21 val, 27 test competitions | rolling-origin backtest for ~150 competitions |
| KG (P1 v1) below P0 on val | 0.719-0.722 vs 0.750-0.752; P1 wins in 2/6 snapshots | diagnose (feature-group ablations, relative features) |
| Finish-quality half of the task barely measured | ~1.2 positives per question, grades mostly reweight questions | direct test: predict finish percentile of joined pairs |
| Val-based tuning is noisy | NDCG@3 0.66-0.75 across an 8-config grid | choose settings on blocked time folds in train |

## Work packages

Status: DONE / RUNNING / TODO. "Rate" = how fast it is progressing now (measured where stated).

| # | Package | Status | Done | Rate / cost | Depends on |
|---|---|---|---|---|---|
| 1 | Environment: venv, Ollama (user-local), Qwen3-8B, Kaggle token, LaTeX | DONE | 100% | Ollama ~65 tok/s (measured), Vulkan | - |
| 2 | Download + Parquet conversion (7 tables) | DONE | 100% | 7 s convert (measured) | 1 |
| 3 | Items / interactions / cleaning rules (incl. late-submission rule) | DONE | 100% | seconds | 2 |
| 4 | Question files train/val/test (frozen) | DONE | 100% | 17 s (measured) | 3 |
| 5 | `asof` views + leakage tests (synthetic, mutation-checked) | DONE | 100% | 0.2 s | 3 |
| 6 | Baselines: random, MostPop, Content-KNN (val) | DONE | 100% | 9 s (measured) | 4 |
| 7 | P0 features + LambdaRank (3 seeds, val) | DONE | 100% | 16 s + 15 s (measured) | 4 |
| 8 | P1 KG build + features + LambdaRank (val) | DONE (v1) | 100% build, diagnosis 0% | 17 s + 15 s | 4 |
| 9 | Wiki generation, 681 pages (Qwen3-8B) | DONE | 100% | 39.3 min for 673 pages with 4 parallel + CPU contention (measured); 1,063 prompt + 80 output tokens/page, 0 errors | 1 |
| 10 | Paper skeleton (ACL LaTeX, 6 pp, real stats, worked example) | DONE (skeleton) | ~45% of final text | - | 3-8 |
| 11 | Evaluator upgrades: competition-cluster bootstrap (primary CI), keep user bootstrap, non-personalised oracle ceiling, HitRate@1, per-snapshot tables | TODO | 0% | ~30 min my time | 4,6,7 |
| 12 | P2: embed Wiki pages (CPU), similarity features, LambdaRank P2 | TODO | 0% | embeddings ~2 min, rest minutes | 9 |
| 13 | Rolling-origin backtest: ~8-10 half-year windows 2021-2025H1, P0/P1/P2 per fold, cluster CIs, blocked-fold tuning | TODO | 0% | ~45-60 min my time, minutes compute | 11,12 |
| 14 | KG diagnosis: feature-group ablations, within-question relative features, unknown-dtype check | TODO | 0% | ~45 min | 8,13 |
| 15 | Direct skill test: predict finish percentile of joined (user, comp) pairs; P0 vs P1 vs P2 vs user-mean baseline | TODO | 0% | ~30 min | 8,12 |
| 16 | Real-data leakage run + leak demo (rebuild val with cutoff s+30d) | TODO | 0% | ~25 min | 5 |
| 17 | LLM track: `09_llm_rerank.py`, 3 prompt variants within +-500 tokens, tune on 100 val q, time 20 q, token/second logs | TODO | 0% | script ~60 min; val tune 100x3 prompts ~35-60 min locally (corrected, see below) | 8,9 |
| 18 | FREEZE all settings (writes a frozen config + git tag) | TODO | - | 15 min | 11-17 |
| 19 | Test run, once: all baselines, LambdaRank P0/P1/P2 (3 seeds), LLM 600 q x 3 variants | TODO | 0% | LightGBM minutes; LLM 1,800 prompts ~3-4.5 h locally (corrected from 45-75 min; derived from the measured Wiki throughput of 3.5 s per 1,063-in/80-out page with 4 parallel, scaled to ~1,500 in/~200 out); run overnight | 18 |
| 20 | Bootstrap CIs, slices (4), cost table, SHAP/importance, cases (help/hurt/differ) | TODO | 0% | ~2-3 h my time | 19 |
| 21 | Wiki faithfulness check (50 pages) + LLM-reason faithfulness | TODO | 0% | ~40 min | 9,19 |
| 22 | Paper: fill all TODOs, verify bibliography, polish, slides | TODO | 0% | ~1.5-2 days incl. slides | 20,21 |

Core experiment packages (1-9, 11-21): 9 done of 20 -> 45% by count, ~35% by remaining effort (Wiki finished 18:05).

## Timeline (local time, my working time is the bottleneck; GPU jobs overlap)

| When | What | Package |
|---|---|---|
| Dec 2 18:05 | Wiki done (681 pages); repo initialised and committed | 9 |
| 18:05-18:40 | Evaluator upgrades, oracle ceiling, per-snapshot tables | 11 |
| 18:40-19:15 | Embeddings, P2 features, P2 LambdaRank on val | 12 |
| 19:15-20:30 | Rolling backtest + KG diagnosis (CPU) | 13, 14 |
| 20:30-21:00 | Real-data leakage run + leak demo | 16 |
| 21:00-22:45 | LLM script, tune on 100 val q (35-60 min locally), time 20 q | 17 |
| 22:45-23:15 | **Freeze** settings, tag the repo | 18 |
| overnight | **Test run** (LambdaRank + LLM sample) | 19 |
| Dec 3 09:00-14:00 | Metrics, CIs, slices, cost table, finish-percentile test, SHAP | 15, 20 |
| Dec 3 14:00-18:00 | Cases, faithfulness check | 20, 21 |
| **Dec 3 ~18:00** | **All paper data complete** | |
| Dec 4 | Fill every TODO in the paper | 22 |
| Dec 5 | Full draft, bibliography check | 22 |
| Dec 6-9 | Buffer, slides, rehearsal (spec freeze date Dec 9 is met with 6 days to spare) | |

Slip risks, in order of likelihood: (a) KG diagnosis open-ended -> time-box at 45 min, report whatever it shows;
(b) LLM prompts slower than measured -> shrink sample to 300 (spec fallback); (c) Wiki embeddings model download issues;
(d) the avatar stack being restarted would take 4-5 GB of VRAM and force the LLM to CPU.

## Decision points

- Keep NDCG@3 as the main metric (median candidates 8-9 < 10, spec rule).
- Rolling backtest is an addition to, not a replacement for, the spec's single frozen test window.
- If KG stays <= P0 after diagnosis: report it as a finding (spec risk table), supported by slices and the finish-percentile test.

## Correction (18:40): local LLM throughput

My earlier 45-75 min for 1,800 test prompts was optimistic. The Wiki run measured 3.5 s per page effective (1,063 prompt + 80 output
tokens, 4 parallel, CPU contention). Reranking prompts are ~1,500 in / ~200 out, so ~6-9 s effective each: 1,800 prompts = 3-4.5 h
(the spec's own estimate was 2.5-5 h). Still fits overnight. Prompt tuning on 300 prompts costs 35-60 min locally. A rented GPU would cut
only that and a full-test run; see the rental analysis in the session notes. Avatar stack: started only by `web/run_web.sh` / `./start.sh`
(supervisor.py respawns its children); no boot service, cron or autostart entry exists.

## Update (evening of Dec 2)

Done since the tables above were written: evaluator upgrades (11), Wiki embeddings and P2 (12), rolling backtest (13), boundary-label
leak check, LLM prompts + rented-GPU runner + parser, validation runs of all three LLM variants (17, validation part), README figures.

### What the new evidence changed
| Evidence | Consequence for the plan |
|---|---|
| 9-window backtest, 153 competitions: P1 and P2 beat P0 in 9/9 windows, CIs over competitions exclude 0; P2 vs P1 not distinguishable | The paper's main claim is now "structure helps the trained ranker, wiki ~ KG", argued on the backtest; the spec's single test window is a second, lower-powered confirmation |
| Zero-shot Qwen3-8B reranker: 0.44-0.50 NDCG@3 with a popularity cue, ~0.30-0.35 without; wiki/KG text does not help | LLM track is reported as a negative / cost result; no more prompt iterations needed beyond freezing the popularity-cue prompt |
| Boundary-label leak: 564/78,951 training questions, validation moves <= 0.006 | Keep `--purge-before` on for the final run |
| Rented GPU (Modal L40S, vLLM): ~0.12-0.14 s per prompt | Test LLM run (1,800 prompts) is ~5 min of generation plus ~2.5 min model load, not an overnight job |

### Remaining, in order
| # | Job | Est. |
|---|---|---|
| a | KG ablations (feature groups: path counts, per-datatype skill, teammates, user activity), 45-minute cap | 45 min |
| b | Real-data leakage run of `tests/test_leakage.py` + leak demo (rebuild validation with cutoff s+30d) | 25 min |
| c | Skill test: predict finish percentile of joined pairs for P0 / P1 / P2 vs user-mean baseline | 30 min |
| d | Freeze: write frozen config + tag; build the 600-question test prompt file (popularity-cue prompt) | 20 min |
| e | Single test run: baselines, LambdaRank P0/P1/P2 x 3 seeds (purged), LLM 600 x 3, bootstrap, per-window and slice tables | 1 h compute, 1 h of my time |
| f | Slices (4), cost table (Wiki build, KG build, LLM sec/tokens, GPU), SHAP / gain importance, cases, 50-page Wiki faithfulness check | 3-4 h |
| g | Paper: fill TODOs, verify bibliography, slides | 1.5-2 days |

Target: all paper data complete **Dec 3 afternoon**, earlier than the morning plan because the LLM test run no longer needs an overnight slot.

## Final update (evening of Dec 2)

All experiments are done: frozen test run (tag `frozen-2026-12-02`), 10-window backtest, slices, cost table, case studies, Wiki faithfulness
check, LLM test run, ablations, skill test, leak demo. Open items are writing-only:
1. member names and emails in the paper and README (needs the team);
2. verify the remaining bibliography entries (three were checked on the web; the rest were written from memory);
3. confirm the ethics statement against course requirements;
4. polish, optional LightGCN one-run demonstration (not done), slides and rehearsal.
