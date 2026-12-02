# Cost table (measured unless marked estimate)

| Stage | Item | Cost | Hardware |
|---|---|---|---|
| Build (once) | Wiki pages: 681 pages, Qwen3-8B (Ollama, 4 parallel, local RTX 2080 Ti, Vulkan) | 39.3 min wall for 673 pages (3.5 s/page effective); 1063 prompt + 80 output tokens per page | GPU (local) |
| Build (once) | Wiki embeddings, all-MiniLM-L6-v2 | 7.5 s for 681 pages | CPU |
| Build (once) | KG static edges + features, train+val (657k question-candidate rows) | about 17 s | CPU |
| Build (once) | Wiki similarity features, train+val | about 32 s | CPU |
| Build (once) | P0 features, train+val | about 16 s | CPU |
| Model | LightGBM LambdaRank, one feature set, 3 seeds | about 15 s per feature set | CPU, 6 threads |
| Model | Rolling backtest, 9 windows x 3 sets x 3 seeds | about 8 min | CPU |
| Model | 22 KG-ablation configurations (9 windows each), in parallel | a few minutes wall on Modal (about 20 min sequential) | Modal CPU |
| Inference | LLM reranker, 1,800 prompts (600 test questions x 3 variants) | 298 s generation (0.166 s/prompt) + 91 s model load; 426 s client wall | Modal L40S, vLLM, bf16 |
| Inference |   mean prompt tokens: names / wiki / KG | 596 / 1122 / 1026 (output about 221) | - |
| Inference |   same prompts on the local GPU (estimate, not run) | about 6-9 s/prompt, i.e. 3-4.5 h | local RTX 2080 Ti (estimate) |
| Inference | LambdaRank serving, per question (measured on the 8,188 test questions): features 0.18 ms (raw) / +0.22 ms (KG) / +0.50 ms (wiki similarity), scoring about 0.012 ms | 0.2 to 0.9 ms per question in total | CPU |

Modal list price for an L40S is on the order of $2/hour, so all the LLM runs of this project (about 18 GPU-minutes in total, including the smoke test and model loads) cost well under $1; check the Modal dashboard for the exact figure.
