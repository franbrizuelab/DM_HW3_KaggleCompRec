"""Run LLM-reranker prompts on a rented GPU (Modal) with vLLM. Usage:
    modal run modal_runner/llm_batch.py --inp data/llm/val_300.jsonl --out results/llm/val_300_out.jsonl [--limit 60]
Only prompts leave this machine (public competition text + pseudonymous history); outputs come back as JSONL.
Same model for every variant (Qwen/Qwen3-8B, bf16), temperature 0, thinking mode off. Timings are written next to the output for the cost table.
No credentials live in this file; Modal reads them from ~/.modal.toml.
"""
import json
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-8B"
GPU = "L40S"
app = modal.App("hw3-llm-rerank")
cache = modal.Volume.from_name("hw3-hf-cache", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm", "huggingface_hub").env({"HF_HOME": "/cache"})


@app.cls(image=image, gpu=GPU, volumes={"/cache": cache}, timeout=3600, scaledown_window=60)
class Ranker:
    @modal.enter()
    def load(self):
        from vllm import LLM

        t = time.time()
        self.llm = LLM(MODEL, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.90, enable_prefix_caching=True)
        self.load_s = time.time() - t
        cache.commit()

    @modal.method()
    def run(self, rows: list[dict]) -> dict:
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0, max_tokens=500)
        t = time.time()
        outs = self.llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows], sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        dt = time.time() - t
        res = [{"id": r["id"], "text": o.outputs[0].text, "prompt_tokens": len(o.prompt_token_ids), "out_tokens": len(o.outputs[0].token_ids)} for r, o in zip(rows, outs)]
        return {"results": res, "gen_seconds": dt, "load_seconds": self.load_s}


@app.local_entrypoint()
def main(inp: str, out: str, limit: int = 0):
    rows = [json.loads(l) for l in open(inp)]
    if limit:
        rows = rows[:limit]
    t = time.time()
    r = Ranker().run.remote(rows)
    wall = time.time() - t
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(json.dumps(x) for x in r["results"]) + "\n")
    toks_in = sum(x["prompt_tokens"] for x in r["results"]); toks_out = sum(x["out_tokens"] for x in r["results"])
    meta = {"model": MODEL, "gpu": GPU, "prompts": len(rows), "gen_seconds": r["gen_seconds"], "load_seconds": r["load_seconds"], "client_wall_seconds": wall,
            "prompt_tokens": toks_in, "out_tokens": toks_out, "sec_per_prompt": r["gen_seconds"] / len(rows)}
    Path(out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
