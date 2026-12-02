"""05b: embed the Wiki pages (CPU). Output: data/features/wiki_emb.parquet (CompetitionId, emb list[float32], L2-normalised).

Usage: python src/05b_embed.py [model]   default: sentence-transformers/all-MiniLM-L6-v2 (22M params, CPU is fine for 681 pages)
Each page is embedded once; it is only ever combined with a user's history through AsOf, so no future page enters a feature.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from asof import REPO, data_dir  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "sentence-transformers/all-MiniLM-L6-v2"

if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    files = sorted((data_dir() / "wiki").glob("*.md"), key=lambda p: int(p.stem))
    ids = [int(p.stem) for p in files]
    texts = [p.read_text() for p in files]
    t = time.time()
    m = SentenceTransformer(MODEL, device="cpu")
    E = m.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    (data_dir() / "features").mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"CompetitionId": ids, "emb": [e.tolist() for e in E]}).write_parquet(data_dir() / "features" / "wiki_emb.parquet")
    (REPO / "results" / "wiki_embed_cost.txt").write_text(f"model={MODEL} pages={len(ids)} dim={E.shape[1]} seconds={time.time() - t:.1f} device=cpu\n")
    print(f"embedded {len(ids)} pages, dim {E.shape[1]}, {time.time() - t:.1f}s")
