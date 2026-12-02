"""Run the 9 feature-set configs of src/08d_backtest_ext.py in parallel on Modal CPU containers (3 seeds x 10 windows each).
    modal run modal_runner/ext.py          -> results/ext_methods_*.csv
Only derived feature tables (public Meta Kaggle, pseudonymous ids) are uploaded. No credentials in this file.
"""
import io
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
app = modal.App("hw3-ext")
img = modal.Image.debian_slim(python_version="3.11").pip_install("polars", "lightgbm", "numpy", "pyarrow", "scikit-learn", "scipy").env({"KCR_DATA": "/data"}).add_local_dir(ROOT / "src", "/app/src").add_local_file(DATA / "parquet" / "items.parquet", "/data/parquet/items.parquet")
for sp in ("train", "val", "test"):
    for f in ("p0", "kg", "wiki", "vel", "knn", "mkv"):
        img = img.add_local_file(DATA / "features" / f"{f}_{sp}.parquet", f"/data/features/{f}_{sp}.parquet")


@app.function(image=img, cpu=6, timeout=3600)
def run(cfg: str) -> bytes:
    import importlib
    import sys
    sys.path.insert(0, "/app/src")
    m = importlib.import_module("08d_backtest_ext")
    buf = io.BytesIO(); m.run_config(cfg).write_parquet(buf); return buf.getvalue()


@app.local_entrypoint()
def main(only: str = ""):
    """Collect each config's per-question results and save it at once (so a later failure cannot lose finished work)."""
    import importlib
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    m = importlib.import_module("08d_backtest_ext")
    cfgs = only.split(",") if only else list(m.CFG)
    out = ROOT / "results" / "ext_tmp"; out.mkdir(exist_ok=True)
    for c, b in zip(cfgs, run.map(cfgs)):
        (out / f"{c.replace('+', '_')}.parquet").write_bytes(b); print("saved", c, flush=True)
