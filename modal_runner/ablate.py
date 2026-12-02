"""Run all KG-ablation configs of src/08c_ablate.py in parallel on Modal CPU containers.
    modal run modal_runner/ablate.py
Only derived feature tables (public Meta Kaggle, pseudonymous ids) are uploaded; results come back as a CSV. No credentials in this file.
"""
import io
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
app = modal.App("hw3-ablate")
image = (
    modal.Image.debian_slim(python_version="3.11").pip_install("polars", "lightgbm", "numpy", "pyarrow", "scikit-learn")
    .env({"KCR_DATA": "/data"})
    .add_local_dir(ROOT / "src", "/app/src")
    .add_local_file(DATA / "parquet" / "items.parquet", "/data/parquet/items.parquet")
    .add_local_file(DATA / "features" / "p0_train.parquet", "/data/features/p0_train.parquet")
    .add_local_file(DATA / "features" / "p0_val.parquet", "/data/features/p0_val.parquet")
    .add_local_file(DATA / "features" / "kg_train.parquet", "/data/features/kg_train.parquet")
    .add_local_file(DATA / "features" / "kg_val.parquet", "/data/features/kg_val.parquet")
    .add_local_file(DATA / "features" / "wiki_train.parquet", "/data/features/wiki_train.parquet")
    .add_local_file(DATA / "features" / "wiki_val.parquet", "/data/features/wiki_val.parquet")
)


@app.function(image=image, cpu=6, timeout=1800)
def run(cfg: str) -> bytes:
    import sys
    sys.path.insert(0, "/app/src")
    import importlib
    ab = importlib.import_module("08c_ablate")
    buf = io.BytesIO()
    ab.run_config(cfg).write_parquet(buf)
    return buf.getvalue()


@app.local_entrypoint()
def main(only: str = ""):
    import sys
    import polars as pl
    sys.path.insert(0, str(ROOT / "src"))
    import importlib
    ab = importlib.import_module("08c_ablate")
    cfgs = only.split(",") if only else ab.all_configs()
    res = {}
    for cfg, b in zip(cfgs, run.map(cfgs)):
        res[cfg] = pl.read_parquet(io.BytesIO(b))
        print("done", cfg, flush=True)
    q = pl.concat([pl.read_parquet(DATA / "questions" / f"{s}.parquet") for s in ("train", "val")])
    out = ab.summarize(res, q)
    out.write_csv(ROOT / "results" / "ablation_kg.csv")
    with pl.Config(tbl_cols=-1, tbl_rows=40, float_precision=3, tbl_width_chars=220, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print(out)
