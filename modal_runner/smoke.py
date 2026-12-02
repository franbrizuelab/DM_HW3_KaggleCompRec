"""Smoke test: confirm Modal can start a GPU container, and measure start-up time. Costs a few cents at most."""
import subprocess
import time

import modal

app = modal.App("hw3-smoke")
image = modal.Image.debian_slim(python_version="3.11")


@app.function(image=image, gpu="L4", timeout=300)
def gpu_info() -> str:
    t = time.time()
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return f"{out} | ran in {time.time() - t:.1f}s"


@app.local_entrypoint()
def main():
    t = time.time()
    print("GPU container says:", gpu_info.remote())
    print(f"total wall time incl. container start: {time.time() - t:.1f}s")
