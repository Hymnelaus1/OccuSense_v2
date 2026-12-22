"""Rebuild every table, figure and saved model from the raw data."""
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["eda", "tuning", "two_stage", "dimred", "ablation", "final_analysis"]

for step in STEPS:
    start = time.time()
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, str(Path(__file__).parent / "src" / f"{step}.py")], check=True)
    print(f"=== {step} finished in {time.time() - start:.0f} s", flush=True)
