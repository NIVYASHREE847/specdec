"""Download the CSV/JSONL results and log of a finished Kaggle job and print a summary.

    python kaggle_jobs/show.py bench-v2
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"timestamp_utc", "gpu_name", "dtype", "model", "target", "engine_flags", "vllm_version", "gpu_total_mb", "warmup_runs",
        "peak_kv_cache_usage_pct", "widths", "runs", "e2e_ms"}

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
name = sys.argv[1]
out = ROOT / "kaggle_out" / name
out.mkdir(parents=True, exist_ok=True)
subprocess.run(["kaggle", "kernels", "output", f"niviivin/specdec-{name}", "-p", str(out), "--file-pattern", r"\.(csv|jsonl)$"],
               capture_output=True, timeout=110)
for f in sorted(out.glob("out/bench/results/*.csv")):
    old = ROOT / "bench" / "results" / f.name
    if f.name.endswith("_runs.csv") or (old.exists() and old.read_text().split() == f.read_text().split()):
        continue  # only results that are new
    print("==", f.name)
    for i, r in enumerate(csv.DictReader(open(f, newline="", encoding="utf-8"))):
        keep = {k: v for k, v in r.items() if k not in SKIP}
        if i == 0:
            print(*keep, sep=" | ")
        print(*keep.values(), sep=" | ")
for f in out.glob("*.log"):
    text = "".join(d["data"] for d in json.load(open(f, encoding="utf-8")))
    print("== log")
    for line in text.splitlines():
        if re.search(r"^\$ /tmp|\[exit [1-9]|FAILED|Error|time limit|^saved|identical=| passed| failed", line):
            print(line[:260])
