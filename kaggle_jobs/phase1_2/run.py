"""Kaggle script job: Phase 1 GPU check + Phase 2 vLLM baseline on a T4.

Push from the laptop:
    kaggle kernels push -p kaggle_jobs/phase1_2 --accelerator NvidiaTeslaT4
Fetch the results:
    kaggle kernels output <user>/specdec-phase1-2 -p kaggle_out
"""
import os
import shutil
import subprocess
import sys

REPO = "https://github.com/NIVYASHREE847/specdec.git"
SRC = "/tmp/specdec"  # keep the clone out of /kaggle/working so only results are saved
OUT = "/kaggle/working/out"
PY = "/tmp/venv/bin/python"


def sh(cmd, cwd=None, check=True):
    print(f"\n$ {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=cwd).returncode
    print(f"[exit {rc}]", flush=True)
    if check and rc != 0:
        raise SystemExit(f"FAILED ({rc}): {cmd}")
    return rc


os.makedirs(OUT, exist_ok=True)
try:
    sh("nvidia-smi")
    sh(f"git clone --depth 1 {REPO} {SRC}")
    sh("git log --oneline -1", cwd=SRC)
    sh(f"{sys.executable} -m pip install -q uv")
    sh("uv venv --seed --python 3.11 /tmp/venv")
    sh(f"uv pip install -q --python {PY} -r requirements-gpu.lock.txt", cwd=SRC)
    sh(f"{PY} -m common.env_check --smoke --freeze --require-gpu", cwd=SRC)
    sh(f"{PY} -m pytest", cwd=SRC)
    sh(f"{PY} -m baseline.benchmark --launch-server", cwd=SRC)
finally:
    for d in ("bench/results", "logs"):
        if os.path.isdir(f"{SRC}/{d}"):
            shutil.copytree(f"{SRC}/{d}", f"{OUT}/{d}", dirs_exist_ok=True)
    if os.path.exists(f"{SRC}/logs/vllm_8000.log"):
        sh(f"tail -n 80 {SRC}/logs/vllm_8000.log", check=False)
