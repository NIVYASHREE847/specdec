"""Download models before a job needs them, retrying when the connection breaks.

    python -m common.fetch Qwen/Qwen2.5-1.5B-Instruct

Uninstall hf-xet first (`uv pip uninstall hf-xet`). On Kaggle its downloader failed with
"CAS service error ... IncompleteBody", and huggingface_hub 0.30.2 has no setting to turn it
off. Without the package, huggingface_hub uses plain HTTPS and continues partial files.
"""
from __future__ import annotations

import os
import sys
import time

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model"]


def fetch(repo: str, attempts: int = 5, wait: float = 10, patterns: list[str] = PATTERNS) -> str:
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")  # seconds; the default of 10 broke a Kaggle job
    from huggingface_hub import snapshot_download

    for n in range(1, attempts + 1):
        try:
            return snapshot_download(repo, allow_patterns=patterns)
        except Exception as e:  # last failure is raised, never hidden
            print(f"{repo}: attempt {n}/{attempts} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            if n == attempts:
                raise
            time.sleep(wait * n)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for name in sys.argv[1:]:
        print(f"{name}: {fetch(name)}", flush=True)
