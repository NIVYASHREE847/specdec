# specdec — Faster LLM inference with speculative decoding

Final-year Deep Learning PBL project: speculative decoding with an EAGLE-style draft
head, a confidence-adaptive draft tree, fused Triton kernels and a quantized KV cache.
Goal: 2–3x faster than plain vLLM with identical greedy (temperature 0) outputs.

- Development model: `Qwen/Qwen2.5-1.5B-Instruct` on a Kaggle/Colab **T4** (16 GB, FP16 only).
- Final model: `meta-llama/Llama-3.1-8B-Instruct` on a rented **A100 / L40S**.
- Laptop: CPU only, runs the unit tests.

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Repo skeleton, pinned requirements, environment check | code done, GPU check not run yet |
| 2 | vLLM baseline server + benchmark -> `bench/results/baseline.csv` | code done, no GPU results yet |
| 3 | Reference speculative decoding in PyTorch | next |
| 4–8 | Draft head, adaptive tree, Triton kernels, vLLM integration, demo | later |

## Layout

```
common/        env_check.py (Phase 1), gpu.py (NVML memory sampler), metrics.py, hub.py (HF Hub save/restore)
baseline/      serve.py (start/stop vLLM in background), client.py (streaming client), benchmark.py
bench/         prompts/baseline_prompts.jsonl (32 fixed prompts), results/*.csv|json
tests/         CPU-only unit tests + fake OpenAI server for an end-to-end benchmark test
reference/ draft_head/ tree/ kernels/ integration/ demo/ docker/   (later phases)
```

## Laptop (CPU) — unit tests

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements-cpu.txt
python -m pytest
python -m common.env_check
```

## Kaggle / Colab (T4) — Phases 1 and 2

Kaggle settings: *Accelerator = GPU T4 x2*, *Internet = on*, secret `HF_TOKEN` (write token).
Everything runs in its own Python 3.11 environment (`/tmp/venv`), so the Python version and
packages that ship with Kaggle/Colab do not matter. Recreate it in each new session.

```python
# cell 1: code + secrets
!git clone https://github.com/<you>/specdec.git
%cd specdec
import os
from kaggle_secrets import UserSecretsClient          # Colab: from google.colab import userdata
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["SPECDEC_HUB_REPO"] = "<hf-user>/specdec-artifacts"
```
```python
# cell 2: Python 3.11 environment with exact versions of every package (takes several minutes)
!pip install -q uv
!uv venv --seed --python 3.11 /tmp/venv
!uv pip install -q --python /tmp/venv/bin/python -r requirements-gpu.lock.txt
```
```python
# cell 3: Phase 1 check
!/tmp/venv/bin/python -m common.env_check --smoke --freeze --require-gpu
!/tmp/venv/bin/python -m pytest
```
```python
# cell 4: Phase 2 baseline (start vLLM, benchmark bs 1/4/16, stop, push to Hub)
!/tmp/venv/bin/python -m common.hub pull --pattern "bench/results/*"   # error on the first run is normal
!/tmp/venv/bin/python -m baseline.benchmark --launch-server --push-to-hub
```

Debug a failed server start: `!tail -n 80 logs/vllm_8000.log`.

## Measurement rules

- Greedy decoding, exactly 256 output tokens per request (`ignore_eos`), prefix caching off.
- Batch size B = B concurrent requests. 2 warm-up runs discarded, then 5 measured runs.
- Reported value = median of the 5 per-run medians. Every run is in `baseline_runs.csv`.
- Any failed request aborts the benchmark: no number is ever reported from a bad run.
