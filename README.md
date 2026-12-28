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
| 1 | Repo skeleton, pinned requirements, environment check | checked on a T4 |
| 2 | vLLM baseline server + benchmark -> `bench/results/baseline.csv` | measured on a T4, see below |
| 3 | Reference speculative decoding in PyTorch | measured on a T4, see below |
| 4 | Draft head: data, training, evaluation, export | short T4 test run and resume work (5.4 GiB peak); full training not finished |
| 5 | Adaptive draft tree and tree mask | CPU tests pass; needs the trained head |
| 6 | Triton kernels (tree attention, INT4 KV cache) | match the PyTorch reference on a T4 and measured there, see below |
| 7 | vLLM export and our own tree server | CPU tests pass; not run on a GPU |
| 8 | Split-screen demo, Grafana, Docker Compose | tested with fake servers only; Docker setup not run |

Not written yet: training the head on the quantized cache, and the
MT-Bench / HumanEval / GSM8K speed runs.

### Phase 2 result: plain vLLM 0.8.5 (Tesla T4, FP16, Qwen2.5-1.5B, median of 5 runs)

| batch size | TTFT ms | TPOT ms | tok/s per request | total tok/s | peak GPU memory | KV cache used |
|---|---|---|---|---|---|---|
| 1 | 49.8 | 15.89 | 62.4 | 62.4 | 12263 MB | 0.1 % |
| 4 | 96.5 | 16.65 | 59.0 | 235.9 | 12267 MB | 0.4 % |
| 16 | 248.8 | 20.06 | 47.8 | 763.5 | 12955 MB | 1.7 % |

Peak memory is mostly vLLM's own reservation (`--gpu-memory-utilization 0.85`).

### Phase 6 result: one attention call, milliseconds (Tesla T4, 16 tree tokens, median of 5 runs)

| batch size | cached tokens | PyTorch FP16 | Triton FP16 | PyTorch INT4 | Triton INT4 |
|---|---|---|---|---|---|
| 1 | 512 | 0.16 | 0.09 | 0.49 | 0.10 |
| 1 | 2048 | 0.44 | 0.18 | 0.70 | 0.14 |
| 1 | 8192 | 1.01 | 0.38 | 1.84 | 0.51 |
| 4 | 512 | 0.17 | 0.10 | 0.50 | 0.10 |
| 4 | 2048 | 0.62 | 0.24 | 1.38 | 0.30 |
| 4 | 8192 | 2.87 | 0.80 | 5.91 | 1.14 |
| 16 | 512 | 0.68 | 0.20 | 1.37 | 0.24 |
| 16 | 2048 | 2.50 | 0.59 | 5.39 | 0.79 |
| 16 | 8192 | 11.52 | 2.17 | 23.83 | 3.04 |

Random inputs with Qwen2.5-1.5B shapes. These are single attention calls, not end-to-end speed.
The INT4 cache is 2.7x to 3.6x smaller than FP16. In most cases Triton INT4 is slower than Triton
FP16 (up to 1.4x), because it also has to unpack the numbers.

### Phase 3 result (Tesla T4, FP16, batch size 1, median of 5 runs)

Target Qwen2.5-1.5B, draft Qwen2.5-0.5B, compared with plain **PyTorch**, not vLLM.

| k | tok/s | vs plain (32.1 tok/s) | tau | identical outputs |
|---|---|---|---|---|
| 2 | 29.7 | 0.92x | 2.53 | 8 of 8 |
| 4 | 25.8 | 0.80x | 3.51 | 7 of 8 |
| 6 | 22.9 | 0.71x | 4.23 | 7 of 8 |

This is slower than plain decoding: one draft token costs about 26 ms and a full target pass
31 ms. The one-layer draft head is meant to remove that cost. The one differing prompt changes
at a token where the top two FP16 logits are tied (gap 0.0000).

## Layout

```
common/        env_check.py (Phase 1), gpu.py (NVML memory sampler), metrics.py, hub.py (HF Hub save/restore)
baseline/      serve.py (start/stop vLLM in background), client.py (streaming client), benchmark.py
bench/         prompts/baseline_prompts.jsonl (32 fixed prompts), results/*.csv|json
tests/         CPU-only unit tests + fake OpenAI server for an end-to-end benchmark test
reference/     specdec.py (greedy + sampling), compare.py (T4 comparison with plain PyTorch)
draft_head/    data.py, model.py, loss.py, train.py (resumable), generate.py, eval.py (tau on MT-Bench)
tree/          build.py (adaptive tree), masks.py, generate.py, compare.py (chain vs fixed vs adaptive)
kernels/       quant.py (INT4 KV), reference.py (PyTorch), tree_attention.py (Triton), bench.py
integration/   attention.py (Triton kernel + INT4 cache inside the model), export_vllm.py (head -> vLLM EAGLE format), server.py (tree server, port 8001)
demo/ docker/  gateway and split-screen page; Compose, Prometheus, Grafana
kaggle_jobs/   submit.py (run the local code as a private Kaggle T4 job)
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
!uv pip uninstall --python /tmp/venv/bin/python hf-xet
!/tmp/venv/bin/python -m common.fetch Qwen/Qwen2.5-1.5B-Instruct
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
