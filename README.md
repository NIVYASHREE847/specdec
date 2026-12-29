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
| 4 | Draft head: data, training, evaluation, export | trained on UltraChat examples 0-50,000 on a T4 (101 min); tau is low, see below |
| 5 | Adaptive draft tree and tree mask | measured on a T4: adaptive has higher tau than the fixed tree with fewer nodes, about equal speed, see below |
| 6 | Triton kernels (tree attention, INT4 KV cache) | match the PyTorch reference on a T4 and measured there, see below |
| 7 | vLLM export and our own tree server | measured on a T4: the head in vLLM is 1.04x to 1.15x plain vLLM for one user, slower for 4 or more; tree server slower than vLLM, see below |
| 8 | Split-screen demo, Grafana, Docker Compose | ran with the real model on two T4s, our side is slower than plain vLLM; Docker setup not run |

Co-training on the INT4 cache (`draft_head.train --kv int4`) was trained and measured on a T4: no benefit over the
same amount of normal training, see below.
The MT-Bench / HumanEval / GSM8K results (`bench/suite.py`) and the demo with the real model (`demo/run_real.py`)
are under Phase 7.

### Phase 2 result: plain vLLM 0.8.5 (Tesla T4, FP16, Qwen2.5-1.5B, median of 5 runs)

| batch size | TTFT ms | TPOT ms | tok/s per request | total tok/s | peak GPU memory |
|---|---|---|---|---|---|
| 1 | 58.1 | 16.55 | 59.8 | 59.8 | 12263 MB |
| 4 | 115.1 | 17.25 | 56.7 | 226.8 | 12263 MB |
| 16 | 275.1 | 20.03 | 47.6 | 760.4 | 12911 MB |

Peak memory is mostly vLLM's own reservation (`--gpu-memory-utilization 0.85`).
Earlier vLLM runs in `bench/results/with_repetition_penalty/` are not valid as a greedy baseline: vLLM silently
applied the `repetition_penalty` of 1.1 from Qwen's `generation_config.json`. Requests now send 1.0.

### Phases 4 and 5 result: trained head, first version (Tesla T4, FP16, batch size 1)

Chain drafting on 80 MT-Bench prompts, 128 tokens (`tau.csv`):

| k | tau | acceptance rate | identical outputs |
|---|---|---|---|
| 3 | 1.713 | 0.242 | 68 of 80 |
| 5 | 1.727 | 0.149 | 70 of 80 |

Trees on 8 MT-Bench prompts, PyTorch attention, median of 5 runs (`tree_v1.csv`):

| node budget | chain tau / tok/s | fixed tree tau / tok/s | adaptive tree tau / tok/s |
|---|---|---|---|
| 8 | 1.83 / 28.3 | 2.14 / 45.7 | 2.09 / 40.3 |
| 16 | 1.81 / 18.7 | 2.29 / 43.1 | 2.09 / 40.1 |
| 32 | 1.81 / 12.1 | 2.38 / 40.4 | 2.09 / 40.6 |

- Every setting is slower than plain vLLM (62.4 tok/s).
- The fixed tree has the higher tau at every budget and is faster at budgets 8 and 16. With
  threshold 0.05 the adaptive tree uses only about 5 nodes, whatever the budget.
- Outputs of 4 to 7 of the 8 prompts match plain decoding. In the tree runs, each differing
  output first differs where the top two FP16 logits are at most 0.016 apart (0.031 in the
  80-prompt chain runs), so rounding is the likely cause.
- Why drafts are rejected (`head_diagnosis.csv`): with true features the head picks the target's token
  58 % of the time on unseen UltraChat text and 53 % on MT-Bench answers. In real drafting the rate is
  49 % for the first draft, then 36 %, 29 %, 28 % and 22 %. FP32 and FP16 heads give the same rates.
  The later rates of this first head are slightly too low: the script also counted drafts behind an accepted
  end-of-text token. The corrected rates of the second head (`head_diagnosis_v2.csv`) are 56 %, 45 %, 39 %,
  36 % and 30 %.
- Tree settings, tuned on MT-Bench prompts 40-47 at budget 16 (`tree_tuning.csv`): the adaptive tree with
  threshold 0.02 and depth 3 reaches 47.5 tok/s and tau 2.34, the fixed tree 44.8 and 2.25. This was the
  best of five settings on 8 prompts, so it still has to be confirmed on other prompts.
- Triton kernel inside the decoder (`tree.csv`): 41.5 tok/s against 42.0 with PyTorch attention at budget 16,
  so no gain with short texts. With the INT4 cache: 40.1 tok/s, tau 2.08, 2 of 8 outputs identical.
- The training loss was still falling when the examples ran out (`head_train_log_v1.csv`).

Second version of the head: 110,000 more examples (`head_train_log_v2.csv`). On the same 80 prompts tau rose
from 1.713 to 1.905 at k=3 and from 1.727 to 1.948 at k=5; 68 and 70 of 80 outputs are identical. The first
draft is now accepted 56 % of the time, up from 49 %. The tables above still use the first head.

Trees with the second head on 24 MT-Bench prompts not used for tuning (48-71), threshold 0.02, depth 3
(`tree_v2.csv`). Plain PyTorch decoding: 32.8 tok/s.

| node budget | method | tau | nodes used | tok/s | identical outputs |
|---|---|---|---|---|---|
| 8 | fixed | 2.22 | 7.9 | 48.3 | 115/120 |
| 8 | adaptive | 2.36 | 7.5 | 47.7 | 110/120 |
| 8 | adaptive, Triton kernel | 2.36 | 7.5 | 45.7 | 115/120 |
| 16 | fixed | 2.44 | 15.8 | 47.1 | 110/120 |
| 16 | adaptive | 2.50 | 11.6 | 48.9 | 110/120 |
| 16 | adaptive, Triton kernel | 2.49 | 11.6 | 47.4 | 115/120 |

At the same budget the adaptive tree has the higher tau and uses fewer nodes. In speed the two trees are
about equal (best adaptive 48.9, best fixed 48.3). The Triton kernel does not help at this text length.

Co-training on the INT4 cache (`cotrain.csv`). Both new heads start from the second head and train on the same
30,000 further examples; only the cache the target reads differs. Adaptive tree, budget 16, depth 3, threshold
0.02, 16 MT-Bench prompts (48-63), 5 runs each:

| head | tau, FP16 cache | tok/s | tau, INT4 cache | tok/s | identical outputs, INT4 |
|---|---|---|---|---|---|
| second head, no further training | 2.56 | 50.8 | 2.34 | 45.0 | 10/80 |
| + 30,000 examples, INT4 cache (co-trained) | 2.64 | 52.4 | 2.44 | 47.1 | 15/80 |
| + 30,000 examples, FP16 cache (control) | 2.63 | 53.1 | 2.46 | 47.9 | 15/80 |

The extra examples help, but reading the INT4 cache during training does not: on the INT4 cache the control is
as good as the co-trained head. This is one training run per head on 16 prompts, so small differences mean
little. The INT4 cache still changes most outputs and is slower than FP16 at this text length.

### Phase 7 result: our second head inside vLLM 0.8.5 (Tesla T4, FP16, median of 5 runs)

Same job, same prompts (`baseline.csv`, `vllm_eagle.csv`), tok/s per request (total tok/s in brackets):

| batch size | plain vLLM | EAGLE k=1 | EAGLE k=2 | EAGLE k=3 |
|---|---|---|---|---|
| 1 | 59.8 (59.8) | 64.2 (64.2) | **64.3 (64.3)** | 59.6 (59.6) |
| 4 | **56.7 (226.8)** | 54.8 (219.2) | 52.6 (205.2) | 48.3 (184.7) |
| 16 | **47.6 (760.4)** | 37.9 (568.5) | 35.7 (509.9) | 32.0 (450.6) |

With one user our head is 1.07x plain vLLM. With 4 or 16 users plain vLLM is faster.

Benchmarks with natural answer endings (`suite.csv`): 20 prompts each, up to 256 tokens, one user, 5 runs.
Tok/s, and how many of 100 answers equal plain vLLM's text:

| dataset | plain vLLM | EAGLE k=2 | same text | adaptive tree server (PyTorch) | same text |
|---|---|---|---|---|---|
| MT-Bench | 57.3 | 60.2 (1.05x) | 90 | 43.0 (0.75x) | 85 |
| HumanEval | 56.8 | 65.5 (1.15x) | 100 | 45.4 (0.80x) | 95 |
| GSM8K | 57.2 | 59.3 (1.04x) | 95 | 41.5 (0.72x) | 95 |

- Plain vLLM was measured again at the end of the job and gave the same speed and the same text, so the
  GPU did not drift. The T4 was at its power limit for most of the job, for all engines.
- Output is therefore not identical on every prompt. The likely cause is FP16 rounding at near ties, as in
  Phase 3; it was not checked token by token for these runs.
- The tree server is slower than vLLM because it runs on plain PyTorch, whose normal decoding reaches 33 tok/s.
- Demo with the real model (`demo_races.jsonl`, vLLM on GPU 0, tree server on GPU 1, 3 prompts, one race each): plain
  vLLM 56-58 tok/s, ours 21-37 tok/s, 2 of 3 texts identical. Our side loses this race at the moment.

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
bench/         suite.py (MT-Bench, HumanEval, GSM8K: speed and output equality), prompts/baseline_prompts.jsonl (32 fixed prompts), results/*.csv|json
tests/         CPU-only unit tests + fake OpenAI server for an end-to-end benchmark test
reference/     specdec.py (greedy + sampling), compare.py (T4 comparison with plain PyTorch)
draft_head/    data.py, model.py, loss.py, train.py (resumable), generate.py, eval.py (tau on MT-Bench), diagnose.py (where acceptance is lost)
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
