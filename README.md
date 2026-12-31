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
| 7 | vLLM export and our own tree server | measured on a T4: the head in vLLM is 1.04x to 1.15x plain vLLM for one user, slower for 4 or more users; 3B model up to 1.17x for one user and 1.15x for four; our tree engine is 1.47x to 1.61x plain vLLM for one user, see below |
| 8 | Split-screen demo, Grafana, Docker Compose | ran with the real model on two T4s: the fast tree engine won all 3 races (1.41x to 1.69x); Docker stack and Grafana checked on GitHub Actions with fake model servers, GPU image builds and imports there; not run in Docker with a real model |

Co-training on the INT4 cache (`draft_head.train --kv int4`) was trained and measured on a T4: no benefit over the
same amount of normal training, see below.
The MT-Bench / HumanEval / GSM8K results (`bench/suite.py`) and the demo with the real model (`demo/run_real.py`)
are under Phase 7.

### Results at a glance

All measured on Tesla T4 GPUs in FP16; details and limits are in the sections below.

| Our idea | Did it help? | Evidence |
|---|---|---|
| 1. Draft head trained on hidden states | yes, for one user | 1.04x to 1.15x plain vLLM inside vLLM (1.5B); slower than plain vLLM for 4 or more users |
| 2. Confidence-adaptive tree | yes, in tokens per pass; speed about equal to a fixed tree | tau 2.36 against 2.22 at 8 nodes; 47.7 against 48.3 tok/s |
| 3a. Triton tree-attention kernel | yes, a little | 90.6 to 94.3 tok/s in the fast engine; one attention call is 1.7x to 5.3x faster than PyTorch |
| 3b. INT4 KV cache | saves memory, not time | 2.7x to 3.6x smaller; slower than FP16 and changes most outputs |
| 4. Co-training on the INT4 cache | no | same tau as the control head |
| All of 1 and 2 in one CUDA graph (fast engine) | yes, the largest gain | **1.47x to 1.61x plain vLLM**, one user, 1.5B |

With Llama 3.1 8B, a public EAGLE head in vLLM gave about 1.5x to 1.8x on two T4s (small test, not our head).
The goal of 2-3x was not reached, and identical output holds only up to FP16 ties.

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

### Phase 7 result: the fast tree engine against plain vLLM (Tesla T4, FP16, one user)

`tree/fast.py` runs one whole step (draft the tree, verify it, accept) on the GPU as one recorded CUDA graph,
so Python waits for the GPU once per step. Two later changes made the step shorter (`step_time.csv`, 8 nodes,
depth 3, 1.5B model, Colab T4): drafting only from common words took it from 29.1 to 22.7 ms (8,192 words), our Triton
kernel to 22.1 ms. The target always checks with the full vocabulary, so a rare word costs speed, not correctness.

Same prompts, same session, up to 256 tokens, median of 5 runs, Qwen2.5-1.5B on Kaggle (`suite.csv`; 8 nodes, depth 4,
8,192 words, PyTorch attention):

| dataset | plain vLLM tok/s | tree engine tok/s | speedup | same text as vLLM |
|---|---|---|---|---|
| MT-Bench | 59.9 | 90.4 | 1.51x | 80 of 100 |
| HumanEval | 59.4 | 95.8 | 1.61x | 100 of 100 |
| GSM8K | 59.7 | 87.6 | 1.47x | 95 of 100 |

A second race on Colab with the tuned tree (depth 3, 32,768 words, Triton kernel) gave 94.9, 101.1 and 91.2 tok/s
(`colab_race_1.5b.csv`). Plain vLLM varied from 49 to 57 tok/s in that session, so its speedups (1.59x to 1.92x) are
less certain. The session ended before the last vLLM pass; the numbers were copied from the notebook output.

- Differing text (`ties.csv`, `python -m bench.ties`): in the Kaggle race 5 of 60 answers differ from plain vLLM. In all
  five, the first differing token is one of the target's two best tokens and their FP16 scores are equal or one
  rounding step (0.0156) apart. So these are ties decided by rounding, not wrong tokens. After a tie the texts continue
  differently, so "identical output" holds only up to FP16 ties.
- The engine serves one request at a time. With several users plain vLLM has the higher total speed.
- The T4 was at its power limit in these runs. vLLM ran at a lower clock (900-1,035 MHz) than our engine
  (1,365-1,440 MHz), which is part of the measured difference.
- The goal of 2-3x is not reached with the 1.5B model.

What each engine part adds (`tree_fast_heldout.csv`, 1.5B, Colab T4, 24 prompts not used for tuning, one user, 128 tokens,
copied from the notebook output; plain vLLM was not part of this run):

| engine | tokens per target pass | tok/s |
|---|---|---|
| plain PyTorch | 1.00 | 29.3 |
| old adaptive tree | 2.36 | 43.2 |
| recorded CUDA graph, no drafting | 1.00 | 53.1 |
| graph + adaptive tree | 2.35 | 75.5 |
| + drafts from 32,768 common words | 2.32 | 90.6 |
| + Triton kernel | 2.32 | **94.3** |

Qwen2.5-3B, our head inside vLLM, benchmark prompts, tok/s per request (`vllm_3b.csv`):

| batch size | plain vLLM | EAGLE k=1 | EAGLE k=2 |
|---|---|---|---|
| 1 | 35.5 | **41.6** (1.17x) | 41.0 (1.16x) |
| 4 | 32.7 | **37.7** (1.15x) | 34.5 (1.05x) |
| 16 | **28.0** | 26.7 | 24.2 |

3B tree engine against plain vLLM (`suite_3b_power_capped.csv`; 8 nodes, depth 3, 32,768 words, Triton kernel), Kaggle T4,
each engine measured twice in the order vLLM, tree, vLLM, tree:

| dataset | plain vLLM tok/s (both passes) | tree engine tok/s (both passes) | ratio in this session | same text as vLLM |
|---|---|---|---|---|
| MT-Bench | 24.5, 24.4 | 50.8, 50.8 | 2.07x | 85 of 100 |
| HumanEval | 24.5, 24.5 | 53.3, 53.3 | 2.18x | 80 of 100 |
| GSM8K | 24.5, 24.4 | 48.8, 48.7 | 1.99x | 90 of 100 |

**Do not quote about 2x as the general speedup.** The T4 was at its power cap: it ran at 465-510 MHz under plain vLLM and
at 1,260-1,365 MHz under our engine. The ratio repeats, but it describes a power-limited card. In another session plain
vLLM reached 35.5 tok/s on other prompts (table above); against that the tree engine would be about 1.4x to 1.5x, which
is a comparison across sessions and prompts, not a measured race. An earlier 3B race with the same problem
(390 MHz) is in `bench/results/throttled/`.

### Llama 3.1 8B result: EAGLE inside vLLM on two T4s (FP16, one user)

This uses vLLM's own EAGLE support with the **public head** `yuhuili/EAGLE-LLaMA3.1-Instruct-8B` (converted by
`integration/convert_eagle.py`) and the open copy `unsloth/Meta-Llama-3.1-8B-Instruct`. It is **not** our trained head, our
tree or our kernels. The model is split over two T4s. 5 prompts per dataset, 128 tokens, k=2, median of 5 runs
(`suite_llama8b.csv`). Plain vLLM ran in three sessions with the same prompts, EAGLE in the last one:

| dataset | plain vLLM tok/s, three sessions | EAGLE tok/s | against the same session | against the fastest plain session | same text |
|---|---|---|---|---|---|
| MT-Bench | 20.0, 21.1, 24.0 | 36.1 | 1.50x | **1.50x** | 15 of 25 |
| HumanEval | 18.3, 22.3, 18.8 | 40.8 | 2.17x | **1.83x** | 25 of 25 |
| GSM8K | 18.3, 22.4, 19.5 | 38.4 | 1.97x | **1.72x** | 25 of 25 |

Quote the **bold** column. In the last session the first GPU was power-limited to 390-510 MHz under plain vLLM and ran at
1,140-1,425 MHz under EAGLE, so the same-session ratio is too high. The bold ratio compares different sessions (the last one
also used a lower memory limit), so it is an indication and not a clean race. The test is small. A clean result still needs an A100 or L40S.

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

| dataset | plain vLLM | EAGLE k=2 | same text | old tree server (PyTorch) | same text |
|---|---|---|---|---|---|
| MT-Bench | 57.3 | 60.2 (1.05x) | 90 | 43.0 (0.75x) | 85 |
| HumanEval | 56.8 | 65.5 (1.15x) | 100 | 45.4 (0.80x) | 95 |
| GSM8K | 57.2 | 59.3 (1.04x) | 95 | 41.5 (0.72x) | 95 |

- Plain vLLM was measured again at the end of the job and gave the same speed and the same text, so the
  GPU did not drift. The T4 was at its power limit for most of the job, for all engines.
- Output is therefore not identical on every prompt. The likely cause is FP16 rounding at near ties, as in
  Phase 3; it was not checked token by token for these runs.
- The old tree server was slower than vLLM because it ran on plain PyTorch, whose normal decoding reaches 33 tok/s.
- Demo with the real model (`demo_races.jsonl`, vLLM on GPU 0, tree server on GPU 1, 3 prompts, one race each): plain
  vLLM 56-58 tok/s, ours 21-37 tok/s with the old tree server, 2 of 3 texts identical.
- The same demo with the fast engine (`demo_races_fast.jsonl`, one race per prompt): plain vLLM 62.6-62.7 tok/s, ours
  88.3, 105.9 and 94.0 tok/s (1.41x, 1.69x, 1.50x), 3 of 3 texts identical. To repeat it on two T4s, with the demo page
  kept open on port 8080:

  ```
  python -m draft_head.vocab --target Qwen/Qwen2.5-1.5B-Instruct --out checkpoints/draft_vocab.pt
  python -m demo.run_real --hold --head head_1.5b.pt --tree-args='--budget 8 --max-depth 3 --draft-vocab checkpoints/draft_vocab.pt --draft-vocab-size 32768 --attention kernel'
  ```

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

## StudyLocal: study tutor on top of the engine

`tutor/` is a small maths and Python tutor page. It has three modes (hint, steps, explain), shows which course page was given to
the model, recalculates plain sums in the answer, and lets students wait in a queue because the engine serves one at a time.
Questions and answers are not written to disk or to a log by the tutor. **State: tested on a laptop with a fake model only.
Answer quality, safety and speed with the real model are not measured yet.**

```bash
python -m integration.server --head checkpoints/head/last.pt --port 8001   # GPU: our tree server
python -m uvicorn tutor.app:app --port 8090                                # page: http://127.0.0.1:8090
```

Course pages are the `##` sections in `tutor/course/*.md`; add a file to add pages. Set `TUTOR_CODE` to require an access code.
The arithmetic check covers number-only sums, not the method, algebra or code.

## Docker and Grafana

`.github/workflows/docker.yml` runs on GitHub's free machines, which have no GPU:

- **stack:** starts the Compose stack with the real gateway, Prometheus and Grafana. The two model servers are replaced by
  `tests/fake_server.py`. `docker/check_stack.py` opens the page, runs 3 races and asks Grafana for the token, TTFT and TPOT
  panels. The draft acceptance panel is not checked, because the fake servers report no drafts.
- **gpu-image:** builds the GPU image and imports torch, triton, vLLM and our server.

On a machine with two NVIDIA GPUs, Docker and the NVIDIA Container Toolkit, with the draft head in `checkpoints/head/last.pt`:

```
export GRAFANA_ADMIN_PASSWORD=choose-your-own
docker compose -f docker/docker-compose.yml up --build    # page: localhost:8080, Grafana: localhost:3000
```

For the shortlist of common words, create `checkpoints/draft_vocab.pt` with `python -m draft_head.vocab` and set
`TREE_ARGS="--budget 8 --max-depth 3 --attention kernel --draft-vocab checkpoints/draft_vocab.pt --draft-vocab-size 32768"`.

## Layout

```
common/        env_check.py (Phase 1), gpu.py (NVML memory sampler), metrics.py, hub.py (HF Hub save/restore)
baseline/      serve.py (start/stop vLLM in background), client.py (streaming client), benchmark.py
bench/         suite.py (MT-Bench, HumanEval, GSM8K: speed and output equality), ties.py (are differing answers near-ties?), prompts/baseline_prompts.jsonl (32 fixed prompts), results/*.csv|json
tests/         CPU-only unit tests + fake OpenAI server for an end-to-end benchmark test
reference/     specdec.py (greedy + sampling), compare.py (T4 comparison with plain PyTorch)
draft_head/    data.py, model.py, loss.py, train.py (resumable), generate.py, eval.py (tau on MT-Bench), diagnose.py (where acceptance is lost), vocab.py (common words), slim.py
tree/          build.py (adaptive tree), masks.py, generate.py, fast.py (engine as one CUDA graph), compare.py, step_time.py, profile_fast.py
kernels/       quant.py (INT4 KV), reference.py (PyTorch), tree_attention.py (Triton), bench.py
integration/   attention.py (Triton kernel + INT4 cache inside the model), export_vllm.py (head -> vLLM EAGLE format), server.py (tree server, port 8001)
tutor/         StudyLocal study tutor: page, course pages, arithmetic check
demo/ docker/  gateway and split-screen page; Compose, Prometheus, Grafana
colab/         race.sh (tune and race against vLLM), check.sh (tie check, ablation), t4_check.ipynb
kaggle_jobs/   submit.py (run the local code as a private Kaggle T4 job)
```

The trained heads for the 1.5B and 3B models are on the branch `draft-heads`.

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
