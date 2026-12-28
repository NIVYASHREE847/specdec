# Live race

From the repository root, with the existing CPU environment:

```powershell
$env:BASELINE_URL = "http://127.0.0.1:8000"
$env:OPTIMIZED_URL = "http://127.0.0.1:8001"
$env:MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
python -m uvicorn demo.gateway:app --host 0.0.0.0 --port 8080
```

Open http://localhost:8080. Start both real OpenAI-compatible backends separately.
URLs are server roots (without `/v1`). The gateway requests streamed usage at
temperature 0; EOS is allowed. Prompt length is 1–16,000 characters (not blank),
and max_tokens is an integer from 1–2,048. Model context limits still apply.
Stop or closing the tab cancels both requests. `/health` is gateway liveness,
not a promise that either model is ready.

Final rates use usage completion tokens / total request time. TPOT follows
`common.metrics`: (end − first text) / (tokens − 1), unavailable below two tokens.
Missing usage or a truncated stream is an explicit failure, not an estimated
final result. Live estimates count nonempty text chunks. Text equality checks
the complete strings; differences use one-based Unicode character positions.
Rejected annotations never enter the answer. Matching specdec annotations style
the corresponding content; inconsistent annotations fall back to plain content.
Acceptance describes observed annotations only, not unreported drafts.

`/metrics` exports successful exact token counts and TTFT/TPOT histograms by
side. Draft accepted/rejected counters yield the cumulative acceptance ratio in
Grafana; `demo_draft_acceptance_ratio` is the latest successful request with
observed drafts, labelled by side.
Missing observations remain absent (and the dashboard shows a dash).

## Containers (unverified)

Docker is unavailable in the development environment; image builds, Compose,
GPU startup and Grafana provisioning have not been run. Tags are pinned to
released versions, not verified by registry access. Two GPUs are reserved by
default, device 0 for baseline and device 1 for optimized; override BASELINE_GPU
and OPTIMIZED_GPU as needed. Sharing one GPU can exhaust memory and distorts a race.
The baseline wrapper supervises baseline.serve with its existing vLLM flags and
binds to all container interfaces. The optimized service command is the pending
`python -m integration.server --port 8001` interface: integration.server must be
implemented and bind to 0.0.0.0 before this stack can run end to end.

```powershell
$env:GRAFANA_ADMIN_PASSWORD = "<choose your own password>"
docker compose -f docker/docker-compose.yml up --build
```

Gateway: http://localhost:8080; Grafana: http://localhost:3000 (user `admin`);
Prometheus: http://localhost:9090. Model weights must be available or downloaded
at runtime; set HF_TOKEN for gated models. No GPU performance claims are made.

## Tests

```powershell
python -m pytest tests/test_demo.py -q
```

CPU only. Fake backends are test fixtures only; the demo never substitutes fake
results for a missing server. The gateway has no authentication and is intended
for a trusted demo network.
