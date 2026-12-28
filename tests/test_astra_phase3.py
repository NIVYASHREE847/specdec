"""Independent offline regression tests; no model downloads or live servers."""
import asyncio
import itertools
import json
from types import SimpleNamespace

import httpx
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from reference.specdec import CachedModel, generate_plain, generate_speculative, to_probs
from common.metrics import BenchmarkError, RequestResult, summarize_run, median_over_runs
from baseline import benchmark, client, serve
from reference import compare


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def tiny(seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=11, hidden_size=16, intermediate_size=24,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=128, attention_dropout=0.0,
            bos_token_id=None, eos_token_id=None, attn_implementation="eager",
        )).double().eval()


@pytest.fixture(scope="module")
def models():
    return tiny(51), tiny(82)


@torch.inference_mode()
def recompute(model, prompt, budget, eos=()):
    seq = prompt.clone()
    for _ in range(budget):
        token = model(seq[None], use_cache=False).logits[0, -1].argmax().reshape(1)
        seq = torch.cat((seq, token))
        if token.item() in eos:
            break
    return seq[len(prompt):]


@pytest.mark.parametrize("k", [0, 1, 4, 25])
def test_greedy_budget_and_every_eos_position(models, k):
    target, unrelated = models
    prompt = torch.tensor([2, 9, 1])
    for draft in (target, unrelated):
        for budget in (0, 1, 2, 7):
            full = recompute(target, prompt, budget)
            for eos in [(), *[(int(t),) for t in full.unique()]]:
                expected = recompute(target, prompt, budget, eos)
                actual, _ = generate_speculative(target, draft, prompt, budget, k=k, eos_ids=eos)
                assert torch.equal(actual, expected)
                assert torch.equal(generate_plain(target, prompt, budget, eos_ids=eos), expected)


@torch.inference_mode()
def test_repeated_rollback_cache_tensors_match_fresh_prefix(models):
    target, _ = models
    cached = CachedModel(target)
    seq = torch.tensor([1, 3, 8, 2, 7, 4])
    cached.forward(seq, 1)
    for keep, suffix in [(3, [9, 5]), (0, [2, 6, 1]), (1, [8, 0, 4, 7])]:
        cached.rollback(keep)
        seq = torch.cat((seq[:keep], torch.tensor(suffix)))
        got = cached.forward(seq, len(suffix))
        fresh = CachedModel(target)
        expected = fresh.forward(seq, len(suffix))
        torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
        assert cached.cache.get_seq_length() == len(seq) == cached.length
        for a, b in zip(cached.cache.key_cache + cached.cache.value_cache,
                        fresh.cache.key_cache + fresh.cache.value_cache):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


class MarkovLM:
    """A tiny causal LM with exact, context-dependent float64 transition logits."""
    def __init__(self, probabilities):
        self.p = torch.tensor(probabilities, dtype=torch.float64)

    def __call__(self, input_ids, past_key_values, **kwargs):
        # Store actual tokens in a DynamicCache so cropping has real state to remove.
        kv = input_ids.double()[:, None, :, None]
        past_key_values.update(kv, kv, 0)
        return SimpleNamespace(logits=self.p[input_ids].log(), past_key_values=past_key_values)


def test_sampling_three_token_joint_distribution():
    target = MarkovLM([[.85, .15], [.25, .75]])
    draft = MarkovLM([[.2, .8], [.9, .1]])
    generator = torch.Generator().manual_seed(407)
    n = 4000
    counts = torch.zeros(8, dtype=torch.float64)
    for _ in range(n):
        out, _ = generate_speculative(target, draft, torch.tensor([0]), 3,
                                      k=2, temperature=1, generator=generator)
        counts[int(out @ torch.tensor([4, 2, 1]))] += 1
    expected = []
    for a, b, c in itertools.product(range(2), repeat=3):
        expected.append(target.p[0, a] * target.p[a, b] * target.p[b, c])
    expected = torch.stack(expected)
    # All eight joint outcomes, not merely first-token marginals; fixed seed.
    assert torch.all((counts / n - expected).abs() < 6 * (expected * (1-expected) / n).sqrt() + 1/n)


@pytest.mark.parametrize("eos", [1, 2, 3])
def test_early_accepted_eos_statistics(eos):
    # Deterministic chain 0 -> 1 -> 2 -> 3 -> 4 -> 0.
    model = MarkovLM(torch.eye(5, dtype=torch.float64).roll(1, dims=1).tolist())
    output, stats = generate_speculative(model, model, torch.tensor([0]), 9, k=4, eos_ids=[eos])
    assert output.tolist() == list(range(1, eos + 1))
    assert stats.tau == len(output) / stats.target_calls, (stats, output)
    assert sum(stats.accepted) == eos
    assert stats.acceptance_rate == eos / sum(stats.drafted)


def test_probability_conversion_preserves_float64_distribution():
    logits = torch.tensor([0., 1e-8], dtype=torch.float64)
    actual = to_probs(logits, 1.)
    expected = logits.softmax(-1)
    torch.testing.assert_close(actual.double(), expected, rtol=0, atol=1e-15)


def test_metrics_use_actual_counts_and_median_of_run_medians():
    result = summarize_run([RequestResult(0, 4, 1, 7), RequestResult(0, 2, .5, 3)], 4)
    assert result['throughput_tok_s'] == 2.5
    assert result['tpot_ms'] == 625
    assert median_over_runs([{'x': 1}, {'x': 3}, {'x': 100}], ['x']) == {'x': 3}
    with pytest.raises(BenchmarkError):
        summarize_run([RequestResult(0, 1, None, 0, error='failed')], 1)


def test_benchmark_rejects_short_generation(monkeypatch, tmp_path):
    prompts = tmp_path / 'prompts.jsonl'
    prompts.write_text('{"prompt":"hello"}\n')
    async def short_run(*args, **kwargs):
        return {**summarize_run([RequestResult(0, 1, .1, 2)], 1),
                'peak_gpu_mem_mb': None, 'peak_kv_cache_usage_pct': None}
    monkeypatch.setattr(benchmark, 'run_once', short_run)
    args = SimpleNamespace(prompts=prompts, batch_sizes=[1], request_timeout=1,
                           warmup=0, runs=1, max_tokens=256)
    with pytest.raises(BenchmarkError):
        asyncio.run(benchmark.benchmark(args, 'http://unused', 'tiny', 0, {}))


@pytest.mark.parametrize('ending', ['eof', 'error'])
def test_stream_rejects_incomplete_or_error_after_usage(ending):
    chunks = [{'choices': [{'delta': {'content': 'hi'}}]},
              {'choices': [], 'usage': {'completion_tokens': 256}}]
    if ending == 'error':
        chunks.append({'error': {'message': 'generation failed'}})
    body = ''.join('data: ' + json.dumps(x) + '\n\n' for x in chunks)
    if ending == 'error':
        body += 'data: [DONE]\n\n'
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda req: httpx.Response(200, text=body))) as http:
            return await client.stream_chat(http, 'http://unused', 'tiny', 'hi', 256)
    result = asyncio.run(run())
    assert not result.ok, result


@pytest.mark.parametrize('k,budget', [(0, 4), (4, 1)])
def test_compare_handles_no_drafted_tokens(monkeypatch, tmp_path, models, k, budget):
    import transformers
    target, _ = models
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: torch.tensor([[1, 2]]))
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **kw: tokenizer)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', lambda *a, **kw: target)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(compare, 'load_prompts', lambda path: [{'prompt': 'hi'}])
    assert compare.main(['--k', str(k), '--max-tokens', str(budget), '--runs', '1',
                         '--warmup', '0', '--num-prompts', '1', '--out', str(tmp_path / 'out.csv')]) == 0


def test_server_start_failure_cleans_up_child(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, 'LOG_DIR', tmp_path)
    monkeypatch.setattr(serve, 'is_healthy', lambda url: False)
    monkeypatch.setattr(serve.gpu, 'compute_capability', lambda idx: None)
    monkeypatch.setattr(serve.gpu, 'gpu_info', lambda idx: None)
    child = SimpleNamespace(pid=123456)
    monkeypatch.setattr(serve.subprocess, 'Popen', lambda *a, **kw: child)
    def timeout(*a, **kw):
        raise TimeoutError('test timeout')
    monkeypatch.setattr(serve, 'wait_healthy', timeout)
    stopped = []
    monkeypatch.setattr(serve, 'stop', lambda *a, **kw: stopped.append((a, kw)))
    with pytest.raises(TimeoutError):
        serve.start(serve.ServeConfig())
    assert stopped, 'start() raised before returning the child; caller cannot clean it up'
