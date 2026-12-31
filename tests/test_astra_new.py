"""Adversarial CPU-only tests. No models/data/services are downloaded or started."""
import contextlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import transformers

from tests.test_specdec import tiny
from integration import attention as attn
from kernels.quant import dequantize_kv, quantize_kv
from draft_head import train, diagnose
from draft_head.model import DraftHead, HeadConfig
from tree.masks import attention_mask


@pytest.fixture
def tmp_path():
    # The shared Windows pytest temp root is not readable in this sandbox.
    with tempfile.TemporaryDirectory(prefix='astra-test-', dir=Path(__file__).resolve().parents[1]) as folder:
        yield Path(folder)


@pytest.fixture(scope='module', autouse=True)
def cpu_budget(request):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.no_grad():
        yield
    torch.set_num_threads(old)
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('peak_ws', 'ws', 'peak_paged', 'paged',
                    'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL('kernel32')
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        get_memory = ctypes.WinDLL('psapi').GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        assert get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        peak = max(counters.peak_ws, counters.peak_pagefile)
        request.config.pluginmanager.get_plugin('terminalreporter').write_line(
            f'CPU test process peak working set: {counters.peak_ws / 2**20:.1f} MiB; '
            f'peak commit: {counters.peak_pagefile / 2**20:.1f} MiB')
        assert peak < 1_000_000_000


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError('external model/tokenizer access forbidden')
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', forbidden)
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', forbidden)


@pytest.mark.parametrize('plen', [63, 64, 65, 127, 128, 129, 191, 192, 193])
def test_history_matches_single_token_cache_and_right_padding(plen):
    model = tiny(7, layers=2)
    T = max(135, plen + 4)
    ids = torch.randint(0, 50, (1, T))
    cache = attn.QuantCache()
    outputs = [model.model(ids[:, :plen], past_key_values=cache, use_cache=True).last_hidden_state]
    cache.compress()
    for t in range(plen, T):
        with attn.kernel_attention(model):
            outputs.append(model.model(ids[:, t:t+1], past_key_values=cache, use_cache=True,
                attention_mask=attention_mask([-1], t, torch.float64, 'cpu'),
                position_ids=torch.tensor([[t]]), cache_position=torch.tensor([t])).last_hidden_state)
        cache.compress()
    padded = torch.cat([ids, torch.zeros(1, 3, dtype=torch.long)], 1)
    batch = torch.cat([padded, torch.randint(0, 50, padded.shape)], 0)
    mask = torch.ones_like(batch)
    mask[0, T:] = 0
    with attn.int4_history(model, torch.tensor([plen, 2])):
        got = model.model(batch, attention_mask=mask, use_cache=False).last_hidden_state
    torch.testing.assert_close(got[:1, :T], torch.cat(outputs, 1), atol=1e-5, rtol=1e-5)
    with attn.int4_history(model, torch.tensor([2])):
        other = model.model(batch[1:], use_cache=False).last_hidden_state
    torch.testing.assert_close(got[1:], other, atol=1e-5, rtol=1e-5)


@pytest.mark.xfail(strict=True, reason='known, documented in reads_int4: training cannot know where a decoding step ends')
@pytest.mark.parametrize('plen,chunk', [(127, 4), (191, 4)])
def test_history_matches_multi_token_accepted_step(plen, chunk):
    model = tiny(7, layers=1)
    ids = torch.randint(0, 50, (1, plen + chunk))
    cache = attn.QuantCache()
    model.model(ids[:, :plen], past_key_values=cache, use_cache=True)
    cache.compress()
    pos = torch.arange(plen, plen + chunk)
    with attn.kernel_attention(model):
        got = model.model(ids[:, plen:], past_key_values=cache, use_cache=True,
            attention_mask=attention_mask([-1] + list(range(chunk-1)), plen, torch.float64, 'cpu'),
            position_ids=pos[None], cache_position=pos).last_hidden_state
    with attn.int4_history(model, torch.tensor([plen])):
        want = model.model(ids, use_cache=False).last_hidden_state[:, plen:]
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('window', [0, 32, 64, 96])
def test_reads_int4_matches_cache_compression(window):
    T, plen = 205, 65
    reads = attn.reads_int4(T, torch.tensor([plen]), window)[0]
    cache = attn.QuantCache(window)
    k, v = torch.randn(1, 2, T, 8), torch.randn(1, 2, T, 8)
    cache.update(k[:, :, :plen], v[:, :, :plen], 0)
    cache.compress()
    assert not reads[:plen].any()
    for t in range(plen, T):
        assert torch.equal(reads[t], torch.arange(T) < cache.offset)
        cache.update(k[:, :, t:t+1], v[:, :, t:t+1], 0)
        cache.compress()
    dk, dv = dequantize_kv(cache.quant[0])
    wk, wv = dequantize_kv(quantize_kv(k[:, :, :cache.offset], v[:, :, :cache.offset]))
    torch.testing.assert_close(dk, wk)
    torch.testing.assert_close(dv, wv)


def test_kernel_respects_per_batch_prefix_padding():
    torch.manual_seed(4)
    q, k, v = torch.randn(2, 4, 2, 8), torch.randn(2, 2, 6, 8), torch.randn(2, 2, 6, 8)
    allowed = torch.ones(2, 1, 2, 6, dtype=torch.bool)
    allowed[:, :, 0, -1] = False
    allowed[1, :, :, 2:4] = False  # row 1 has two right-pad entries in cached prompt
    mask = torch.zeros_like(allowed, dtype=torch.float32).masked_fill(~allowed, -torch.inf)
    with pytest.raises(ValueError, match='batch size 1'):  # unsupported, so it must not run silently
        attn._attention(None, q, k, v, mask)


def test_attention_contexts_restore_on_exception():
    model = tiny(1)
    original = model.config._attn_implementation
    for context in [attn.kernel_attention(model), attn.int4_history(model, torch.tensor([3]))]:
        with pytest.raises(RuntimeError), context:
            raise RuntimeError('intentional')
        assert model.config._attn_implementation == original
    assert not hasattr(model.config, 'specdec_prompt_lens')


def test_depth_counts_end_budget_and_rejections():
    assert diagnose.depth_counts([2, 0, 1, 0], [3, 3, 1, 0], 4) == [(2, 3), (1, 1), (0, 1), (0, 0)]


def test_depth_counts_does_not_count_unvisited_after_eos():
    from reference.specdec import SpecStats
    st = SpecStats()
    assert st.record([9, 7, 8, 6], accepted=3, drafted=3, eos={9})
    assert diagnose.depth_counts(st.accepted, st.drafted, 3, st.emitted) == [(1, 1), (0, 0), (0, 0)]


@pytest.mark.parametrize('length,start', [(2, 0), (8, 3), (8, 7)])
def test_teacher_forced_equals_incremental_head(length, start):
    target = tiny(2)
    head = DraftHead(HeadConfig.from_target(target.config)).double().eval()
    ids = torch.randint(0, 50, (length,))
    h = target.model(ids[None]).last_hidden_state
    past, matches = None, 0
    for t in range(length - 1):
        pred, past = head(h[:, t:t+1], target.get_input_embeddings()(ids[t+1:t+2])[None],
                          torch.tensor([[t]]), past=past)
        if t >= start:
            matches += int(target.lm_head(pred).argmax(-1).item() == target.lm_head(h[:, t+1:t+2]).argmax(-1).item())
    assert diagnose.teacher_forced(target, head, ids, start) == (matches, max(0, length-1-start))


@pytest.fixture
def cpu_train(monkeypatch):
    target = tiny(2, layers=1).float()
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', lambda *a, **kw: target)
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **kw: object())
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (7, 5))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    def redirect(original):
        def move(self, *a, **kw):
            if a and a[0] == 'cuda':
                a = ('cpu', *a[1:])
            return original(self, *a, **kw)
        return move
    monkeypatch.setattr(torch.Tensor, 'to', redirect(torch.Tensor.to))
    monkeypatch.setattr(torch.nn.Module, 'to', redirect(torch.nn.Module.to))
    monkeypatch.setattr(torch, 'autocast', lambda *a, **kw: contextlib.nullcontext())
    scaler = torch.amp.GradScaler
    monkeypatch.setattr(torch.amp, 'GradScaler', lambda *a, **kw: scaler('cpu', enabled=False))
    seen = []
    def batches(tok, bs, maxlen, start, limit):
        seen.append((bs, start, limit))
        for i in range(start, limit, bs):
            n = min(bs, limit-i)
            ids = torch.arange(6)[None].expand(n, -1)
            mask = torch.ones_like(ids, dtype=torch.bool)
            mask[:, :2] = False
            yield min(limit, i+bs), (ids, torch.ones_like(ids), mask)
    monkeypatch.setattr(train, 'batches', batches)
    return seen


def training(path, *args):
    with torch.enable_grad():
        train.main(['--dir', str(path), '--target', 'local-tiny', '--examples', '5', '--batch-size', '2',
                    '--log-every', '1', '--save-every', '2', '--noise', '0', *args])
    return torch.load(path / 'last.pt', weights_only=True)


@pytest.mark.parametrize('old', [False, True])
def test_resume_old_and_new_checkpoint(cpu_train, tmp_path, old):
    full = training(tmp_path / 'full')
    stopped = training(tmp_path / 'resume', '--max-minutes', '-1')
    assert (stopped['idx'], stopped['step']) == (2, 1)
    if old:
        for k in ['start', 'kv']:
            del stopped['settings'][k]
        torch.save(stopped, tmp_path / 'resume' / 'last.pt')
    resumed = training(tmp_path / 'resume', '--resume', '--kv', 'int4', '--start', '1', '--lr', '0.2')
    assert resumed['settings'] == full['settings']
    assert (resumed['idx'], resumed['step']) == (5, 3)
    for k in full['state_dict']:
        torch.testing.assert_close(full['state_dict'][k], resumed['state_dict'][k], atol=0, rtol=0)
    done = training(tmp_path / 'resume', '--resume')
    assert done['step'] == resumed['step']


def test_init_is_weights_only_and_int4_prompt_lengths(cpu_train, tmp_path, monkeypatch):
    original = training(tmp_path / 'old')
    views = []
    real_view = train.int4_history
    @contextlib.contextmanager
    def view(model, lens):
        views.append(lens.tolist())
        with real_view(model, lens):
            yield
    monkeypatch.setattr(train, 'int4_history', view)
    fresh = training(tmp_path / 'new', '--init', str(tmp_path / 'old' / 'last.pt'), '--start', '3', '--kv', 'int4', '--lr', '0')
    assert (fresh['step'], fresh['idx']) == (1, 5)
    assert cpu_train[-1] == (2, 3, 5) and views == [[3, 3]]
    for k in original['state_dict']:
        torch.testing.assert_close(original['state_dict'][k], fresh['state_dict'][k], atol=0, rtol=0)


def test_schedule_counts_partial_final_batch(cpu_train, tmp_path, monkeypatch):
    totals = []
    real_lr = train.lr_at
    def lr(step, total, peak, warmup):
        totals.append(total)
        return real_lr(step, total, peak, warmup)
    monkeypatch.setattr(train, 'lr_at', lr)
    ck = training(tmp_path)
    assert totals == [ck['step']] * ck['step']  # five valid examples / batch two = three updates


def test_resume_ignores_conflicting_start_before_validation(cpu_train, tmp_path):
    training(tmp_path, '--max-minutes', '-1')
    ck = training(tmp_path, '--resume', '--start', '10')
    assert ck['settings']['start'] == 0 and ck['idx'] == 5


def test_lr_formula_and_cli_conflicts():
    assert train.lr_at(0, 1000, 1, 200) == 0.005
    assert train.lr_at(199, 1000, 1, 200) == 1
    assert train.lr_at(200, 1000, 1, 200) == 1
    assert train.lr_at(600, 1000, 1, 200) == pytest.approx(.55)
    assert train.lr_at(1000, 1000, 1, 200) == .1
    assert train.lr_at(2000, 1000, 1, 200) == .1
    with pytest.raises(SystemExit) as e:
        train.main(['--resume', '--init', 'unused.pt'])
    assert e.value.code == 2


def test_resume_preserves_int4_and_nonzero_start(cpu_train, tmp_path):
    stopped = training(tmp_path, '--start', '1', '--kv', 'int4', '--max-minutes', '-1')
    assert (stopped['idx'], stopped['step']) == (3, 1)
    done = training(tmp_path, '--resume')
    assert done['settings']['start'] == 1 and done['settings']['kv'] == 'int4'
    assert cpu_train[-1] == (2, 3, 5)
    assert (done['idx'], done['step']) == (5, 2)


def test_init_rejects_other_target(cpu_train, tmp_path):
    ck = training(tmp_path / 'old')
    ck['target'] = 'other-target'
    torch.save(ck, tmp_path / 'old' / 'last.pt')
    with pytest.raises(SystemExit) as e:
        training(tmp_path / 'new', '--init', str(tmp_path / 'old' / 'last.pt'))
    assert e.value.code == 2
    assert not (tmp_path / 'new' / 'last.pt').exists()


def test_positive_time_limit_saves_after_finished_batch(cpu_train, tmp_path, monkeypatch):
    ticks = iter([100.0])
    monkeypatch.setattr(train.time, 'time', lambda: next(ticks, 161.0))
    ck = training(tmp_path, '--max-minutes', '1')
    assert (ck['step'], ck['idx']) == (1, 2)


@pytest.fixture
def compare_stub(monkeypatch):
    from tree import compare
    calls, rows = [], []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (7, 5))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'CPU-mocked')
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: {'target': 'tiny'})
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', lambda *a, **kw: SimpleNamespace(cuda=lambda: SimpleNamespace(eval=lambda: object())))
    tok = SimpleNamespace(eos_token_id=None, apply_chat_template=lambda messages, **kw: torch.tensor([[int(messages[0]['content'])]]))
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **kw: tok)
    monkeypatch.setattr(compare, 'load_head', lambda *a: object())
    monkeypatch.setattr(compare, 'mt_bench_prompts', lambda: [str(i) for i in range(10)])
    def plain(target, p, n, **kw):
        calls.append(('plain', p.item(), kw))
        return torch.arange(n)
    def spec(route):
        def run(target, head, p, n, **kw):
            calls.append((route, p.item(), kw))
            return torch.arange(n), SimpleNamespace(target_calls=2, drafted=[3, 1])
        return run
    monkeypatch.setattr(compare, 'generate_plain', plain)
    monkeypatch.setattr(compare, 'generate_with_head', spec('chain'))
    monkeypatch.setattr(compare, 'generate_with_tree', spec('tree'))
    class Engine:  # tree/fast.py has its own tests
        def __init__(self, target, head, **kw):
            self.kw = kw
        def warm_up(self):
            pass
        def generate(self, p, n, **kw):
            return spec('fast')(None, None, p, n, **self.kw, **kw)
    monkeypatch.setattr(compare, 'FastTree', Engine)
    monkeypatch.setattr(compare, 'timed', lambda fn, prompts, device: ([fn(p) for p in prompts], 10.0))
    monkeypatch.setattr(compare, 'append_csv', lambda path, fields, data: rows.extend(data))
    return compare, calls, rows


def test_compare_routes_plain_metrics_and_prompt_slice(compare_stub):
    compare, calls, rows = compare_stub
    compare.main(['--head', 'unused', '--budgets', '4', '8', '--max-depth', '2', '--first-prompt', '3', '--num-prompts', '2', '--max-tokens', '5'])
    assert len(rows) == 16
    assert {(kw['budget'], kw['max_depth']) for r, _, kw in calls if r == 'fast'} == {(0, 2), (4, 2), (8, 2)}
    assert {kw["attention"] for r, _, kw in calls if r == "fast"} == {"torch", "triton"}
    plain = rows[0]
    assert (plain['tau'], plain['average_nodes'], plain['identical_outputs'], plain['budget']) == (1, 0, '10/10', 0)
    assert {p for _, p, _ in calls} == {3, 4}
    for row in rows[1:]:
        assert (row['tau'], row['average_nodes'], row['identical_outputs']) == (2, 2, '10/10')
    trees = [kw for route, _, kw in calls if route == 'tree']
    assert all(kw['max_depth'] == 2 for kw in trees)
    assert {(kw['adaptive'], kw['attention'], kw['kv']) for kw in trees} == {
        (False, 'sdpa', 'fp16'), (True, 'sdpa', 'fp16'), (True, 'kernel', 'fp16'), (True, 'kernel', 'int4')}
    assert all(kw['k'] in (4, 8) for route, _, kw in calls if route == 'chain')


def test_compare_plain_prefill_only(compare_stub):
    compare, calls, rows = compare_stub
    compare.main(['--head', 'unused', '--routes', 'plain', '--max-tokens', '1', '--num-prompts', '1'])
    assert (rows[0]['tau'], rows[0]['average_nodes'], rows[0]['identical_outputs']) == (0, 0, '5/5')


def test_compare_rejects_empty_prompt_selection(compare_stub, monkeypatch):
    compare, calls, rows = compare_stub
    from reference.compare import timed
    monkeypatch.setattr(compare, 'timed', timed)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    with pytest.raises(SystemExit) as e:
        compare.main(['--head', 'unused', '--routes', 'plain', '--first-prompt', '10', '--num-prompts', '2'])
    assert e.value.code == 2
    assert not rows


@pytest.mark.parametrize('adaptive,backend,kv', [(False, 'sdpa', 'fp16'),
    (True, 'sdpa', 'fp16'), (True, 'kernel', 'fp16'), (True, 'kernel', 'int4')])
def test_real_tree_routes_depth_output_and_stats(adaptive, backend, kv):
    from reference.specdec import generate_plain
    from tree.generate import generate_with_tree
    model = tiny(4)
    head = DraftHead(HeadConfig.from_target(model.config)).double().eval()
    ids = torch.randint(0, 50, (65,))
    want = generate_plain(model, ids, 12)
    out, st = generate_with_tree(model, head, ids, 12, budget=6, max_depth=2,
        adaptive=adaptive, threshold=0, attention=backend, kv=kv)
    assert torch.equal(out, want)  # no compressed group yet for this short sequence
    assert max(st.depths) <= 2 and max(st.drafted) <= 6
    assert sum(st.produced) == len(out)-1
    assert st.tau == (len(out)-1) / st.target_calls


def test_export_matches_hf_layer():
    # Reuse the existing independently constructed HF Qwen layer oracle.
    from tests.test_export import test_exported_head_matches_vllm_eagle_formula
    test_exported_head_matches_vllm_eagle_formula()


def test_export_cli_files(tmp_path, monkeypatch):
    from integration import export_vllm
    from safetensors.torch import load_file
    target = tiny(0)
    head = DraftHead(HeadConfig.from_target(target.config)).double()
    ck = tmp_path / 'head.pt'
    torch.save({'target': 'local', 'step': 2, 'state_dict': head.state_dict()}, ck)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', lambda *a, **kw: target)
    out = tmp_path / 'export'
    assert export_vllm.main(['--head', str(ck), '--out', str(out)]) == 0
    cfg = json.loads((out / 'config.json').read_text())
    tensors = load_file(out / 'model.safetensors')
    assert cfg['model']['num_hidden_layers'] == 1
    assert all(t.dtype == torch.float16 and t.is_contiguous() for t in tensors.values())
    torch.testing.assert_close(tensors['fc.weight'], torch.cat(head.fuse.weight.chunk(2, 1)[::-1], 1).half())
    target.config.model_type = 'llama'
    with pytest.raises(SystemExit, match='supports Qwen2'):
        export_vllm.main(['--head', str(ck), '--out', str(tmp_path / 'unsupported')])


@pytest.mark.parametrize('fail', [False, True])
def test_benchmark_speculative_config_forward_and_cleanup(monkeypatch, fail):
    from baseline import benchmark as b
    config = '{"method":"eagle","model":"local/head","num_speculative_tokens":3}'
    seen = {}
    def start(cfg, **kw):
        seen['config'] = cfg
        return 'fake-process'
    monkeypatch.setattr(b.serve, 'start', start)
    monkeypatch.setattr(b.serve, 'stop', lambda *a: seen.update(stopped=a))
    monkeypatch.setattr(b, 'server_identity', lambda *a: 'mock')
    monkeypatch.setattr(b.serve, 'read_meta', lambda *a: {})
    monkeypatch.setattr(b.gpu, 'gpu_info', lambda *a: None)
    async def bench(*a):
        if fail:
            raise RuntimeError('fake failed request')
        return [], []
    monkeypatch.setattr(b, 'benchmark', bench)
    monkeypatch.setattr(b, 'append_csv', lambda *a: None)
    monkeypatch.setattr(b, 'print_table', lambda *a: None)
    args = ['--launch-server', '--speculative-config', config]
    if fail:
        with pytest.raises(RuntimeError, match='fake failed'):
            b.main(args)
    else:
        assert b.main(args) == 0
    assert seen['config'].extra_args == ['--speculative-config', config]
    assert seen['stopped'][1] == 'fake-process'
    with pytest.raises(SystemExit) as e:
        b.main(['--speculative-config', config])
    assert e.value.code == 2


@pytest.mark.parametrize('attach', [False, True])
def test_submit_attach_metadata_and_script(tmp_path, monkeypatch, attach):
    from kaggle_jobs import submit
    import ast
    import posixpath
    captured = {}
    monkeypatch.setattr(submit, 'source_files', lambda: [])
    def push(cmd, **kw):
        folder = Path(cmd[cmd.index('-p')+1])
        captured['meta'] = json.loads((folder / 'kernel-metadata.json').read_text())
        captured['code'] = (folder / 'run.py').read_text()
        captured['cmd'] = cmd
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(submit.subprocess, 'run', push)
    monkeypatch.setattr(sys, 'argv', ['submit.py', *(['--attach', 'train-head'] if attach else []), '--hours', '1.5', 'eval', '-m draft_head.eval --head attached/last.pt'])
    with pytest.raises(SystemExit) as e:
        submit.main()
    assert e.value.code == 0
    assert captured['meta']['kernel_sources'] == ([f'{submit.USER}/specdec-train-head'] if attach else [])
    assert captured['cmd'][-1] == '5400'
    code = ast.parse(captured['code'])
    attach_if = next(n for n in ast.walk(code) if isinstance(n, ast.If) and isinstance(n.test, ast.Constant) and isinstance(n.test.value, bool))
    assert attach_if.test.value is attach
    # Execute only the attachment block, with fake filesystem methods. No setup/commands.
    for found_count in (0, 1, 2):
        links = []
        fake_os = SimpleNamespace(walk=lambda root: [(f'/input/{i}', [], ['last.pt']) for i in range(found_count)],
            path=posixpath, makedirs=lambda p: None,
            symlink=lambda *p: links.append(p))
        block = compile(ast.Module(body=[attach_if], type_ignores=[]), '<attach-only>', 'exec')
        env = {'os': fake_os, 'SRC': '/tmp/specdec'}
        if attach and found_count != 1:
            with pytest.raises(SystemExit, match='exactly one'):
                exec(block, env)
        else:
            exec(block, env)
            assert links == ([('/input/0/last.pt', '/tmp/specdec/attached/last.pt')] if attach else [])
    if attach:  # a job that saved a converted head: the whole folder is linked
        links = []
        fake_os = SimpleNamespace(walk=lambda root: [('/input/0', ['eagle8b'], []), ('/input/0/eagle8b', [], ['config.json'])],
            path=posixpath, makedirs=lambda p: None, symlink=lambda *p: links.append(p))
        exec(block, {'os': fake_os, 'SRC': '/tmp/specdec'})
        assert links == [('/input/0/eagle8b', '/tmp/specdec/attached/eagle8b')]
