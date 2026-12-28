"""Independent CPU regressions; no downloads or GPU. Failing cases are intentional."""
import asyncio
import contextlib
import json
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import transformers

from draft_head import data, train
from draft_head.loss import head_loss
from draft_head.model import DraftHead, HeadConfig
from draft_head.generate import generate_with_head
from integration import server
from integration.export_vllm import to_vllm
from kernels.quant import GROUP, quantize_kv, dequantize_kv
from kernels.reference import tree_attention_ref


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def tiny():
    torch.manual_seed(10)
    cfg = transformers.Qwen2Config(vocab_size=24, hidden_size=16, intermediate_size=24,
                                  num_hidden_layers=1, num_attention_heads=4,
                                  num_key_value_heads=2, eos_token_id=None)
    return transformers.Qwen2ForCausalLM(cfg).eval().requires_grad_(False)


def test_loss_alignment_and_response_mask():
    target = tiny()
    ids, _, mask = data.collate([([1, 2, 3, 4, 5], 3), ([6, 7, 8], 2)], 0)
    hidden = torch.arange(2 * 5 * 16).reshape(2, 5, 16).float() / 100

    def oracle(feat, emb, pos):
        torch.testing.assert_close(feat, hidden[:, :-1])
        torch.testing.assert_close(emb, target.get_input_embeddings()(ids[:, 1:]))
        torch.testing.assert_close(pos, torch.arange(4).expand(2, -1))
        return hidden[:, 1:], None

    loss, info = head_loss(oracle, target.lm_head, target.get_input_embeddings(), hidden, ids, mask)
    expected_mask = torch.tensor([[False, True, True, True], [True, True, False, False]])
    assert torch.equal(mask[:, 1:], expected_mask)
    p = target.lm_head(hidden[:, 1:][expected_mask]).softmax(-1)
    torch.testing.assert_close(loss, -(p * p.log()).sum(-1).mean())
    assert info['l1'] == 0 and info['top1'] == 1


def test_blank_rope_shift_and_chunked_cache():
    torch.manual_seed(12)
    head = DraftHead(HeadConfig(16, 24, 4, 2)).double()
    feat, emb = torch.randn(2, 7, 16).double(), torch.randn(2, 7, 16).double()
    pos = torch.arange(7).expand(2, -1)
    full, cache = head(feat, emb, pos)
    shifted, _ = head(feat, emb, pos + 1)
    assert cache[0].shape[2] == 8
    torch.testing.assert_close(full, shifted, atol=1e-6, rtol=1e-6)
    a, past = head(feat[:, :3], emb[:, :3], pos[:, :3])
    b, _ = head(feat[:, 3:], emb[:, 3:], pos[:, 3:], past=past)
    torch.testing.assert_close(torch.cat([a, b], 1), full)


def test_fp16_frozen_target_backward():
    target = tiny().half()
    head = DraftHead(HeadConfig.from_target(target.config))
    ids = torch.tensor([[1, 2, 3, 4]])
    hidden = target.model(ids).last_hidden_state
    with torch.autocast('cpu', dtype=torch.float16):
        loss, _ = head_loss(head, target.lm_head, target.get_input_embeddings(), hidden,
                            ids, torch.ones_like(ids, dtype=torch.bool))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert all(p.grad is None for p in target.parameters())


class TextTok:
    eos_token_id = 23
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return 'prompt'

    def __call__(self, text, **kwargs):
        return {'input_ids': [1, 2] if text == 'prompt' else [3] * int(text)}


def dataset_patch(monkeypatch, n=5):
    rows = [{'messages': [{'role': 'user', 'content': 'x'},
                          {'role': 'assistant', 'content': '8'}]} for _ in range(n)]
    monkeypatch.setitem(sys.modules, 'datasets', SimpleNamespace(load_dataset=lambda *a, **k: rows))


def test_data_truncation_and_resume_order(monkeypatch):
    dataset_patch(monkeypatch, 6)
    full = list(data.batches(TextTok(), 2, 8))
    resumed = list(data.batches(TextTok(), 2, 8, start=full[0][0]))
    assert [i for i, _ in resumed] == [4, 6]
    for (_, got), (_, want) in zip(resumed, full[1:]):
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b)
    assert full[0][1][0].shape == (2, 8)


def test_data_does_not_drop_last_valid_examples(monkeypatch):
    dataset_patch(monkeypatch, 5)
    batches = list(data.batches(TextTok(), 2, 16))
    assert sum(len(batch[0]) for _, batch in batches) == 5
    assert batches[-1][0] == 5


@pytest.fixture
def cpu_training(monkeypatch):
    """Run the real training loop; replace only device/AMP and external model/data IO."""
    target = tiny()
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **k: TextTok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', lambda *a, **k: target)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (7, 5))
    tensor_to, module_to, load = torch.Tensor.to, torch.nn.Module.to, torch.load

    def cpu_to(original):
        def move(self, *args, **kwargs):
            if args and args[0] == 'cuda':
                args = ('cpu', *args[1:])
            return original(self, *args, **kwargs)
        return move

    monkeypatch.setattr(torch.Tensor, 'to', cpu_to(tensor_to))
    monkeypatch.setattr(torch.nn.Module, 'to', cpu_to(module_to))
    monkeypatch.setattr(torch, 'load', lambda path, **kw: load(path, **{**kw, 'map_location': 'cpu'}))
    monkeypatch.setattr(torch, 'autocast', lambda *a, **k: contextlib.nullcontext())
    scaler = torch.amp.GradScaler
    monkeypatch.setattr(torch.amp, 'GradScaler', lambda *a, **k: scaler('cpu', enabled=False))
    dataset_patch(monkeypatch, 4)
    return target


def run_train(path, *extra):
    train.main(['--dir', str(path), '--examples', '4', '--batch-size', '1', '--max-len', '16',
                '--noise', '0.3', '--log-every', '1', '--save-every', '1', *extra])
    return torch.load(path / 'last.pt', weights_only=True)


@pytest.mark.parametrize('noise', ['0', '0.3'])
def test_resume_reproduces_uninterrupted_training(cpu_training, tmp_path, noise):
    full = run_train(tmp_path / 'full', '--noise', noise)
    stopped = run_train(tmp_path / 'resume', '--max-minutes', '-1', '--noise', noise)
    assert stopped['idx'] == 1
    resumed = run_train(tmp_path / 'resume', '--resume', '--noise', noise)
    assert resumed['idx'] == full['idx'] == 4
    assert resumed['opt']['param_groups'][0]['lr'] == full['opt']['param_groups'][0]['lr']
    for key, want in full['state_dict'].items():
        torch.testing.assert_close(resumed['state_dict'][key], want, atol=0, rtol=0,
                                   msg=f'resume changed {key}: RNG state must be restored')


def test_resume_restores_nondefault_lr_schedule(cpu_training, tmp_path):
    full = run_train(tmp_path / 'full', '--lr', '0.01', '--noise', '0')
    run_train(tmp_path / 'resume', '--lr', '0.01', '--noise', '0', '--max-minutes', '-1')
    resumed = run_train(tmp_path / 'resume', '--resume', '--noise', '0')
    assert resumed['opt']['param_groups'][0]['lr'] == full['opt']['param_groups'][0]['lr']


def test_atomic_checkpoint_survives_failed_write(cpu_training, tmp_path, monkeypatch):
    old = run_train(tmp_path, '--max-minutes', '-1')
    original = (tmp_path / 'last.pt').read_bytes()

    def fail(obj, path):
        path.write_bytes(b'partial')
        raise OSError('simulated disk full')

    monkeypatch.setattr(torch, 'save', fail)
    with pytest.raises(OSError, match='disk full'):
        run_train(tmp_path, '--resume')
    assert (tmp_path / 'last.pt').read_bytes() == original
    assert torch.load(tmp_path / 'last.pt', weights_only=True)['step'] == old['step']


@pytest.mark.parametrize('k', [0, 1, 4])
def test_chain_matches_full_recompute_and_eos(k):
    target = tiny()
    head = DraftHead(HeadConfig.from_target(target.config))
    prompt = torch.tensor([1, 2, 3])
    seq = prompt.clone()
    for _ in range(12):
        seq = torch.cat([seq, target(seq[None]).logits[0, -1].argmax().view(1)])
    expected = seq[len(prompt):]
    got, _ = generate_with_head(target, head, prompt, 12, k=k)
    assert torch.equal(got, expected)
    eos = int(expected[3])
    got, _ = generate_with_head(target, head, prompt, 12, k=k, eos_ids=[eos])
    assert torch.equal(got, expected[:expected.tolist().index(eos) + 1])


def test_quantized_finite_fp16_extremes_stay_finite():
    k = torch.zeros(1, 1, GROUP, 16, dtype=torch.float16)
    k[:, :, ::2] = -65504
    k[:, :, 1::2] = 65504
    v = k.transpose(2, 3).contiguous().reshape_as(k)
    q = quantize_kv(k, v)
    dk, dv = dequantize_kv(q, dtype=torch.float16)
    assert torch.isfinite(dk).all() and torch.isfinite(dv).all()


def test_reference_gqa_quant_prefix_and_partial_block():
    torch.manual_seed(8)
    q = torch.randn(2, 4, 3, 16)
    k, v = torch.randn(2, 2, 69, 16), torch.randn(2, 2, 69, 16)
    quant = quantize_kv(k[:, :, :64], v[:, :, :64])
    dk, dv = dequantize_kv(quant)
    mask = torch.eye(3, dtype=torch.bool)
    allowed = torch.cat([torch.ones(3, 66, dtype=torch.bool), mask], -1)
    want = F.scaled_dot_product_attention(q, torch.cat([dk, k[:, :, 64:]], 2).repeat_interleave(2, 1),
                                         torch.cat([dv, v[:, :, 64:]], 2).repeat_interleave(2, 1), attn_mask=allowed)
    got = tree_attention_ref(q, k[:, :, 64:], v[:, :, 64:], mask, quant)
    torch.testing.assert_close(got, want)


def test_export_fusion_order_and_independent_storage():
    target = tiny()
    head = DraftHead(HeadConfig.from_target(target.config))
    tensors, cfg = to_vllm(head.state_dict(), target.get_input_embeddings().weight,
                           target.lm_head.weight, target.config.to_dict())
    f, e = torch.randn(3, 16), torch.randn(3, 16)
    torch.testing.assert_close(F.linear(torch.cat([e, f], -1), tensors['fc.weight'], tensors['fc.bias']),
                               head.fuse(torch.cat([f, e], -1)))
    assert tensors['fc.bias'].data_ptr() != head.fuse.bias.data_ptr()
    assert cfg['model']['skip_output_norm'] and not cfg['model']['skip_prenorm']


class ByteTok:
    eos_token_id = 256

    def apply_chat_template(self, *a, **k):
        return torch.tensor([[1, 2]])

    def decode(self, ids, **k):
        return bytes(i for i in ids if i != self.eos_token_id).decode('utf8', errors='replace')


def endpoint():
    app = server.create_app(torch.nn.Linear(1, 1), None, ByteTok(), 'm')
    return next(r.endpoint for r in app.routes if r.path == '/v1/chat/completions')


def request():
    return server.ChatRequest(model='m', messages=[{'role': 'user', 'content': 'x'}],
                              max_tokens=10, stream=True)


def test_stream_flushes_incomplete_utf8_at_eos(monkeypatch):
    def generate(*a, on_step, **k):
        on_step([0xE2], 0, [])
        on_step([256], 0, [])
        return torch.tensor([0xE2, 256]), None

    monkeypatch.setattr(server, 'generate_with_tree', generate)

    async def go():
        response = await endpoint()(request())
        return [c async for c in response.body_iterator]

    chunks = asyncio.run(go())
    objects = [json.loads(c[6:]) for c in chunks if '[DONE]' not in c]
    text = ''.join(c['choices'][0]['delta'].get('content', '') for c in objects if c['choices'])
    assert text == ByteTok().decode([0xE2, 256])
    assert objects[-2]['choices'][0]['finish_reason'] == 'stop'


def test_cancel_scope_holds_lock_until_worker_finishes(monkeypatch):
    """Starlette cancels streaming inside an AnyIO cancel scope on disconnect."""
    import anyio
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    overlapping = []
    calls = []

    def generate(*a, on_step, **k):
        calls.append(1)
        if len(calls) == 1:
            started.set()
            release.wait(2)
            finished.set()
        else:
            overlapping.append(not finished.is_set())
        on_step([97], 0, [])
        return torch.tensor([97]), None

    monkeypatch.setattr(server, 'generate_with_tree', generate)

    async def go():
        chat = endpoint()
        scope_ready = asyncio.Event()
        scopes = []

        async def first():
            with anyio.CancelScope() as scope:
                scopes.append(scope)
                scope_ready.set()
                response = await chat(request())
                async for _ in response.body_iterator:
                    pass

        task = asyncio.create_task(first())
        try:
            await scope_ready.wait()
            assert await asyncio.to_thread(started.wait, 1)
            scopes[0].cancel()
            await asyncio.sleep(0.02)
            second = await chat(request())

            async def drain():
                return [c async for c in second.body_iterator]

            other = asyncio.create_task(drain())
            await asyncio.sleep(0.05)
            release.set()
            await asyncio.wait_for(asyncio.gather(task, other), 3)
        finally:
            release.set()
        assert not any(overlapping), 'second request entered GPU while cancelled worker was still running'

    asyncio.run(go())
