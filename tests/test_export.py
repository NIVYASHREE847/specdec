"""The exported head must compute the same thing under vLLM's formula (checked with HF's Qwen2 layer)."""
import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from draft_head.model import DraftHead, HeadConfig  # noqa: E402
from integration.export_vllm import to_vllm  # noqa: E402
from tests.test_specdec import VOCAB, tiny  # noqa: E402


def test_exported_head_matches_vllm_eagle_formula():
    target = tiny(0)
    torch.manual_seed(1)
    head = DraftHead(HeadConfig.from_target(target.config)).double()
    tensors, config = to_vllm(head.state_dict(), target.get_input_embeddings().weight, target.lm_head.weight,
                              target.config.to_dict())
    assert config["model"]["num_hidden_layers"] == 1 and config["eagle_fc_bias"] is True
    assert config["model"]["skip_prenorm"] is False and config["model"]["skip_output_norm"] is True

    ids = torch.randint(0, VOCAB, (1, 12))
    hidden = target.model(ids).last_hidden_state
    ours, _ = head(hidden[:, :-1], target.get_input_embeddings()(ids[:, 1:]), torch.arange(11)[None])

    # vllm/model_executor/models/eagle.py, forward(): token p is paired with hidden state p-1,
    # inputs are [embedding, hidden], and the input at position 0 is zeroed after fc.
    cfg = copy.deepcopy(target.config)
    cfg.num_hidden_layers = 1
    layer = transformers.Qwen2ForCausalLM(cfg).double().eval()
    missing, unexpected = layer.load_state_dict({k: v for k, v in tensors.items() if not k.startswith("fc.")}, strict=False)
    assert not unexpected and missing == ["model.norm.weight"]
    layer.model.norm = torch.nn.Identity()
    prev = torch.cat([torch.zeros_like(hidden[:, :1]), hidden[:, :-1]], 1)
    x = torch.nn.functional.linear(torch.cat([layer.model.embed_tokens(ids), prev], -1), tensors["fc.weight"], tensors["fc.bias"])
    x[:, 0] = 0
    theirs = layer.model(inputs_embeds=x).last_hidden_state[:, 1:]
    torch.testing.assert_close(ours, theirs, atol=1e-6, rtol=1e-6)
