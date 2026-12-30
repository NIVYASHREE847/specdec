"""The converted public head must load into one Llama layer, with nothing left over, and keep every value."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from integration.convert_eagle import convert  # noqa: E402

CFG = dict(architectures=["LlamaForCausalLM"], model_type="llama", hidden_size=16, intermediate_size=32, vocab_size=50,
           num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1, bias=False)


def public_head():
    """Same tensor names as yuhuili/EAGLE-LLaMA3.1-Instruct-8B."""
    m = transformers.LlamaForCausalLM(transformers.LlamaConfig(**{k: v for k, v in CFG.items() if k != "bias"}))
    s = {k.removeprefix("model."): v for k, v in m.state_dict().items()
         if k not in ("lm_head.weight", "model.norm.weight", "model.layers.0.input_layernorm.weight")}
    return m, {**s, "fc.weight": torch.randn(16, 32)}


def test_names_and_values():
    m, s = public_head()
    lm = torch.randn(50, 16)
    t, cfg = convert(s, lm, CFG)
    assert cfg["eagle_fc_bias"] is False and "bias" not in cfg["model"]
    assert cfg["model"]["skip_prenorm"] and cfg["model"]["skip_output_norm"]
    missing, unexpected = m.load_state_dict({k: v for k, v in t.items() if not k.startswith("fc.")}, strict=False)
    assert not unexpected and set(missing) == {"model.norm.weight", "model.layers.0.input_layernorm.weight"}
    torch.testing.assert_close(t["fc.weight"], s["fc.weight"])
    torch.testing.assert_close(t["lm_head.weight"], lm)


def test_wrong_target_is_refused():
    _, s = public_head()
    with pytest.raises(ValueError, match="differ"):
        convert(s, torch.randn(51, 16), CFG)
