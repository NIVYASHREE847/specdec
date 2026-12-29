from baseline.client import chat_payload


def test_requests_are_plain_greedy():
    """Without an explicit value vLLM applies Qwen's default repetition penalty of 1.1."""
    p = chat_payload("m", "hi", 8)
    assert p["temperature"] == 0.0
    assert p["repetition_penalty"] == 1.0
