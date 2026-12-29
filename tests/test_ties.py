import json

from bench.ties import first_split, pairs


def test_first_split():
    assert first_split([1, 2, 3], [1, 2, 3]) is None
    assert first_split([1, 2, 3], [1, 5, 3]) == 1
    assert first_split([1, 2], [1, 2, 3]) == 2


def test_pairs_use_the_first_plain_run_and_only_common_prompts():
    row = lambda e, i, t: json.dumps({"engine": e, "dataset": "d", "index": i, "prompt": "p", "text": t})
    lines = [row("vllm-plain", 0, "a"), row("vllm-plain", 1, "b"), row("tree", 0, "c"), row("vllm-plain", 0, "later")]
    assert pairs(lines, "tree") == [("d", 0, "p", "a", "c")]
