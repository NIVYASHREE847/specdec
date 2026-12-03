import math

import pytest

from common.metrics import BenchmarkError, RequestResult, median_over_runs, summarize_run


def test_request_result_properties():
    r = RequestResult(send_t=0.0, first_token_t=0.1, end_t=1.1, output_tokens=11)
    assert r.ok
    assert r.ttft_s == pytest.approx(0.1)
    assert r.e2e_s == pytest.approx(1.1)
    assert r.tpot_s == pytest.approx(0.1)  # 1.0 s over 10 tokens after the first


def test_tpot_undefined_for_single_token():
    r = RequestResult(send_t=0.0, first_token_t=0.1, end_t=0.1, output_tokens=1)
    assert math.isnan(r.tpot_s)


def test_summarize_run_known_values():
    rs = [
        RequestResult(0.0, 1.1, 0.1, 11),
        RequestResult(0.0, 2.2, 0.2, 21),
    ]
    s = summarize_run(rs, wall_s=2.2)
    assert s["ttft_ms"] == pytest.approx(150.0)
    assert s["tpot_ms"] == pytest.approx(100.0)
    assert s["e2e_ms"] == pytest.approx(1650.0)
    assert s["tok_s_per_request"] == pytest.approx((11 / 1.1 + 21 / 2.2) / 2)
    assert s["throughput_tok_s"] == pytest.approx(32 / 2.2)
    assert s["output_tokens"] == 32
    assert s["min_output_tokens"] == 11


def test_failed_request_raises_instead_of_reporting():
    rs = [RequestResult(0.0, 1.0, 0.1, 10), RequestResult(0.0, 1.0, None, 0, error="HTTP 500: boom")]
    with pytest.raises(BenchmarkError, match="HTTP 500"):
        summarize_run(rs, 1.0)


def test_median_over_runs_is_median_not_mean():
    runs = [{"x": v} for v in [1.0, 2.0, 100.0, 3.0, 4.0]]
    assert median_over_runs(runs, ["x"])["x"] == 3.0
