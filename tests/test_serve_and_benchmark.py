import csv

import pytest

from baseline import serve
from baseline.benchmark import CSV_FIELDS, DEFAULT_PROMPTS, append_csv, load_prompts, select_prompts


def test_dtype_auto_is_fp16_on_t4_and_bf16_on_ampere():
    assert serve.resolve_dtype("auto", (7, 5)) == "float16"  # T4: no BF16
    assert serve.resolve_dtype("auto", (8, 0)) == "bfloat16"  # A100
    assert serve.resolve_dtype("auto", (8, 9)) == "bfloat16"  # L40S
    assert serve.resolve_dtype("auto", None) == "float16"
    assert serve.resolve_dtype("float32", (8, 0)) == "float32"


def test_build_command_flags():
    cfg = serve.ServeConfig(extra_args=["--enforce-eager"])
    cmd = serve.build_command(cfg, "float16")
    assert cmd[1:3] == ["-m", "vllm.entrypoints.openai.api_server"]
    assert cmd[cmd.index("--model") + 1] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cmd[cmd.index("--dtype") + 1] == "float16"
    assert "--no-enable-prefix-caching" in cmd
    assert cmd[-1] == "--enforce-eager"


def test_server_env_uses_v0_engine_only_below_sm80():
    cfg = serve.ServeConfig(gpu=1)
    t4 = serve.server_env(cfg, (7, 5), base={})
    a100 = serve.server_env(cfg, (8, 0), base={})
    assert t4["VLLM_USE_V1"] == "0" and t4["CUDA_VISIBLE_DEVICES"] == "1"
    assert "VLLM_USE_V1" not in a100


def test_prompt_set_is_valid():
    ps = load_prompts(DEFAULT_PROMPTS)
    assert len(ps) >= 32
    assert len({p["prompt"] for p in ps}) == len(ps)


def test_select_prompts_rotates_between_runs():
    ps = [{"prompt": str(i)} for i in range(10)]
    assert select_prompts(ps, 4, 0) == ["0", "1", "2", "3"]
    assert select_prompts(ps, 4, 1) == ["4", "5", "6", "7"]
    assert select_prompts(ps, 4, 2) == ["8", "9", "0", "1"]  # wraps around
    assert len(select_prompts(ps, 16, 0)) == 16


def test_append_csv_writes_header_once_and_rejects_other_header(tmp_path):
    p = tmp_path / "b.csv"
    row = {k: 1 for k in CSV_FIELDS}
    row["ttft_ms"] = float("nan")  # NaN is written as empty, never as a fake number
    append_csv(p, CSV_FIELDS, [row])
    append_csv(p, CSV_FIELDS, [row])
    rows = list(csv.DictReader(open(p, newline="")))
    assert len(rows) == 2 and rows[0]["ttft_ms"] == ""
    with pytest.raises(ValueError):
        append_csv(p, ["other"], [{"other": 1}])
