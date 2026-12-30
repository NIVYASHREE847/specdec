"""Splitting vLLM over two GPUs changes only the flags and the visible GPUs."""
from baseline import serve


def test_two_gpus():
    cfg = serve.ServeConfig(tensor_parallel=2)
    cmd = serve.build_command(cfg, "float16")
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
    env = serve.server_env(cfg, (7, 5), {})
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1" and env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def test_one_gpu_is_unchanged():
    cfg = serve.ServeConfig(gpu=1)
    assert "--tensor-parallel-size" not in serve.build_command(cfg, "float16")
    assert serve.server_env(cfg, (7, 5), {})["CUDA_VISIBLE_DEVICES"] == "1"
