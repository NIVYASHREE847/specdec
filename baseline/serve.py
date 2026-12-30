"""Start / stop a vLLM OpenAI-compatible server as a background process.

Works from a Kaggle/Colab cell (the server keeps running after the cell ends):
    !python -m baseline.serve start                  # Qwen2.5-1.5B-Instruct on GPU 0, port 8000
    !python -m baseline.serve status
    !python -m baseline.serve stop

Extra vLLM flags go after `--`:
    !python -m baseline.serve start -- --enforce-eager

Server log:    logs/vllm_<port>.log
Server config: logs/vllm_<port>.json  (read by the benchmark and copied into the CSV)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from common import gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = REPO_ROOT / "logs"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass
class ServeConfig:
    model: str = DEFAULT_MODEL
    host: str = "127.0.0.1"
    port: int = 8000
    gpu: int = 0  # physical GPU index (Kaggle T4 x2 -> use 0)
    dtype: str = "auto"  # auto: float16 on T4 (no BF16), bfloat16 on A100/L40S
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.85
    seed: int = 0
    tensor_parallel: int = 1  # split the model over this many GPUs, starting at `gpu`
    enable_prefix_caching: bool = False  # off: repeated prompts must not get free prefill
    extra_args: list[str] = field(default_factory=list)


def base_url(port: int, host: str = "127.0.0.1") -> str:
    return f"http://{host}:{port}"


def log_path(port: int) -> Path:
    return LOG_DIR / f"vllm_{port}.log"


def pid_path(port: int) -> Path:
    return LOG_DIR / f"vllm_{port}.pid"


def meta_path(port: int) -> Path:
    return LOG_DIR / f"vllm_{port}.json"


def resolve_dtype(dtype: str, cc: tuple[int, int] | None) -> str:
    if dtype != "auto":
        return dtype
    if cc is not None and cc >= (8, 0):
        return "bfloat16"
    return "float16"


def build_command(cfg: ServeConfig, dtype: str) -> list[str]:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", cfg.model,
        "--host", cfg.host,
        "--port", str(cfg.port),
        "--dtype", dtype,
        "--max-model-len", str(cfg.max_model_len),
        "--gpu-memory-utilization", str(cfg.gpu_memory_utilization),
        "--seed", str(cfg.seed),
        "--disable-log-requests",
        "--enable-prefix-caching" if cfg.enable_prefix_caching else "--no-enable-prefix-caching",
    ]
    if cfg.tensor_parallel > 1:
        cmd += ["--tensor-parallel-size", str(cfg.tensor_parallel)]
    return cmd + list(cfg.extra_args)


def server_env(cfg: ServeConfig, cc: tuple[int, int] | None, base: dict | None = None) -> dict:
    env = dict(os.environ if base is None else base)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(cfg.gpu + i) for i in range(cfg.tensor_parallel))
    if cfg.tensor_parallel > 1:
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if cc is not None and cc < (8, 0):
        # vLLM's V1 engine needs compute capability >= 8.0. T4 is 7.5 -> use the V0 engine.
        env.setdefault("VLLM_USE_V1", "0")
    return env


def is_healthy(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return False


def tail(path: Path, n: int = 40) -> str:
    if not path.exists():
        return "(no log file)"
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


def wait_healthy(url: str, timeout: float, proc: subprocess.Popen | None = None,
                 log: Path | None = None) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if is_healthy(url):
            return time.time() - t0
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"vLLM exited with code {proc.returncode} before becoming healthy.\n"
                f"--- last log lines ({log}) ---\n{tail(log) if log else ''}"
            )
        time.sleep(2)
    raise TimeoutError(f"vLLM not healthy after {timeout:.0f}s.\n--- last log lines ---\n{tail(log) if log else ''}")


def start(cfg: ServeConfig, wait: bool = True, timeout: float = 900) -> subprocess.Popen:
    url = base_url(cfg.port)
    if is_healthy(url):
        raise RuntimeError(f"a server is already running on port {cfg.port}; run `python -m baseline.serve stop` first")
    cc = gpu.compute_capability(cfg.gpu)
    dtype = resolve_dtype(cfg.dtype, cc)
    cmd = build_command(cfg, dtype)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = log_path(cfg.port)
    print(f"starting vLLM: {' '.join(cmd)}")
    print(f"log: {log}")
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env=server_env(cfg, cc), cwd=REPO_ROOT,
            start_new_session=(os.name == "posix"),  # survive the notebook cell that started it
        )
    try:
        pid_path(cfg.port).write_text(str(proc.pid))
        info = gpu.gpu_info(cfg.gpu)
        meta = {
            **asdict(cfg),
            "dtype_resolved": dtype,
            "compute_capability": list(cc) if cc else None,
            "gpu_name": info.name if info else None,
            "gpu_total_mb": round(info.total_mb) if info else None,
            "command": cmd,
            "pid": proc.pid,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        meta_path(cfg.port).write_text(json.dumps(meta, indent=2))
        if wait:
            took = wait_healthy(url, timeout, proc, log)
            print(f"vLLM healthy at {url} after {took:.0f}s (pid {proc.pid})")
    except BaseException:  # includes metadata failures and Ctrl+C after spawning
        stop(cfg.port, proc)
        raise
    return proc


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def stop(port: int = 8000, proc: subprocess.Popen | None = None, timeout: float = 60) -> None:
    pp = pid_path(port)
    pid = proc.pid if proc is not None else (int(pp.read_text()) if pp.exists() else None)
    if pid is None:
        print(f"no pid file for port {port}; nothing to stop")
        return
    sig_term = getattr(signal, "SIGTERM")
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(pid), sig_term)  # vLLM spawns worker processes: kill the group
        else:
            os.kill(pid, sig_term)
    except ProcessLookupError:
        pass
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            break
        if proc is None and not _alive(pid):
            break
        time.sleep(1)
    else:
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
    pp.unlink(missing_ok=True)
    print(f"stopped vLLM pid {pid}")


def read_meta(port: int) -> dict | None:
    p = meta_path(port)
    return json.loads(p.read_text()) if p.exists() else None


def add_serve_args(ap: argparse.ArgumentParser) -> None:
    d = ServeConfig()
    ap.add_argument("--model", default=d.model)
    ap.add_argument("--port", type=int, default=d.port)
    ap.add_argument("--gpu", type=int, default=d.gpu)
    ap.add_argument("--dtype", default=d.dtype, choices=["auto", "float16", "bfloat16", "float32"])
    ap.add_argument("--max-model-len", type=int, default=d.max_model_len)
    ap.add_argument("--gpu-memory-utilization", type=float, default=d.gpu_memory_utilization)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--prefix-caching", action="store_true")


def config_from_args(args, extra: list[str]) -> ServeConfig:
    return ServeConfig(
        model=args.model, port=args.port, gpu=args.gpu, dtype=args.dtype,
        max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed, enable_prefix_caching=args.prefix_caching, extra_args=extra,
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["start", "stop", "status"])
    add_serve_args(ap)
    ap.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args(argv)
    if args.action == "start":
        start(config_from_args(args, extra), wait=True, timeout=args.timeout)
    elif args.action == "stop":
        stop(args.port)
    else:
        url = base_url(args.port)
        print(f"{url}: {'healthy' if is_healthy(url) else 'not running'}")
        meta = read_meta(args.port)
        if meta:
            print(json.dumps({k: meta[k] for k in ("model", "dtype_resolved", "gpu_name", "pid")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
