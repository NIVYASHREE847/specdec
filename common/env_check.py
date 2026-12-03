"""Phase 1 environment check.

Prints Python / torch / CUDA / triton / vllm versions, every GPU (name, memory,
compute capability, BF16/FP8 support), compares installed versions with the
pins in requirements-*.txt, and saves everything as JSON in bench/results/.

Run (laptop or notebook cell):
    python -m common.env_check                 # report + JSON
    python -m common.env_check --smoke         # also run fp16 matmul + Triton kernel on GPU
    python -m common.env_check --freeze        # also save `pip freeze` lock file
    python -m common.env_check --require-gpu   # exit code 1 if no CUDA GPU
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import socket
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from common import gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "bench" / "results"

PACKAGES = [
    "torch",
    "triton",
    "vllm",
    "xformers",
    "transformers",
    "huggingface_hub",
    "httpx",
    "nvidia-ml-py",
    "pytest",
]


def canon(name: str) -> str:
    """PEP 503 normalised package name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def parse_pins(req_path: Path) -> dict[str, str]:
    """Read `name==version` lines from a requirements file."""
    pins: dict[str, str] = {}
    for raw in Path(req_path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)(\[[^\]]*\])?==([^\s;]+)", line)
        if m:
            pins[canon(m.group(1))] = m.group(3)
    return pins


def check_pins(req_path: Path) -> list[dict]:
    """Return one entry per pinned package whose installed version differs.

    Local version labels are ignored: torch "2.6.0+cu124" matches pin "2.6.0".
    """
    problems = []
    for name, pinned in parse_pins(req_path).items():
        installed = pkg_version(name)
        base = installed.split("+", 1)[0] if installed else None
        if base != pinned:
            problems.append({"package": name, "pinned": pinned, "installed": installed})
    return problems


def collect() -> dict:
    info: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: pkg_version(p) for p in PACKAGES},
        "nvidia_driver": gpu.driver_version(),
        "cuda_available": False,
        "gpus": [],
    }
    try:
        import torch
    except ImportError:
        info["torch_error"] = "torch is not installed"
        return info

    info["torch_cuda_build"] = torch.version.cuda  # CUDA version torch was compiled with
    info["cuda_available"] = torch.cuda.is_available()
    if info["cuda_available"]:
        info["cudnn"] = torch.backends.cudnn.version()
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            cc = (p.major, p.minor)
            info["gpus"].append(
                {
                    "index": i,
                    "name": p.name,
                    "total_mb": round(total / 2**20),
                    "free_mb": round(free / 2**20),
                    "sm_count": p.multi_processor_count,
                    "compute_capability": f"{p.major}.{p.minor}",
                    "bf16_supported": cc >= (8, 0),  # Ampere+
                    "fp8_supported": cc >= (8, 9),  # Ada / Hopper+
                }
            )
    return info


def smoke() -> dict:
    """Run a tiny fp16 matmul and a Triton kernel on GPU 0 and check results."""
    out: dict = {}
    import torch

    if not torch.cuda.is_available():
        return {"skipped": "no CUDA GPU"}
    torch.manual_seed(0)
    a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    b = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    try:
        ref = (a.float() @ b.float()).half()
        torch.testing.assert_close(a @ b, ref, atol=0.5, rtol=1e-2)
        out["fp16_matmul"] = "PASS"
    except Exception as e:  # report, do not hide
        out["fp16_matmul"] = f"FAIL: {e!r}"
    try:
        from common._triton_smoke import triton_add

        x = torch.randn(10_000, device="cuda")
        y = torch.randn(10_000, device="cuda")
        torch.testing.assert_close(triton_add(x, y), x + y)
        out["triton_add"] = "PASS"
    except Exception as e:
        out["triton_add"] = f"FAIL: {e!r}"
    return out


def gpu_slug(info: dict) -> str:
    if not info["gpus"]:
        return "cpu"
    name = info["gpus"][0]["name"]
    name = re.sub(r"^(NVIDIA|Tesla)\s+", "", name, flags=re.I)
    name = re.sub(r"^(NVIDIA|Tesla)\s+", "", name, flags=re.I)
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()


def print_report(info: dict, pin_file: Path, pin_problems: list[dict]) -> None:
    w = 22
    print("=" * 64)
    print("specdec environment check")
    print("=" * 64)
    print(f"{'python':<{w}}{info['python']}")
    print(f"{'platform':<{w}}{info['platform']}")
    for p, v in info["packages"].items():
        print(f"{p:<{w}}{v or 'not installed'}")
    print(f"{'nvidia driver':<{w}}{info['nvidia_driver'] or 'none'}")
    if "torch_error" in info:
        print(f"{'torch':<{w}}{info['torch_error']}")
    else:
        print(f"{'torch CUDA build':<{w}}{info['torch_cuda_build'] or 'cpu-only build'}")
        print(f"{'cuda available':<{w}}{info['cuda_available']}")
    if info.get("cudnn"):
        print(f"{'cudnn':<{w}}{info['cudnn']}")
    if not info["gpus"]:
        print(f"{'GPU':<{w}}none (CPU-only machine: unit tests only)")
    for g in info["gpus"]:
        print(
            f"GPU {g['index']:<{w - 4}}{g['name']} | {g['total_mb']} MB total, "
            f"{g['free_mb']} MB free | cc {g['compute_capability']} | "
            f"SMs {g['sm_count']} | bf16={g['bf16_supported']} fp8={g['fp8_supported']}"
        )
    if "smoke" in info:
        for k, v in info["smoke"].items():
            print(f"{'smoke ' + k:<{w}}{v}")
    print("-" * 64)
    if pin_problems:
        print(f"Pin mismatches vs {pin_file.name}:")
        for p in pin_problems:
            print(f"  {p['package']}: pinned {p['pinned']}, installed {p['installed']}")
    else:
        print(f"All pins in {pin_file.name} match.")
    print("=" * 64)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="run fp16 matmul + Triton kernel on GPU")
    ap.add_argument("--freeze", action="store_true", help="save `pip freeze` to bench/results/")
    ap.add_argument("--require-gpu", action="store_true", help="exit 1 if no CUDA GPU")
    ap.add_argument("--req", type=Path, default=None, help="requirements file to check pins against")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)

    info = collect()
    if args.smoke:
        info["smoke"] = smoke() if "torch_error" not in info else {"skipped": "torch missing"}

    pin_file = args.req or REPO_ROOT / (
        "requirements-gpu.txt" if info["cuda_available"] else "requirements-cpu.txt"
    )
    pin_problems = check_pins(pin_file)
    info["pin_file"] = pin_file.name
    info["pin_mismatches"] = pin_problems
    print_report(info, pin_file, pin_problems)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    slug = gpu_slug(info)
    json_path = args.out_dir / f"env_{slug}.json"
    json_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"saved {json_path.relative_to(REPO_ROOT) if json_path.is_relative_to(REPO_ROOT) else json_path}")

    if args.freeze:
        lock = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True
        ).stdout
        lock_path = args.out_dir / f"requirements-lock-{slug}.txt"
        lock_path.write_text(lock, encoding="utf-8")
        print(f"saved {lock_path.name} ({len(lock.splitlines())} packages)")

    smoke_failed = any(str(v).startswith("FAIL") for v in info.get("smoke", {}).values())
    if args.require_gpu and not info["cuda_available"]:
        print("ERROR: --require-gpu given but no CUDA GPU is visible.")
        return 1
    return 1 if smoke_failed else 0


if __name__ == "__main__":
    sys.exit(main())
