"""GPU helpers built on NVML (package `nvidia-ml-py`, module `pynvml`).

NVML reads the driver directly. It never creates a CUDA context, so the
benchmark client can watch GPU memory without taking memory itself.
Every function returns None / [] when no NVIDIA GPU or driver is present,
so all code here also runs on a CPU-only laptop.

Note: NVML indices are *physical* GPU indices. They ignore CUDA_VISIBLE_DEVICES.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

_NVML = None
_NVML_TRIED = False


def _nvml():
    """Return the initialised pynvml module, or None when unavailable."""
    global _NVML, _NVML_TRIED
    if _NVML_TRIED:
        return _NVML
    _NVML_TRIED = True
    try:
        import pynvml

        pynvml.nvmlInit()
        _NVML = pynvml
    except Exception:  # ImportError, NVMLError_LibraryNotFound, NVMLError_DriverNotLoaded, ...
        _NVML = None
    return _NVML


def _s(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


@dataclass
class GpuInfo:
    index: int
    name: str
    total_mb: float
    used_mb: float
    compute_capability: tuple[int, int]


def driver_version() -> str | None:
    nv = _nvml()
    return _s(nv.nvmlSystemGetDriverVersion()) if nv else None


def list_gpus() -> list[GpuInfo]:
    nv = _nvml()
    if nv is None:
        return []
    out = []
    for i in range(nv.nvmlDeviceGetCount()):
        h = nv.nvmlDeviceGetHandleByIndex(i)
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        cc = tuple(nv.nvmlDeviceGetCudaComputeCapability(h))
        out.append(
            GpuInfo(
                index=i,
                name=_s(nv.nvmlDeviceGetName(h)),
                total_mb=mem.total / 2**20,
                used_mb=mem.used / 2**20,
                compute_capability=(int(cc[0]), int(cc[1])),
            )
        )
    return out


def gpu_info(index: int = 0) -> GpuInfo | None:
    for g in list_gpus():
        if g.index == index:
            return g
    return None


def compute_capability(index: int = 0) -> tuple[int, int] | None:
    g = gpu_info(index)
    return g.compute_capability if g else None


def used_mb(index: int = 0) -> float | None:
    nv = _nvml()
    if nv is None:
        return None
    h = nv.nvmlDeviceGetHandleByIndex(index)
    return nv.nvmlDeviceGetMemoryInfo(h).used / 2**20


class PeakMemorySampler:
    """Poll device memory in a background thread; read `.peak_mb` after exit.

    Usage:
        with PeakMemorySampler(gpu_index=0) as s:
            run_workload()
        print(s.peak_mb)   # None when NVML is unavailable

    This is *device-level* memory (all processes on that GPU), sampled every
    `interval_s`, so very short spikes between samples can be missed.
    """

    def __init__(self, gpu_index: int = 0, interval_s: float = 0.05):
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self):
        v = used_mb(self.gpu_index)
        if v is not None:
            self.peak_mb = v if self.peak_mb is None else max(self.peak_mb, v)

    def _loop(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def __enter__(self):
        if _nvml() is not None:
            self._sample()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._sample()
        return False
