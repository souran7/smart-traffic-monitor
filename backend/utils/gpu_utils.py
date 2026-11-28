"""GPU detection, CUDA device selection, and NVML telemetry utilities."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

logger = logging.getLogger(__name__)

_nvml_initialized = False
_nvml_failed = False


@dataclass(slots=True)
class GPUStatus:
    """Snapshot of GPU availability and live hardware metrics."""

    gpu_available: bool
    active_device: str
    device_name: str
    cuda_version: str | None
    gpu_utilization_pct: float | None
    memory_used_mb: float | None
    memory_total_mb: float | None
    memory_utilization_pct: float | None
    temperature_c: float | None
    status_message: str

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_device(requested_device: str = "auto") -> tuple[str, str]:
    """Resolve inference device ('cuda' or 'cpu') with safe CUDA verification.

    Returns (device, status_message).
    """
    req = (requested_device or "auto").lower()
    if req == "cpu":
        return "cpu", "CPU mode selected by configuration"

    try:
        import torch
    except ImportError:
        return "cpu", "PyTorch not installed; using CPU fallback"

    if not torch.cuda.is_available():
        if req == "cuda":
            logger.warning("CUDA requested but torch.cuda.is_available() is False; falling back to CPU.")
            return "cpu", "CUDA unavailable; fell back to CPU"
        return "cpu", "No CUDA GPU detected; using CPU"

    try:
        # Smoke test actual CUDA kernel/memory allocation to catch driver mismatch early
        probe = torch.zeros(1, device="cuda")
        del probe
        name = torch.cuda.get_device_name(0)
        return "cuda", f"CUDA active on {name}"
    except Exception as exc:
        logger.error("CUDA initialization failed (%s); falling back to CPU.", exc)
        return "cpu", f"CUDA init error ({exc}); fell back to CPU"


def _ensure_nvml() -> bool:
    """Initialize NVML once; return True if usable."""
    global _nvml_initialized, _nvml_failed
    if _nvml_initialized:
        return True
    if _nvml_failed:
        return False
    try:
        import pynvml

        pynvml.nvmlInit()
        _nvml_initialized = True
        return True
    except Exception as exc:
        logger.debug("NVML telemetry unavailable: %s", exc)
        _nvml_failed = True
        return False


def get_gpu_telemetry(active_device: str = "cuda") -> GPUStatus:
    """Collect live GPU utilization, VRAM usage, and temperature."""
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        cuda_ver = torch.version.cuda
        dev_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    except Exception:
        cuda_ok = False
        cuda_ver = None
        dev_name = "CPU"

    if not cuda_ok:
        return GPUStatus(
            gpu_available=False,
            active_device="cpu",
            device_name="CPU",
            cuda_version=None,
            gpu_utilization_pct=None,
            memory_used_mb=None,
            memory_total_mb=None,
            memory_utilization_pct=None,
            temperature_c=None,
            status_message="CPU Mode",
        )

    gpu_util = None
    mem_used_mb = None
    mem_total_mb = None
    mem_pct = None
    temp_c = None

    if _ensure_nvml():
        try:
            import pynvml

            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpu_util = float(util.gpu)
            mem_used_mb = round(mem_info.used / (1024 * 1024), 1)
            mem_total_mb = round(mem_info.total / (1024 * 1024), 1)
            mem_pct = round((mem_info.used / mem_info.total) * 100.0, 1) if mem_info.total else None
            try:
                temp_c = float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
            except Exception:
                temp_c = None
        except Exception as exc:
            logger.debug("NVML read failed: %s", exc)

    if mem_total_mb is None:
        try:
            import torch

            free_b, total_b = torch.cuda.mem_get_info(0)
            used_b = total_b - free_b
            mem_used_mb = round(used_b / (1024 * 1024), 1)
            mem_total_mb = round(total_b / (1024 * 1024), 1)
            mem_pct = round((used_b / total_b) * 100.0, 1) if total_b else None
        except Exception:
            pass

    return GPUStatus(
        gpu_available=True,
        active_device=active_device,
        device_name=dev_name,
        cuda_version=cuda_ver,
        gpu_utilization_pct=gpu_util,
        memory_used_mb=mem_used_mb,
        memory_total_mb=mem_total_mb,
        memory_utilization_pct=mem_pct,
        temperature_c=temp_c,
        status_message=f"CUDA ({dev_name})",
    )


def clear_cuda_cache() -> None:
    """Release cached CUDA memory safely."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
