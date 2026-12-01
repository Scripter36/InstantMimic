"""Device-property-derived CUDA launch and compilation heuristics.

All helpers derive architecture-aware parameters from live CUDA device
properties (SM count and L2 cache size) so kernels and
Inductor options scale cleanly across consumer and datacenter GPUs without
hardcoding a single workstation's limits. Every helper falls back safely on
CPU or mocked devices without initializing CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

_REFERENCE_L2_BYTES = 96 * 1024 * 1024
_DEFAULT_LARGE_BATCH_THRESHOLD = 8192
_MIN_LARGE_BATCH_THRESHOLD = 2048
_MAX_LARGE_BATCH_THRESHOLD = 16384

_TORCH_PROFILE_CACHE: dict[int, CudaDeviceProfile] = {}


@dataclass(frozen=True)
class CudaDeviceProfile:
    """Minimal hardware characteristics used for runtime kernel sizing."""

    sm_count: int
    l2_cache_bytes: int = 0
    shared_mem_per_sm_bytes: int = 0
    shared_mem_per_block_bytes: int = 49152
    major: int = 0
    minor: int = 0


def _resolve_cuda_ordinal(device: Any) -> int | None:
    if device is None or isinstance(device, (CudaDeviceProfile, bool)):
        return None
    if isinstance(device, int):
        return device if device >= 0 else None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        if device.index is not None:
            return int(device.index) if device.index >= 0 else None
        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
        return 0
    if isinstance(device, str):
        lower = device.strip().lower()
        if lower == "cuda":
            if torch.cuda.is_available():
                return int(torch.cuda.current_device())
            return 0
        if lower.startswith("cuda:"):
            try:
                ordinal = int(lower.split(":", 1)[1])
            except ValueError:
                return None
            return ordinal if ordinal >= 0 else None
        return None
    # Warp wp.Device-compatible duck typing without importing warp eagerly.
    is_cuda = getattr(device, "is_cuda", None)
    if is_cuda is True:
        ordinal = getattr(device, "ordinal", None)
        if isinstance(ordinal, int) and not isinstance(ordinal, bool) and ordinal >= 0:
            return ordinal
        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
        return 0
    return None


def _query_torch_cuda_profile(ordinal: int) -> CudaDeviceProfile | None:
    cached = _TORCH_PROFILE_CACHE.get(ordinal)
    if cached is not None:
        return cached
    if ordinal < 0 or not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(ordinal)
    except (AssertionError, RuntimeError, ValueError):
        return None
    sm_count = int(getattr(props, "multi_processor_count", 0) or 0)
    if sm_count <= 0:
        return None
    profile = CudaDeviceProfile(
        sm_count=sm_count,
        l2_cache_bytes=int(getattr(props, "L2_cache_size", 0) or 0),
        shared_mem_per_sm_bytes=int(
            getattr(props, "shared_memory_per_multiprocessor", 0) or 0
        ),
        shared_mem_per_block_bytes=int(
            getattr(props, "shared_memory_per_block", 49152) or 49152
        ),
        major=int(getattr(props, "major", 0) or 0),
        minor=int(getattr(props, "minor", 0) or 0),
    )
    _TORCH_PROFILE_CACHE[ordinal] = profile
    return profile


def _extract_direct_sm_count(device: Any) -> int:
    """Read ``sm_count`` directly from a profile or Warp device without CUDA init."""
    if isinstance(device, CudaDeviceProfile):
        return max(0, device.sm_count)
    if device is None or isinstance(device, (bool, int, str, torch.device)):
        return 0
    if getattr(device, "is_cuda", None) is False:
        return 0
    raw = getattr(device, "sm_count", 0)
    if isinstance(raw, bool):
        return 0
    return max(0, int(raw or 0))


def get_cuda_device_profile(device: Any) -> CudaDeviceProfile | None:
    """Return a cached :class:`CudaDeviceProfile` for ``device`` or ``None``."""
    if isinstance(device, CudaDeviceProfile):
        return device
    ordinal = _resolve_cuda_ordinal(device)
    if ordinal is not None:
        profile = _query_torch_cuda_profile(ordinal)
        if profile is not None:
            return profile
    sm_count = _extract_direct_sm_count(device)
    if sm_count > 0:
        return CudaDeviceProfile(sm_count=sm_count)
    return None


def should_force_template_epilogue_fusion(
    *,
    batch_size: int,
    device: Any,
    max_hidden_dim: int | None = None,
    elem_bytes: int = 2,
) -> bool:
    """Decide when minibatch activations exceed L2 enough to force epilogue fusion."""
    bs = int(batch_size)
    if bs <= 0:
        return False
    eb = max(1, int(elem_bytes))
    profile = get_cuda_device_profile(device)
    l2_bytes = profile.l2_cache_bytes if profile is not None else 0
    if l2_bytes <= 0:
        return bs >= _DEFAULT_LARGE_BATCH_THRESHOLD
    hidden = int(max_hidden_dim) if max_hidden_dim is not None else 0
    if hidden > 0:
        # Count both activation write and epilogue read/backward traffic (2x).
        epilogue_traffic_bytes = 2 * bs * hidden * eb
        return epilogue_traffic_bytes >= (l2_bytes // 4)
    if bs < _MIN_LARGE_BATCH_THRESHOLD:
        return False
    scaled = int(
        round(
            _DEFAULT_LARGE_BATCH_THRESHOLD
            * (l2_bytes / _REFERENCE_L2_BYTES)
            * (2.0 / eb)
        )
    )
    threshold = max(_MIN_LARGE_BATCH_THRESHOLD, min(_MAX_LARGE_BATCH_THRESHOLD, scaled))
    return bs >= threshold
