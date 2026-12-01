"""Float32 matmul precision scopes for learning networks.

Environment, physics, observation, reward and asset-construction code always
runs IEEE float32. CUDA TF32 is enabled only while a policy, value, critic,
world model or training update is executing, through
``network_matmul_precision``.

PyTorch 2.15 exposes two ways to select float32 matmul precision. The new
per-backend ``torch.backends.cuda.matmul.fp32_precision`` setter, when given
``"tf32"``, leaves the legacy state unset and makes
``torch.get_float32_matmul_precision()`` raise a mixed-API ``RuntimeError``.
Inductor reads that getter for its autotune cache keys, so this module uses the
legacy ``torch.set_float32_matmul_precision`` setter, which updates both states
consistently. cuDNN convolution and RNN precision use the new per-operator API.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from functools import wraps

import torch

logger = logging.getLogger(__name__)

IEEE_MATMUL_PRECISION = "highest"
NETWORK_MATMUL_PRECISION = "high"
_SM120 = (12, 0)
_PINNED_TORCH_VERSION = "2.15.0"
_TF32_MIN_GEMM_DIMENSION = 16
_TF32_CACHE_TAG = "instantmimic-sm120-tf32-mm16"


def configure_inductor_tf32(device: torch.device) -> None:
    """Install the repo's TF32 matmul heuristic on the supported CUDA device.

    The patch targets Inductor internals of the pinned PyTorch release on
    sm_120. Anywhere else compiled float32 matmuls keep Inductor's upstream
    TF32 choice; an unpinned PyTorch or missing internals log a warning.
    """
    if device.type != "cuda" or torch.version.cuda is None:
        return
    torch_version = torch.__version__.split("+", 1)[0]
    if torch_version != _PINNED_TORCH_VERSION:
        logger.warning(
            "Inductor TF32 matmul heuristic not installed: it targets PyTorch %s, "
            "found %s. Compiled float32 matmuls keep Inductor's upstream TF32 "
            "choice.",
            _PINNED_TORCH_VERSION,
            torch_version,
        )
        return
    if torch.cuda.get_device_capability(device) != _SM120:
        return

    try:
        import sympy
        from torch._inductor.heuristics.template.triton import MMTemplateConfigMixin
        from torch._inductor.virtualized import V
        from torch.compiler import config
    except ImportError as exc:
        logger.warning(
            "Inductor TF32 matmul heuristic not installed: %s. Compiled float32 "
            "matmuls keep Inductor's upstream TF32 choice.",
            exc,
        )
        return

    original = MMTemplateConfigMixin.get_extra_kwargs
    if getattr(original, "_instantmimic_sm120_tf32", False):
        return

    @wraps(original)
    def get_extra_kwargs(self, kernel_inputs, op_name):
        kwargs = original(self, kernel_inputs, op_name)
        if (
            kwargs.get("ALLOW_TF32") is not False
            or op_name not in {"mm", "addmm"}
            or kernel_inputs.device_type != "cuda"
            or kernel_inputs.dtype() != torch.float32
            or torch.backends.cuda.matmul.fp32_precision != "tf32"
            or torch.cuda.get_device_capability(kernel_inputs.device()) != _SM120
        ):
            return kwargs

        dimensions = kernel_inputs.mnk_symbolic()
        large_enough = sympy.And(
            *(sympy.Ge(dim, _TF32_MIN_GEMM_DIMENSION) for dim in dimensions)
        )
        if V.graph.sizevars.statically_known_true(large_enough):
            kwargs["ALLOW_TF32"] = True
        return kwargs

    # Compiled graphs can otherwise bypass this heuristic by reusing an
    # upstream graph from the existing disk cache.
    config.cache_key_tag = ":".join(
        filter(None, (config.cache_key_tag, _TF32_CACHE_TAG))
    )
    get_extra_kwargs._instantmimic_sm120_tf32 = True
    MMTemplateConfigMixin.get_extra_kwargs = get_extra_kwargs


def _explicit_cudnn_precision(precision: str, *, allow_tf32: bool) -> str:
    # torch 2.15 can leave a per-operator value at "none" while the legacy
    # process switch carries the effective setting. Make that state explicit
    # so the legacy and new getters stay consistent.
    if precision != "none":
        return precision
    return "tf32" if allow_tf32 else "ieee"


def _cudnn_state() -> tuple[str, str, bool]:
    conv = torch.backends.cudnn.conv.fp32_precision
    rnn = torch.backends.cudnn.rnn.fp32_precision
    try:
        allow_tf32 = bool(torch.backends.cudnn.allow_tf32)
    except RuntimeError:
        # A library may have left only the per-operator values set. The
        # explicit conv value still determines the effective setting.
        allow_tf32 = conv != "ieee"
    conv = _explicit_cudnn_precision(conv, allow_tf32=allow_tf32)
    rnn = _explicit_cudnn_precision(rnn, allow_tf32=allow_tf32)
    return conv, rnn, allow_tf32


def _set_cudnn_state(conv: str, rnn: str, allow_tf32: bool) -> None:
    # The legacy bool sets both operators to "none"; the explicit per-operator
    # values below then make the state readable through either API.
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.conv.fp32_precision = conv
    torch.backends.cudnn.rnn.fp32_precision = rnn


def configure_ieee_float32_precision() -> None:
    """Restore the process-wide IEEE float32 default.

    Environment and asset code must not inherit TF32 from a previous run or
    from a library that raised the process default.
    """
    torch.set_float32_matmul_precision(IEEE_MATMUL_PRECISION)
    _set_cudnn_state("ieee", "ieee", False)


@contextmanager
def network_matmul_precision() -> Iterator[None]:
    """Enable TF32 for network float32 matmuls and cuDNN convolutions.

    The previous process state is restored on every exit, including when the
    scoped body raises. Nested scopes preserve the outer network state.
    """
    previous_matmul = torch.get_float32_matmul_precision()
    previous_conv, previous_rnn, previous_allow = _cudnn_state()
    try:
        torch.set_float32_matmul_precision(NETWORK_MATMUL_PRECISION)
        _set_cudnn_state("tf32", "tf32", True)
        yield
    finally:
        try:
            torch.set_float32_matmul_precision(previous_matmul)
        finally:
            _set_cudnn_state(previous_conv, previous_rnn, previous_allow)


__all__ = [
    "IEEE_MATMUL_PRECISION",
    "NETWORK_MATMUL_PRECISION",
    "configure_inductor_tf32",
    "configure_ieee_float32_precision",
    "network_matmul_precision",
]
