"""Graph-compatible optimizers shared by the learning runtimes."""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch

_MUON_DEFAULT_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
_MUON_DEFAULT_EPS = 1.0e-7
_MUON_DEFAULT_NS_STEPS = 5
_SUPPORTED_OPTIMIZER_NAMES = ("adam", "adamw", "muon")
_COMPILED_MUON_NS_KERNELS: dict[tuple[bool, str], Any] = {}
_COMPILED_MUON_BUCKET_KERNELS: dict[tuple[bool, str], Any] = {}
_LOGGER = logging.getLogger(__name__)


def _is_muon_matrix_param(param: torch.nn.Parameter) -> bool:
    return bool(param.requires_grad and param.ndim == 2 and min(param.shape) > 1)


def _normalize_optimizer_params(
    params: Iterable[torch.nn.Parameter] | Iterable[tuple[str, torch.nn.Parameter]],
) -> list[tuple[str | None, torch.nn.Parameter]]:
    normalized: list[tuple[str | None, torch.nn.Parameter]] = []
    for item in params:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise TypeError(
                    "Named optimizer parameters must be (name, parameter) pairs."
                )
            name, param = item
            if not isinstance(name, str) or not isinstance(param, torch.nn.Parameter):
                raise TypeError(
                    "Named optimizer parameters must be (str, torch.nn.Parameter) pairs."
                )
            normalized.append((name, param))
            continue
        if not isinstance(item, torch.nn.Parameter):
            raise TypeError(
                "Optimizer parameters must be torch.nn.Parameter instances or "
                "(name, parameter) pairs."
            )
        normalized.append((None, item))
    return normalized


def _trunk_module_index(name: str) -> int | None:
    parts = name.split(".")
    if not parts or parts[-1] != "weight":
        return None
    for index, part in enumerate(parts[:-1]):
        is_trunk = part == "trunk" or part.endswith("_trunk")
        if is_trunk and index + 1 < len(parts) - 1:
            module_index = parts[index + 1]
            if module_index.isdigit():
                return int(module_index)
    return None


def _is_residual_block_weight(name: str) -> bool:
    # Residual backbones (e.g. FlashSAC) name hidden matrices
    # ``...blocks.<index>.<layer>...weight``; their embedding and heads live
    # outside ``blocks``.
    parts = name.split(".")
    if not parts or parts[-1] != "weight":
        return False
    return any(
        part == "blocks" and parts[index + 1].isdigit()
        for index, part in enumerate(parts[:-2])
    )


def _is_muon_hidden_layer_param(
    name: str | None,
    param: torch.nn.Parameter,
) -> bool:
    if not _is_muon_matrix_param(param):
        return False
    if name is None:
        return True
    parts = name.split(".")
    if len(parts) >= 2 and parts[-2].endswith("head"):
        return False
    if _is_residual_block_weight(name):
        return True
    trunk_index = _trunk_module_index(name)
    return trunk_index is not None and trunk_index > 0


def resolve_optimizer_name(optimizer_name: str | None) -> str:
    key = "adam" if optimizer_name is None else str(optimizer_name).strip().lower()
    if key in _SUPPORTED_OPTIMIZER_NAMES:
        return key
    supported = ", ".join(name.upper() for name in _SUPPORTED_OPTIMIZER_NAMES)
    raise ValueError(
        f"Unsupported optimizer: {optimizer_name}. Use one of: {supported}."
    )


def validate_graph_optimizer_constraints(
    optimizer_name: str,
    optimizer_kwargs: Mapping[str, Any],
    *,
    use_update_graph: bool,
) -> None:
    if not use_update_graph:
        return

    if optimizer_name == "muon":
        if optimizer_kwargs.get("adamw_foreach") is True:
            raise ValueError(
                "runtime.update_cuda_graph=true does not support "
                "optimizer_kwargs.adamw_foreach=true."
            )
        return

    if optimizer_kwargs.get("foreach") is True:
        raise ValueError(
            "runtime.update_cuda_graph=true does not support optimizer foreach mode."
        )


def _weight_decay_groups(
    params: list[torch.nn.Parameter],
    weight_decay: float,
    *,
    decay_vector_parameters: bool,
) -> list[torch.nn.Parameter] | list[dict[str, Any]]:
    if decay_vector_parameters:
        return params
    # Decay only matrix weights; biases, norm gains, and log-std vectors keep
    # their scale.
    decay = [param for param in params if param.ndim >= 2]
    no_decay = [param for param in params if param.ndim < 2]
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def build_optimizer(
    *,
    params: Iterable[torch.nn.Parameter] | Iterable[tuple[str, torch.nn.Parameter]],
    optimizer_name: str,
    learning_rate: float,
    optimizer_kwargs: Mapping[str, Any] | None,
    capturable: bool,
    device: torch.device | str,
    decay_vector_parameters: bool = True,
    compile_mode: str = "max-autotune-no-cudagraphs",
) -> torch.optim.Optimizer | HybridMuonAdamW:
    """Build the configured optimizer.

    Muon parameter selection uses parameter names, so pass
    ``named_parameters()`` pairs. ``decay_vector_parameters=False`` exempts
    parameters with fewer than two dimensions from weight decay. ``compile_mode``
    selects the Muon helper compilation mode and should match the update runtime.
    """
    resolved_name = resolve_optimizer_name(optimizer_name)
    local_kwargs = dict(optimizer_kwargs or {})
    named_parameter_list = _normalize_optimizer_params(params)
    parameter_list = [param for _, param in named_parameter_list]

    if resolved_name in {"adam", "adamw"}:
        optimizer_lr: float | torch.Tensor = learning_rate
        if capturable:
            optimizer_lr = torch.tensor(
                learning_rate, device=device, dtype=torch.float32
            )

        kwargs: dict[str, Any] = {
            "lr": optimizer_lr,
            "betas": tuple(local_kwargs.pop("betas", (0.9, 0.999))),
            "eps": float(local_kwargs.pop("eps", 1.0e-8)),
            "weight_decay": float(
                local_kwargs.pop(
                    "weight_decay", 0.0 if resolved_name == "adam" else 0.01
                )
            ),
            "amsgrad": bool(local_kwargs.pop("amsgrad", False)),
            "capturable": capturable,
        }
        if "maximize" in local_kwargs:
            kwargs["maximize"] = bool(local_kwargs.pop("maximize"))
        if "differentiable" in local_kwargs:
            kwargs["differentiable"] = bool(local_kwargs.pop("differentiable"))
        if resolved_name == "adam" and "decoupled_weight_decay" in local_kwargs:
            kwargs["decoupled_weight_decay"] = bool(
                local_kwargs.pop("decoupled_weight_decay")
            )
        if "foreach" in local_kwargs:
            kwargs["foreach"] = local_kwargs.pop("foreach")
        if "fused" in local_kwargs:
            kwargs["fused"] = local_kwargs.pop("fused")
        if local_kwargs:
            raise ValueError(
                f"Unsupported optimizer_kwargs for {resolved_name.upper()}: "
                f"{sorted(local_kwargs.keys())}"
            )
        optimizer_cls = (
            torch.optim.AdamW if resolved_name == "adamw" else torch.optim.Adam
        )
        return optimizer_cls(
            _weight_decay_groups(
                parameter_list,
                kwargs["weight_decay"],
                decay_vector_parameters=decay_vector_parameters,
            ),
            **kwargs,
        )

    return _build_muon_optimizer(
        named_params=named_parameter_list,
        learning_rate=learning_rate,
        optimizer_kwargs=local_kwargs,
        capturable=capturable,
        device=device,
        decay_vector_parameters=decay_vector_parameters,
        compile_mode=compile_mode,
    )


def _build_muon_optimizer(
    *,
    named_params: list[tuple[str | None, torch.nn.Parameter]],
    learning_rate: float,
    optimizer_kwargs: dict[str, Any],
    capturable: bool,
    device: torch.device | str,
    decay_vector_parameters: bool = True,
    compile_mode: str = "max-autotune-no-cudagraphs",
) -> HybridMuonAdamW:
    muon_params = [
        param
        for name, param in named_params
        if _is_muon_hidden_layer_param(name, param)
    ]
    adamw_params = [
        param
        for name, param in named_params
        if param.requires_grad and not _is_muon_hidden_layer_param(name, param)
    ]
    if not muon_params and any(
        _is_muon_matrix_param(param) for _, param in named_params
    ):
        _LOGGER.warning(
            "Muon found no hidden matrix parameters; every parameter uses the "
            "AdamW companion."
        )

    optimizer_lr: float | torch.Tensor = learning_rate
    if capturable:
        optimizer_lr = torch.tensor(learning_rate, device=device, dtype=torch.float32)

    muon_kwargs: dict[str, Any] = {
        "lr": optimizer_lr,
        "weight_decay": float(optimizer_kwargs.pop("weight_decay", 0.1)),
        "momentum": float(optimizer_kwargs.pop("momentum", 0.95)),
        "nesterov": bool(optimizer_kwargs.pop("nesterov", True)),
        "ns_coefficients": tuple(
            optimizer_kwargs.pop("ns_coefficients", _MUON_DEFAULT_NS_COEFFICIENTS)
        ),
        "eps": float(optimizer_kwargs.pop("eps", _MUON_DEFAULT_EPS)),
        "ns_steps": int(optimizer_kwargs.pop("ns_steps", _MUON_DEFAULT_NS_STEPS)),
        "adjust_lr_fn": optimizer_kwargs.pop("adjust_lr_fn", None),
        "compile_ns": bool(optimizer_kwargs.pop("compile_ns", True)),
        "compile_mode": compile_mode,
        "batched_updates": bool(optimizer_kwargs.pop("batched_updates", True)),
    }
    adamw_kwargs: dict[str, Any] = {
        "lr": optimizer_lr.clone() if torch.is_tensor(optimizer_lr) else optimizer_lr,
        "betas": tuple(optimizer_kwargs.pop("adamw_betas", (0.9, 0.999))),
        "eps": float(optimizer_kwargs.pop("adamw_eps", 1.0e-8)),
        "weight_decay": float(
            optimizer_kwargs.pop("adamw_weight_decay", muon_kwargs["weight_decay"])
        ),
        "amsgrad": bool(optimizer_kwargs.pop("adamw_amsgrad", False)),
        "capturable": capturable,
    }
    if "adamw_maximize" in optimizer_kwargs:
        adamw_kwargs["maximize"] = bool(optimizer_kwargs.pop("adamw_maximize"))
    if "adamw_differentiable" in optimizer_kwargs:
        adamw_kwargs["differentiable"] = bool(
            optimizer_kwargs.pop("adamw_differentiable")
        )
    if "adamw_foreach" in optimizer_kwargs:
        adamw_kwargs["foreach"] = optimizer_kwargs.pop("adamw_foreach")
    if "adamw_fused" in optimizer_kwargs:
        adamw_kwargs["fused"] = optimizer_kwargs.pop("adamw_fused")
    elif (
        device is not None
        and torch.device(device).type == "cuda"
        and not adamw_kwargs.get("differentiable", False)
        and not adamw_kwargs.get("foreach", False)
        and len(adamw_params) >= 24
    ):
        # For large parameter-count models (e.g. VAE with >=24 AdamW vector/head
        # tensors), PyTorch's native multi-tensor fused AdamW launches a single
        # kernel per group instead of dozens of per-tensor Triton micro-kernels.
        adamw_kwargs["fused"] = True
    if optimizer_kwargs:
        raise ValueError(
            f"Unsupported optimizer_kwargs for MUON: {sorted(optimizer_kwargs.keys())}"
        )

    return HybridMuonAdamW(
        muon_params=muon_params,
        adamw_params=_weight_decay_groups(
            adamw_params,
            adamw_kwargs["weight_decay"],
            decay_vector_parameters=decay_vector_parameters,
        ),
        muon_kwargs=muon_kwargs,
        adamw_kwargs=adamw_kwargs,
    )


def _scalar_learning_rate(value: float | torch.Tensor) -> float | torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        return value.squeeze()
    return value


def _adjust_muon_lr(
    lr: float | torch.Tensor,
    adjust_lr_fn: str | None,
    param_shape: torch.Size,
) -> float | torch.Tensor:
    rows, cols = param_shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        scale = math.sqrt(max(1.0, rows / cols))
    elif adjust_lr_fn == "match_rms_adamw":
        scale = 0.2 * math.sqrt(max(rows, cols))
    else:
        raise ValueError(
            "adjust_lr_fn must be one of: None, 'original', 'match_rms_adamw'."
        )
    return lr * scale


def _muon_zero_power_via_newton_schulz(
    grad: torch.Tensor,
    *,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    if grad.ndim != 2:
        raise ValueError("Muon only supports 2D parameter gradients.")
    if ns_steps >= 100:
        raise ValueError("ns_steps must be less than 100 for Muon.")
    if len(ns_coefficients) != 3:
        raise ValueError("ns_coefficients must contain exactly 3 values.")

    a, b, c = ns_coefficients
    ortho_grad = grad.bfloat16()
    if grad.shape[0] > grad.shape[1]:
        ortho_grad = ortho_grad.T
    ortho_grad = ortho_grad / ortho_grad.norm().clamp(min=eps)
    for _ in range(ns_steps):
        gram = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)
    if grad.shape[0] > grad.shape[1]:
        ortho_grad = ortho_grad.T
    return ortho_grad


def _muon_zero_power_via_newton_schulz_batched(
    grads: torch.Tensor,
    *,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    if grads.ndim != 3:
        raise ValueError("Batched Muon only supports 3D gradient tensors.")
    if ns_steps >= 100:
        raise ValueError("ns_steps must be less than 100 for Muon.")
    if len(ns_coefficients) != 3:
        raise ValueError("ns_coefficients must contain exactly 3 values.")

    a, b, c = ns_coefficients
    ortho_grads = grads.bfloat16()
    transposed = False
    if grads.shape[1] > grads.shape[2]:
        ortho_grads = ortho_grads.transpose(1, 2)
        transposed = True
    norms = torch.linalg.vector_norm(ortho_grads.float(), dim=(1, 2), keepdim=True).to(
        dtype=ortho_grads.dtype
    )
    ortho_grads = ortho_grads / norms.clamp(min=eps)
    for _ in range(ns_steps):
        gram = torch.bmm(ortho_grads, ortho_grads.transpose(1, 2))
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        ortho_grads = torch.baddbmm(ortho_grads, gram_update, ortho_grads, beta=a)
    if transposed:
        ortho_grads = ortho_grads.transpose(1, 2)
    return ortho_grads


def _resolve_muon_ns_kernel(
    *,
    batched: bool,
    compile_ns: bool,
    device_type: str,
    compile_mode: str,
):
    # The enclosing compiler can inline these tensor operations with the rest
    # of the update. A separate compiled wrapper adds no benefit in that path.
    if (
        torch.compiler.is_compiling()
        or not compile_ns
        or device_type != "cuda"
        or not hasattr(torch, "compile")
    ):
        return (
            _muon_zero_power_via_newton_schulz_batched
            if batched
            else _muon_zero_power_via_newton_schulz
        )

    key = (batched, compile_mode)
    if key not in _COMPILED_MUON_NS_KERNELS:
        _COMPILED_MUON_NS_KERNELS[key] = torch.compile(
            _muon_zero_power_via_newton_schulz_batched
            if batched
            else _muon_zero_power_via_newton_schulz,
            mode=compile_mode,
            dynamic=False,
        )
    return _COMPILED_MUON_NS_KERNELS[key]


@torch.no_grad()
def _muon_single_bucket_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    lr: float | torch.Tensor,
    found_inf: torch.Tensor | None,
    *,
    momentum: float,
    nesterov: bool,
    weight_decay: float,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
) -> None:
    adjusted_lr = _adjust_muon_lr(lr, adjust_lr_fn, param.shape)
    decay = 1.0 - lr * weight_decay
    if found_inf is None:
        momentum_buffer.lerp_(grad, 1.0 - momentum)
        next_momentum = momentum_buffer
    else:
        next_momentum = momentum_buffer.lerp(grad, 1.0 - momentum)
    update = grad.lerp(next_momentum, momentum) if nesterov else next_momentum
    update = _muon_zero_power_via_newton_schulz(
        update,
        ns_coefficients=ns_coefficients,
        ns_steps=ns_steps,
        eps=eps,
    )
    if found_inf is None:
        param.mul_(decay)
        param.add_(update * (-adjusted_lr))
    else:
        skip = found_inf.bool()
        momentum_buffer.copy_(torch.where(skip, momentum_buffer, next_momentum))
        candidate = param * decay
        candidate.add_(update * (-adjusted_lr))
        param.copy_(torch.where(skip, param, candidate))


@torch.no_grad()
def _muon_batched_bucket_step(
    params: tuple[torch.Tensor, ...],
    grads: tuple[torch.Tensor, ...],
    momentum_buffers: tuple[torch.Tensor, ...],
    lr: float | torch.Tensor,
    found_inf: torch.Tensor | None,
    *,
    momentum: float,
    nesterov: bool,
    weight_decay: float,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
) -> None:
    adjusted_lr = _adjust_muon_lr(lr, adjust_lr_fn, params[0].shape)
    decay = 1.0 - lr * weight_decay
    grad_stack = torch.stack(grads, dim=0)
    mb_stack = torch.stack(momentum_buffers, dim=0)
    mb_stack.lerp_(grad_stack, 1.0 - momentum)
    updates = grad_stack.lerp(mb_stack, momentum) if nesterov else mb_stack
    updates = _muon_zero_power_via_newton_schulz_batched(
        updates,
        ns_coefficients=ns_coefficients,
        ns_steps=ns_steps,
        eps=eps,
    )
    for idx, (param, momentum_buffer) in enumerate(
        zip(params, momentum_buffers, strict=True)
    ):
        if found_inf is None:
            momentum_buffer.copy_(mb_stack[idx])
            param.mul_(decay)
            param.add_(updates[idx] * (-adjusted_lr))
        else:
            skip = found_inf.bool()
            momentum_buffer.copy_(torch.where(skip, momentum_buffer, mb_stack[idx]))
            candidate = param * decay
            candidate.add_(updates[idx] * (-adjusted_lr))
            param.copy_(torch.where(skip, param, candidate))


def _resolve_muon_bucket_step_kernel(
    *,
    batched: bool,
    compile_ns: bool,
    device_type: str,
    compile_mode: str,
):
    raw_fn = _muon_batched_bucket_step if batched else _muon_single_bucket_step
    if (
        torch.compiler.is_compiling()
        or not compile_ns
        or device_type != "cuda"
        or not hasattr(torch, "compile")
    ):
        return raw_fn

    key = (batched, compile_mode)
    if key not in _COMPILED_MUON_BUCKET_KERNELS:
        # Unwrap @torch.no_grad() before torch.compile so each bucket kernel
        # owns its own Dynamo code object instead of sharing wrap_inline.inner
        # (global cache_size_limit=8) with other @torch.no_grad() compiled methods.
        wrapped = getattr(raw_fn, "__wrapped__", None)
        code = getattr(raw_fn, "__code__", None)
        if (
            wrapped is not None
            and code is not None
            and code.co_name == "no_grad"
            and code.co_filename.endswith("_contextlib.py")
        ):
            compiled = torch.compile(
                wrapped,
                mode=compile_mode,
                dynamic=False,
            )
            _COMPILED_MUON_BUCKET_KERNELS[key] = (
                torch.no_grad()(compiled) if callable(compiled) else compiled
            )
        else:
            _COMPILED_MUON_BUCKET_KERNELS[key] = torch.compile(
                raw_fn,
                mode=compile_mode,
                dynamic=False,
            )
    return _COMPILED_MUON_BUCKET_KERNELS[key]


def parallel_muon_branch_count(
    optimizer: torch.optim.Optimizer | HybridMuonAdamW | None,
) -> int:
    """Count independent Muon shape buckets plus any AdamW companion branch."""
    if isinstance(optimizer, HybridMuonAdamW):
        muon_opt = optimizer.muon_optimizer
        adamw_opt = optimizer.adamw_optimizer
    elif isinstance(optimizer, CapturableMuon):
        muon_opt = optimizer
        adamw_opt = None
    else:
        return 0

    if muon_opt is None:
        return 0

    devices: set[torch.device] = set()
    branches = 0
    for group in muon_opt.param_groups:
        batched_updates = bool(group.get("batched_updates", True))
        trainable = [param for param in group["params"] if param.requires_grad]
        devices.update(param.device for param in trainable)
        if batched_updates:
            branches += len({param.shape for param in trainable})
        else:
            branches += len(trainable)

    if adamw_opt is not None:
        adamw_trainable = [
            param
            for group in adamw_opt.param_groups
            for param in group["params"]
            if param.requires_grad
        ]
        if adamw_trainable:
            devices.update(param.device for param in adamw_trainable)
            branches += 1

    if len(devices) != 1:
        return 0
    return branches


class CapturableMuon(torch.optim.Optimizer):
    """Graph-safe Muon implementation for 2D parameters."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float | torch.Tensor = 1.0e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = _MUON_DEFAULT_NS_COEFFICIENTS,
        eps: float = _MUON_DEFAULT_EPS,
        ns_steps: int = _MUON_DEFAULT_NS_STEPS,
        adjust_lr_fn: str | None = None,
        compile_ns: bool = True,
        batched_updates: bool = True,
        compile_mode: str = "max-autotune-no-cudagraphs",
    ) -> None:
        # Execution policy belongs to this run, not the checkpoint's parameter
        # groups. Restoring optimizer state must retain the current mode.
        self._compile_mode = str(compile_mode)
        lr = _scalar_learning_rate(lr)
        if isinstance(lr, torch.Tensor) and lr.dim() != 0:
            raise ValueError("Tensor lr must be 0-dimensional after squeezing")
        if isinstance(lr, torch.Tensor):
            if bool((lr < 0).item()):
                raise ValueError("Learning rate should be >= 0")
        elif lr < 0.0:
            raise ValueError("Learning rate should be >= 0")
        if momentum < 0.0:
            raise ValueError("momentum should be >= 0")
        if weight_decay < 0.0:
            raise ValueError("weight_decay should be >= 0")
        if adjust_lr_fn not in {None, "original", "match_rms_adamw"}:
            raise ValueError(
                "adjust_lr_fn must be one of: None, 'original', 'match_rms_adamw'."
            )

        defaults = {
            "lr": lr,
            "weight_decay": float(weight_decay),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_coefficients": tuple(ns_coefficients),
            "eps": float(eps),
            "ns_steps": int(ns_steps),
            "adjust_lr_fn": adjust_lr_fn,
            "compile_ns": bool(compile_ns),
            "batched_updates": bool(batched_updates),
        }
        super().__init__(params, defaults)

        for group in self.param_groups:
            for param in group["params"]:
                if param.ndim != 2:
                    raise ValueError(
                        "Muon only supports 2D parameters, but received "
                        f"shape {tuple(param.shape)}."
                    )

    @torch.no_grad()
    def step(self, closure=None, *, found_inf: torch.Tensor | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = _scalar_learning_rate(group["lr"])
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_coefficients = group["ns_coefficients"]
            eps = group["eps"]
            ns_steps = group["ns_steps"]
            adjust_lr_fn = group["adjust_lr_fn"]
            compile_ns = bool(group["compile_ns"])
            batched_updates = bool(group["batched_updates"])
            decay = 1.0 - lr * weight_decay
            entries_by_shape: dict[
                torch.Size,
                list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor]],
            ] = {}
            device_type = ""

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients.")
                if torch.is_complex(param):
                    raise RuntimeError("Muon does not support complex parameters.")

                state = self.state[param]
                momentum_buffer = state.get("momentum_buffer")
                if momentum_buffer is None:
                    momentum_buffer = torch.zeros_like(
                        grad, memory_format=torch.preserve_format
                    )
                    state["momentum_buffer"] = momentum_buffer
                if not device_type:
                    device_type = param.device.type
                entries_by_shape.setdefault(param.shape, []).append(
                    (param, grad, momentum_buffer)
                )

            if not entries_by_shape:
                continue

            single_ns_kernel = _resolve_muon_ns_kernel(
                batched=False,
                compile_ns=compile_ns,
                device_type=device_type,
                compile_mode=self._compile_mode,
            )
            batched_ns_kernel = _resolve_muon_ns_kernel(
                batched=True,
                compile_ns=compile_ns,
                device_type=device_type,
                compile_mode=self._compile_mode,
            )

            for shape, entries in entries_by_shape.items():
                adjusted_lr = _adjust_muon_lr(lr, adjust_lr_fn, shape)

                # Batch repeated MLP weight shapes to reduce launch overhead.
                if batched_updates and len(entries) > 1:
                    grads = torch.stack([grad for _, grad, _ in entries], dim=0)
                    momentum_buffers = torch.stack(
                        [buffer for _, _, buffer in entries], dim=0
                    )
                    momentum_buffers.lerp_(grads, 1.0 - momentum)
                    updates = (
                        grads.lerp(momentum_buffers, momentum)
                        if nesterov
                        else momentum_buffers
                    )
                    updates = batched_ns_kernel(
                        updates,
                        ns_coefficients=ns_coefficients,
                        ns_steps=ns_steps,
                        eps=eps,
                    )
                    for index, (param, _, momentum_buffer) in enumerate(entries):
                        if found_inf is None:
                            momentum_buffer.copy_(momentum_buffers[index])
                            param.mul_(decay)
                            param.add_(updates[index] * (-adjusted_lr))
                        else:
                            skip = found_inf.bool()
                            momentum_buffer.copy_(
                                torch.where(
                                    skip, momentum_buffer, momentum_buffers[index]
                                )
                            )
                            candidate = param * decay
                            candidate.add_(updates[index] * (-adjusted_lr))
                            param.copy_(torch.where(skip, param, candidate))
                    continue

                for param, grad, momentum_buffer in entries:
                    if found_inf is None:
                        momentum_buffer.lerp_(grad, 1.0 - momentum)
                        next_momentum = momentum_buffer
                    else:
                        next_momentum = momentum_buffer.lerp(grad, 1.0 - momentum)
                    update = (
                        grad.lerp(next_momentum, momentum)
                        if nesterov
                        else next_momentum
                    )
                    update = single_ns_kernel(
                        update,
                        ns_coefficients=ns_coefficients,
                        ns_steps=ns_steps,
                        eps=eps,
                    )
                    if found_inf is None:
                        param.mul_(decay)
                        param.add_(update * (-adjusted_lr))
                    else:
                        skip = found_inf.bool()
                        momentum_buffer.copy_(
                            torch.where(skip, momentum_buffer, next_momentum)
                        )
                        candidate = param * decay
                        candidate.add_(update * (-adjusted_lr))
                        param.copy_(torch.where(skip, param, candidate))

        return loss

    @torch.no_grad()
    def warmup_ns_kernels(self) -> None:
        """Compile Muon Newton-Schulz helpers without mutating parameters."""

        for group in self.param_groups:
            compile_ns = bool(group["compile_ns"])
            if not compile_ns:
                continue
            params = [
                param
                for param in group["params"]
                if param.requires_grad and param.device.type == "cuda"
            ]
            if not params:
                continue

            ns_coefficients = group["ns_coefficients"]
            eps = group["eps"]
            ns_steps = group["ns_steps"]
            batched_updates = bool(group["batched_updates"])
            single_ns_kernel = _resolve_muon_ns_kernel(
                batched=False,
                compile_ns=True,
                device_type="cuda",
                compile_mode=self._compile_mode,
            )
            batched_ns_kernel = _resolve_muon_ns_kernel(
                batched=True,
                compile_ns=True,
                device_type="cuda",
                compile_mode=self._compile_mode,
            )
            params_by_shape: dict[
                torch.Size,
                list[torch.nn.Parameter],
            ] = {}
            for param in params:
                params_by_shape.setdefault(param.shape, []).append(param)

            for shape, shape_params in params_by_shape.items():
                sample = shape_params[0]
                if batched_updates and len(shape_params) > 1:
                    dummy = torch.zeros(
                        (len(shape_params), *shape),
                        device=sample.device,
                        dtype=sample.dtype,
                    )
                    batched_ns_kernel(
                        dummy,
                        ns_coefficients=ns_coefficients,
                        ns_steps=ns_steps,
                        eps=eps,
                    )
                    continue

                dummy = torch.zeros(
                    shape,
                    device=sample.device,
                    dtype=sample.dtype,
                )
                single_ns_kernel(
                    dummy,
                    ns_coefficients=ns_coefficients,
                    ns_steps=ns_steps,
                    eps=eps,
                )


class HybridMuonAdamW:
    """Use Muon on hidden 2D parameters and AdamW on everything else."""

    def __init__(
        self,
        *,
        muon_params: list[torch.nn.Parameter],
        adamw_params: list[torch.nn.Parameter] | list[dict[str, Any]],
        muon_kwargs: Mapping[str, Any],
        adamw_kwargs: Mapping[str, Any],
    ) -> None:
        self._muon_optimizer = (
            CapturableMuon(muon_params, **dict(muon_kwargs)) if muon_params else None
        )
        self._adamw_optimizer = (
            torch.optim.AdamW(adamw_params, **dict(adamw_kwargs))
            if adamw_params
            else None
        )
        if self._muon_optimizer is None and self._adamw_optimizer is None:
            raise ValueError("HybridMuonAdamW received no trainable parameters.")

        self.defaults: dict[str, Any] = {}
        self._refresh_param_groups()

    @property
    def muon_optimizer(self) -> CapturableMuon | None:
        return self._muon_optimizer

    @property
    def adamw_optimizer(self) -> torch.optim.AdamW | None:
        return self._adamw_optimizer

    @property
    def state(self):
        merged: dict[torch.nn.Parameter, dict[str, Any]] = {}
        if self._muon_optimizer is not None:
            merged.update(self._muon_optimizer.state)
        if self._adamw_optimizer is not None:
            merged.update(self._adamw_optimizer.state)
        return merged

    def _optimizers(self) -> list[torch.optim.Optimizer]:
        return [
            optimizer
            for optimizer in (self._muon_optimizer, self._adamw_optimizer)
            if optimizer is not None
        ]

    def _refresh_param_groups(self) -> None:
        self.param_groups = []
        for optimizer in self._optimizers():
            self.param_groups.extend(optimizer.param_groups)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self._optimizers():
            optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None, *, found_inf: torch.Tensor | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._muon_optimizer is not None:
            self._muon_optimizer.step(found_inf=found_inf)
        if self._adamw_optimizer is not None:
            if found_inf is None:
                self._adamw_optimizer.step()
            else:
                optimizer_step_if_finite(self._adamw_optimizer, found_inf)
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "hybrid_muon_adamw",
            "muon": (
                self._muon_optimizer.state_dict()
                if self._muon_optimizer is not None
                else None
            ),
            "adamw": (
                self._adamw_optimizer.state_dict()
                if self._adamw_optimizer is not None
                else None
            ),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        payload_type = state_dict.get("type")
        if payload_type not in {None, "hybrid_muon_adamw"}:
            raise ValueError(f"Unsupported optimizer state payload: {payload_type}")

        muon_state = state_dict.get("muon")
        adamw_state = state_dict.get("adamw")

        if self._muon_optimizer is not None and muon_state is None:
            raise ValueError("Missing Muon state for HybridMuonAdamW.")
        if self._muon_optimizer is None and muon_state is not None:
            raise ValueError("Received unexpected Muon state for HybridMuonAdamW.")
        if self._adamw_optimizer is not None and adamw_state is None:
            raise ValueError("Missing AdamW state for HybridMuonAdamW.")
        if self._adamw_optimizer is None and adamw_state is not None:
            raise ValueError("Received unexpected AdamW state for HybridMuonAdamW.")

        previous_state = copy.deepcopy(self.state_dict())
        try:
            self._load_optimizer_states(
                muon_state=muon_state,
                adamw_state=adamw_state,
            )
        except Exception:
            try:
                self._load_optimizer_states(
                    muon_state=previous_state["muon"],
                    adamw_state=previous_state["adamw"],
                )
            except Exception as rollback_exc:
                raise RuntimeError(
                    "Hybrid Muon/AdamW optimizer load failed and rollback also failed."
                ) from rollback_exc
            self._refresh_param_groups()
            raise

        self._refresh_param_groups()

    def _load_optimizer_states(
        self,
        *,
        muon_state: Mapping[str, Any] | None,
        adamw_state: Mapping[str, Any] | None,
    ) -> None:
        if self._muon_optimizer is not None:
            if muon_state is None:
                raise RuntimeError("Muon optimizer state is unavailable while loading.")
            self._muon_optimizer.load_state_dict(muon_state)
        if self._adamw_optimizer is not None:
            if adamw_state is None:
                raise RuntimeError(
                    "AdamW optimizer state is unavailable while loading."
                )
            live_flags = [
                (
                    bool(group.get("fused", False)),
                    bool(group.get("capturable", False)),
                    all(p.device.type == "cuda" for p in group["params"]),
                )
                for group in self._adamw_optimizer.param_groups
            ]
            prepared_adamw_state: Mapping[str, Any] = adamw_state
            raw_groups = adamw_state.get("param_groups")
            if isinstance(raw_groups, list) and len(raw_groups) == len(live_flags):
                adjusted_groups = []
                for group, (want_fused, want_capturable, all_cuda) in zip(
                    raw_groups, live_flags, strict=True
                ):
                    if isinstance(group, Mapping):
                        group_copy = dict(group)
                        if all_cuda and not group_copy.get("differentiable", False):
                            if want_capturable:
                                group_copy["capturable"] = True
                            if want_fused and not group_copy.get("foreach", False):
                                group_copy["fused"] = True
                        adjusted_groups.append(group_copy)
                    else:
                        adjusted_groups.append(group)
                prepared_adamw_state = dict(adamw_state)
                prepared_adamw_state["param_groups"] = adjusted_groups
            self._adamw_optimizer.load_state_dict(prepared_adamw_state)


@torch.no_grad()
def prepare_optimizer_state(
    optimizer: torch.optim.Optimizer | HybridMuonAdamW,
    *,
    capturable: bool,
) -> None:
    """Materialize missing state and restore capture metadata without resetting it."""
    if isinstance(optimizer, HybridMuonAdamW):
        for child in (optimizer.muon_optimizer, optimizer.adamw_optimizer):
            if child is not None:
                prepare_optimizer_state(child, capturable=capturable)
        return
    if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW, CapturableMuon)):
        raise ValueError("Optimizer state preparation requires Adam, AdamW, or Muon")
    for group in optimizer.param_groups:
        if group.get("differentiable", False):
            raise ValueError(
                "Optimizer state preparation does not support differentiable optimizers"
            )
        for param in group["params"]:
            state = optimizer.state[param]
            if capturable:
                # Checkpoints carry their source runtime's group flags, LR type
                # and step storage. The active graph requires device tensors.
                group["lr"] = torch.as_tensor(
                    group["lr"], dtype=torch.float32, device=param.device
                )
                if not isinstance(optimizer, CapturableMuon):
                    group["capturable"] = True
                    # Graph optimizer validation excludes foreach; the source
                    # checkpoint may have selected it for eager execution.
                    group["foreach"] = False
                    if "step" in state:
                        state["step"] = state["step"].to(param.device)
            if isinstance(optimizer, CapturableMuon):
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                continue
            if "step" not in state:
                device = (
                    param.device
                    if group.get("capturable") or group.get("fused")
                    else "cpu"
                )
                state["step"] = torch.zeros((), dtype=torch.float32, device=device)
            for key in ("exp_avg", "exp_avg_sq"):
                if key not in state:
                    state[key] = torch.zeros_like(param)
            if group["amsgrad"] and "max_exp_avg_sq" not in state:
                state["max_exp_avg_sq"] = torch.zeros_like(param)


@torch.no_grad()
def optimizer_step_if_finite(
    optimizer: torch.optim.Optimizer | HybridMuonAdamW,
    found_inf: torch.Tensor,
    *,
    fused: bool | None = True,
) -> None:
    """Skip all optimizer writes using a device flag, without rollback copies.

    Adam/AdamW use PyTorch's fused AMP-aware kernel (including its step-counter
    correction); Muon masks momentum and parameter writes. This execution path
    selects fused Adam by default for FP16 compatibility; fused=None preserves
    the configured fused/single-tensor choice for unscaled PPO. Optimizer state
    is prepared before compilation/capture. No CUDA scalar is read by Python.
    """
    if isinstance(optimizer, HybridMuonAdamW):
        for child in (optimizer.muon_optimizer, optimizer.adamw_optimizer):
            if child is not None:
                optimizer_step_if_finite(child, found_inf, fused=fused)
        return
    if isinstance(optimizer, CapturableMuon):
        optimizer.step(found_inf=found_inf)
        return
    if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        raise ValueError("Overflow-aware stepping requires Adam, AdamW, or Muon")
    # The PyTorch functional implementation forwards found_inf to the native
    # fused kernel and cancels counter increments on an overflow. Calling it
    # directly avoids retaining temporary AMP attributes on a live optimizer.
    from torch.optim import _functional

    for group in optimizer.param_groups:
        parameters = [p for p in group["params"] if p.grad is not None]
        if not parameters:
            continue
        if any(p.grad.is_sparse or p.is_complex() for p in parameters):
            raise ValueError("FP16 overflow-aware Adam requires dense real parameters")
        state = optimizer.state
        if not (fused if fused is not None else group.get("fused", False)):
            _masked_single_tensor_adam(optimizer, group, parameters, found_inf)
            continue
        _functional.adam(
            parameters,
            [p.grad for p in parameters],
            [state[p]["exp_avg"] for p in parameters],
            [state[p]["exp_avg_sq"] for p in parameters],
            [state[p]["max_exp_avg_sq"] for p in parameters]
            if group["amsgrad"]
            else [],
            [state[p]["step"] for p in parameters],
            amsgrad=group["amsgrad"],
            has_complex=False,
            beta1=group["betas"][0],
            beta2=group["betas"][1],
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=group.get("maximize", False),
            capturable=group.get("capturable", False),
            differentiable=False,
            foreach=False,
            fused=True,
            grad_scale=None,
            found_inf=found_inf,
            decoupled_weight_decay=group.get(
                "decoupled_weight_decay", isinstance(optimizer, torch.optim.AdamW)
            ),
        )


def _masked_single_tensor_adam(
    optimizer: torch.optim.Adam | torch.optim.AdamW,
    group: dict[str, Any],
    parameters: list[torch.Tensor],
    found_inf: torch.Tensor,
) -> None:
    """The ordinary Adam operation order, with device-masked state writes.

    Unlike switching to fused Adam, this preserves finite single-tensor steps
    bit for bit. Inductor can fold the selects into the existing write kernels;
    no live-state backups or Python reads of CUDA flags are needed.
    """
    skip = found_inf.bool()
    beta1, beta2 = group["betas"]
    lr, decay, eps = group["lr"], group["weight_decay"], group["eps"]
    decoupled = group.get(
        "decoupled_weight_decay", isinstance(optimizer, torch.optim.AdamW)
    )
    for param in parameters:
        state = optimizer.state[param]
        grad = -param.grad if group["maximize"] else param.grad
        step = state["step"]
        next_step = step + 1
        # Use the candidate step in the denominator even when skipping step 1:
        # a frozen zero step would otherwise produce 0/0 candidates.
        candidate = param
        if decay:
            if decoupled:
                candidate = param * (1 - lr * decay)
            else:
                grad = grad.add(param, alpha=decay)
        avg = state["exp_avg"].lerp(grad, 1 - beta1)
        square_avg = (
            state["exp_avg_sq"].mul(beta2).addcmul_(grad, grad, value=1 - beta2)
        )
        if group["amsgrad"]:
            maximum = torch.maximum(state["max_exp_avg_sq"], square_avg)
            denominator_avg = maximum
        else:
            denominator_avg = square_avg
        if group["capturable"]:
            correction1 = 1 - beta1**next_step
            correction2_sqrt = (1 - beta2**next_step).sqrt()
            negative_step = (lr / correction1).neg()
            denominator = (
                denominator_avg.sqrt() / (correction2_sqrt * negative_step)
            ).add_(eps / negative_step)
            candidate = candidate.addcdiv(avg, denominator)
        else:
            # Only CPU optimizers use this branch. CUDA is prepared capturable
            # before capture/compile; there is no CUDA device-to-host read here.
            from torch.optim.optimizer import _get_value

            value = _get_value(next_step)
            correction1 = 1 - beta1**value
            correction2_sqrt = (1 - beta2**value) ** 0.5
            denominator = (denominator_avg.sqrt() / correction2_sqrt).add_(eps)
            candidate = candidate.addcdiv(avg, denominator, value=-(lr / correction1))
        step.copy_(torch.where(skip, step, next_step))
        state["exp_avg"].copy_(torch.where(skip, state["exp_avg"], avg))
        state["exp_avg_sq"].copy_(torch.where(skip, state["exp_avg_sq"], square_avg))
        if group["amsgrad"]:
            state["max_exp_avg_sq"].copy_(
                torch.where(skip, state["max_exp_avg_sq"], maximum)
            )
        param.copy_(torch.where(skip, param, candidate))


@torch.no_grad()
def optimizer_step_parallel_muon_if_finite(
    optimizer: torch.optim.Optimizer | HybridMuonAdamW,
    found_inf: torch.Tensor,
    *,
    fused: bool | None = True,
    side_streams: Sequence[torch.cuda.Stream] | None = None,
    adamw_step_fn: Callable[[torch.Tensor], None] | None = None,
    compile_mode: str | None = None,
    on_main_stream: Callable[[], None] | None = None,
) -> None:
    """Execute independent Muon shape buckets and AdamW concurrently on CUDA streams.

    Must be called outside ``torch.compile`` (e.g. between a compiled
    forward/backward/clip graph and the enclosing CUDA graph capture boundary)
    so each Muon bucket runs as its own compiled fused graph while CUDA graph
    capture records the multi-stream fork/join DAG natively.
    """
    target_device = found_inf.device
    if side_streams is not None:
        for stream in side_streams:
            if stream.device != target_device:
                raise ValueError(
                    "side_streams must be on the same device as found_inf "
                    f"(expected {target_device}, got {stream.device})."
                )

    muon_opt = (
        optimizer.muon_optimizer
        if isinstance(optimizer, HybridMuonAdamW)
        else (optimizer if isinstance(optimizer, CapturableMuon) else None)
    )
    adamw_opt = (
        optimizer.adamw_optimizer if isinstance(optimizer, HybridMuonAdamW) else None
    )

    # Validate parameter and gradient devices before choosing either the serial
    # fallback or parallel dispatch so a cross-device mismatch cannot partially
    # mutate one branch before failing.
    if muon_opt is not None:
        for group in muon_opt.param_groups:
            for param in group["params"]:
                if param.grad is not None and (
                    param.device != target_device or param.grad.device != target_device
                ):
                    raise ValueError(
                        "Parallel Muon step requires all active parameters and "
                        f"gradients on {target_device} (got {param.device} / "
                        f"{param.grad.device})."
                    )
    if adamw_opt is not None:
        for group in adamw_opt.param_groups:
            for param in group["params"]:
                if param.grad is not None and (
                    param.device != target_device or param.grad.device != target_device
                ):
                    raise ValueError(
                        "Parallel Muon/AdamW step requires all active parameters and "
                        f"gradients on {target_device} (got {param.device} / "
                        f"{param.grad.device})."
                    )

    if (
        not isinstance(optimizer, (HybridMuonAdamW, CapturableMuon))
        or torch.compiler.is_compiling()
        or not torch.cuda.is_available()
        or target_device.type != "cuda"
    ):
        optimizer_step_if_finite(optimizer, found_inf, fused=fused)
        if on_main_stream is not None:
            on_main_stream()
        return

    muon_branches: list[tuple[int, Callable[[], None]]] = []
    if muon_opt is not None:
        effective_mode = (
            str(compile_mode) if compile_mode is not None else muon_opt._compile_mode
        )
        for group in muon_opt.param_groups:
            lr = _scalar_learning_rate(group["lr"])
            weight_decay = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coefficients = group["ns_coefficients"]
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            adjust_lr_fn = group["adjust_lr_fn"]
            compile_ns = bool(group["compile_ns"])
            batched_updates = bool(group["batched_updates"])

            entries_by_shape: dict[
                torch.Size,
                list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor]],
            ] = {}
            device_type = ""
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients.")
                if torch.is_complex(param):
                    raise RuntimeError("Muon does not support complex parameters.")
                state = muon_opt.state[param]
                momentum_buffer = state.get("momentum_buffer")
                if momentum_buffer is None:
                    momentum_buffer = torch.zeros_like(
                        grad, memory_format=torch.preserve_format
                    )
                    state["momentum_buffer"] = momentum_buffer
                if not device_type:
                    device_type = param.device.type
                entries_by_shape.setdefault(param.shape, []).append(
                    (param, grad, momentum_buffer)
                )

            if not entries_by_shape:
                continue

            single_bucket_fn = _resolve_muon_bucket_step_kernel(
                batched=False,
                compile_ns=compile_ns,
                device_type=device_type,
                compile_mode=effective_mode,
            )
            batched_bucket_fn = _resolve_muon_bucket_step_kernel(
                batched=True,
                compile_ns=compile_ns,
                device_type=device_type,
                compile_mode=effective_mode,
            )

            for shape, entries in entries_by_shape.items():
                rows, cols = int(shape[0]), int(shape[1])
                short_dim, long_dim = (rows, cols) if rows <= cols else (cols, rows)
                per_matrix_work = short_dim * short_dim * (2 * long_dim + short_dim)
                if batched_updates and len(entries) > 1:
                    params_t = tuple(p for p, _, _ in entries)
                    grads_t = tuple(g for _, g, _ in entries)
                    bufs_t = tuple(b for _, _, b in entries)
                    muon_branches.append(
                        (
                            len(entries) * per_matrix_work,
                            lambda fn=batched_bucket_fn,
                            ps=params_t,
                            gs=grads_t,
                            bs=bufs_t,
                            lr_v=lr,
                            m=momentum,
                            nes=nesterov,
                            wd=weight_decay,
                            coeff=ns_coefficients,
                            steps=ns_steps,
                            e=eps,
                            adj=adjust_lr_fn: fn(
                                ps,
                                gs,
                                bs,
                                lr_v,
                                found_inf,
                                momentum=m,
                                nesterov=nes,
                                weight_decay=wd,
                                ns_coefficients=coeff,
                                ns_steps=steps,
                                eps=e,
                                adjust_lr_fn=adj,
                            ),
                        )
                    )
                else:
                    for param, grad, momentum_buffer in entries:
                        muon_branches.append(
                            (
                                per_matrix_work,
                                lambda fn=single_bucket_fn,
                                p=param,
                                g=grad,
                                b=momentum_buffer,
                                lr_v=lr,
                                m=momentum,
                                nes=nesterov,
                                wd=weight_decay,
                                coeff=ns_coefficients,
                                steps=ns_steps,
                                e=eps,
                                adj=adjust_lr_fn: fn(
                                    p,
                                    g,
                                    b,
                                    lr_v,
                                    found_inf,
                                    momentum=m,
                                    nesterov=nes,
                                    weight_decay=wd,
                                    ns_coefficients=coeff,
                                    ns_steps=steps,
                                    eps=e,
                                    adjust_lr_fn=adj,
                                ),
                            )
                        )

    # Place the heaviest Muon bucket on the caller stream so the critical path
    # incurs zero fork/join synchronization latency.
    muon_branches.sort(key=lambda item: item[0], reverse=True)
    branches: list[Callable[[], None]] = [fn for _, fn in muon_branches]

    if adamw_opt is not None and any(
        param.grad is not None
        for group in adamw_opt.param_groups
        for param in group["params"]
    ):
        if adamw_step_fn is not None:
            branches.append(lambda fn=adamw_step_fn: fn(found_inf))
        else:
            branches.append(
                lambda opt=adamw_opt: optimizer_step_if_finite(
                    opt, found_inf, fused=fused
                )
            )

    if not branches:
        if on_main_stream is not None:
            on_main_stream()
        return

    if len(branches) == 1:
        branches[0]()
        if on_main_stream is not None:
            on_main_stream()
        return

    main_branch = branches[0]
    side_branches = branches[1:]
    if not side_streams:
        for branch_fn in branches:
            branch_fn()
        if on_main_stream is not None:
            on_main_stream()
        return
    active_streams = list(side_streams)

    cur_stream = torch.cuda.current_stream(found_inf.device)
    used_streams: list[torch.cuda.Stream] = []
    used_stream_ids: set[int] = set()
    try:
        for idx, branch_fn in enumerate(side_branches):
            stream = active_streams[idx % len(active_streams)]
            if stream.cuda_stream not in used_stream_ids:
                stream.wait_stream(cur_stream)
                used_stream_ids.add(stream.cuda_stream)
                used_streams.append(stream)
            with torch.cuda.stream(stream):
                branch_fn()
        main_branch()
        if on_main_stream is not None:
            on_main_stream()
    finally:
        for stream in used_streams:
            cur_stream.wait_stream(stream)
