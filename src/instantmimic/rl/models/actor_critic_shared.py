"""Shared neural-network primitives for the simulator-neutral PPO package."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_LOG_STD_BOUND_MODES = {"clamp", "tanh"}


def make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "elu":
        return nn.ELU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    if key == "mish":
        return nn.Mish()
    if key == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    raise ValueError(f"Unsupported activation: {name}")


def _make_norm(
    hidden_dim: int,
    *,
    use_layer_norm: bool = False,
    use_rms_norm: bool = False,
) -> nn.Module:
    if bool(use_layer_norm) and bool(use_rms_norm):
        raise ValueError("use_layer_norm and use_rms_norm are mutually exclusive.")
    if use_layer_norm:
        return nn.LayerNorm(int(hidden_dim))
    if use_rms_norm:
        return nn.RMSNorm(int(hidden_dim))
    return nn.Identity()


class ResidualMLPBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        activation: str,
        *,
        use_layer_norm: bool = False,
        use_rms_norm: bool = False,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        dim = int(hidden_dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = _make_norm(
            dim,
            use_layer_norm=use_layer_norm,
            use_rms_norm=use_rms_norm,
        )
        self.activation = make_activation(activation)
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = _make_norm(
            dim,
            use_layer_norm=use_layer_norm,
            use_rms_norm=use_rms_norm,
        )
        self.residual_scale = float(residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.fc1(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.fc2(out)
        out = self.norm2(out)
        return residual + out * self.residual_scale


def build_trunk(
    input_dim: int,
    layers: Sequence[int],
    activation: str,
    *,
    network_type: str = "mlp",
    use_layer_norm: bool = False,
    use_rms_norm: bool = False,
    residual_scale: float = 1.0,
) -> tuple[nn.Sequential, int]:
    hidden_layers = [int(layer) for layer in layers]
    if not hidden_layers:
        raise ValueError("`layers` must not be empty")

    key = str(network_type).strip().lower()
    if key not in {"mlp", "residual_mlp"}:
        raise ValueError(
            f"Unsupported network_type: {network_type}. Use 'mlp' or 'residual_mlp'."
        )
    if bool(use_layer_norm) and bool(use_rms_norm):
        raise ValueError("use_layer_norm and use_rms_norm are mutually exclusive.")

    modules: list[nn.Module] = []
    in_dim = int(input_dim)
    if key == "mlp":
        for hidden_dim in hidden_layers:
            modules.append(nn.Linear(in_dim, hidden_dim))
            if use_layer_norm or use_rms_norm:
                modules.append(
                    _make_norm(
                        hidden_dim,
                        use_layer_norm=use_layer_norm,
                        use_rms_norm=use_rms_norm,
                    )
                )
            modules.append(make_activation(activation))
            in_dim = hidden_dim
        return nn.Sequential(*modules), in_dim

    for hidden_dim in hidden_layers:
        modules.append(nn.Linear(in_dim, hidden_dim))
        if use_layer_norm or use_rms_norm:
            modules.append(
                _make_norm(
                    hidden_dim,
                    use_layer_norm=use_layer_norm,
                    use_rms_norm=use_rms_norm,
                )
            )
        modules.append(make_activation(activation))
        modules.append(
            ResidualMLPBlock(
                hidden_dim,
                activation,
                use_layer_norm=use_layer_norm,
                use_rms_norm=use_rms_norm,
                residual_scale=residual_scale,
            )
        )
        in_dim = hidden_dim
    return nn.Sequential(*modules), in_dim


def is_plain_unhooked_linear(module: nn.Module | None) -> bool:
    """Return True when ``module`` is a plain ``nn.Linear`` without hooks or overrides."""
    return (
        type(module) is nn.Linear
        and "forward" not in module.__dict__
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not module._backward_pre_hooks
    )


def _is_plain_unhooked_sequential(module: nn.Module) -> bool:
    return (
        type(module) is nn.Sequential
        and len(module) > 0
        and "forward" not in module.__dict__
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not module._backward_pre_hooks
    )


def aligned_linear(
    inputs: torch.Tensor,
    head: nn.Module,
    *,
    align_out: int = 8,
) -> torch.Tensor:
    """Pad narrow CUDA linear heads (e.g. value_head out=1 -> 8) to avoid degenerate GEMMs.

    Preserves exact parameter tensors, gradients, and hook contracts: if ``head``
    is wrapped, subclassed, patched, or carries hooks, falls back to ``head(inputs)``.
    """
    if not inputs.is_cuda or align_out <= 1 or not is_plain_unhooked_linear(head):
        return head(inputs)
    assert isinstance(head, nn.Linear)
    out_features = head.out_features
    pad = (-out_features) % align_out
    if pad == 0:
        return head(inputs)
    weight = F.pad(head.weight, (0, 0, 0, pad))
    bias = F.pad(head.bias, (0, pad)) if head.bias is not None else None
    return F.linear(inputs, weight, bias)[..., :out_features]


class _LatentConcatAlignedLinear(torch.autograd.Function):
    """Aligned ``Linear(cat(policy_obs, latent))`` skipping unused ``d(policy_obs)`` GEMM.

    When ``policy_obs`` does not require gradients (the standard VAE actor input),
    standard autograd through ``F.linear(cat(policy_obs, latent), w, b)`` computes a
    full ``[B, out] @ [out, P+L]`` input-gradient GEMM and immediately discards the
    first ``P`` columns. Computing ``d_latent = grad_out @ w[:, P:P+L]`` directly
    preserves exact forward/backward math while eliminating the wasted ``P``-column GEMM.
    """

    @staticmethod
    def forward(
        ctx: Any,
        policy_obs: torch.Tensor,
        latent: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        align_in: int = 8,
    ) -> torch.Tensor:
        pdim = policy_obs.shape[-1]
        ldim = latent.shape[-1]
        total = pdim + ldim
        pad = (-total) % align_in if align_in > 1 else 0
        device_type = policy_obs.device.type
        if policy_obs.is_cuda and torch.is_autocast_enabled(device_type):
            compute_dtype = torch.get_autocast_dtype(device_type)
            p_in = policy_obs.to(compute_dtype)
            l_in = latent.to(compute_dtype)
            w_in = weight.to(compute_dtype)
            b_in = bias.to(compute_dtype) if bias is not None else None
        else:
            p_in = policy_obs
            l_in = latent
            w_in = weight
            b_in = bias
        x_cat = torch.cat((p_in, l_in), dim=-1)
        if pad > 0:
            x_cat = F.pad(x_cat, (0, pad))
            w_pad = F.pad(w_in, (0, pad))
        else:
            w_pad = w_in
        out = F.linear(x_cat, w_pad, b_in)
        w_lat = w_in[:, pdim : pdim + ldim].contiguous()
        ctx.save_for_backward(x_cat, w_lat)
        ctx.ldim = ldim
        ctx.total = total
        ctx.pad = pad
        ctx.has_bias = bias is not None
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.latent_dtype = latent.dtype
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[
        None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None
    ]:
        x_cat, w_lat = ctx.saved_tensors
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        x2d = x_cat.reshape(-1, x_cat.shape[-1])
        d_latent: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            d_latent = torch.mm(g2d, w_lat).reshape(*grad_out.shape[:-1], ctx.ldim)
            if d_latent.dtype != ctx.latent_dtype:
                d_latent = d_latent.to(ctx.latent_dtype)
        d_weight: torch.Tensor | None = None
        if ctx.needs_input_grad[2]:
            d_w_full = torch.mm(g2d.transpose(0, 1), x2d)
            d_weight = d_w_full[:, : ctx.total] if ctx.pad > 0 else d_w_full
            if d_weight.dtype != ctx.weight_dtype:
                d_weight = d_weight.to(ctx.weight_dtype)
        d_bias: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[3]:
            d_bias = g2d.sum(dim=0)
            if d_bias.dtype != ctx.bias_dtype:
                d_bias = d_bias.to(ctx.bias_dtype)
        return None, d_latent, d_weight, d_bias, None


class _LatentMultiSliceConcatAlignedLinear(torch.autograd.Function):
    """Fused multi-slice ``Linear(cat(*policy_obs_parts, latent))`` with zero-copy reuse.

    Concatenates 2..4 non-differentiable ``policy_obs`` slices directly with
    ``latent`` once, skips the discarded ``d(policy_obs)`` backward GEMM, and
    returns a detached view ``x_cat[..., :pdim]`` (in compute dtype) so
    downstream linear trunks (e.g. the latent prior) avoid a duplicate gather.
    """

    @staticmethod
    def forward(
        ctx: Any,
        latent: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        align_in: int,
        p0: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor | None = None,
        p3: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        parts = [p0, p1]
        if p2 is not None:
            parts.append(p2)
        if p3 is not None:
            parts.append(p3)
        pdim = sum(part.shape[-1] for part in parts)
        ldim = latent.shape[-1]
        total = pdim + ldim
        pad_p = (-pdim) % align_in if align_in > 1 else 0
        # When policy_obs is unaligned and latent is already aligned (e.g. G1
        # pdim=537, ldim=16), placing the zero padding right after policy_obs
        # keeps the exact same total GEMM width (560) while letting prior_trunk
        # reuse x_cat[..., :544] pre-padded with zero extra F.pad copy.
        split_pad = pad_p > 0 and align_in > 1 and (ldim % align_in == 0)
        pad_tail = 0 if split_pad else ((-total) % align_in if align_in > 1 else 0)
        device_type = p0.device.type
        if p0.is_cuda and torch.is_autocast_enabled(device_type):
            compute_dtype = torch.get_autocast_dtype(device_type)
            cat_parts = [part.to(compute_dtype) for part in parts]
            l_in = latent.to(compute_dtype)
            w_in = weight.to(compute_dtype)
            b_in = bias.to(compute_dtype) if bias is not None else None
        else:
            cat_parts = list(parts)
            l_in = latent
            w_in = weight
            b_in = bias
        if split_pad:
            zeros_x = torch.zeros(
                (*p0.shape[:-1], pad_p), device=p0.device, dtype=l_in.dtype
            )
            zeros_w = torch.zeros(
                (w_in.shape[0], pad_p), device=w_in.device, dtype=w_in.dtype
            )
            x_cat = torch.cat((*cat_parts, zeros_x, l_in), dim=-1)
            w_pad = torch.cat((w_in[:, :pdim], zeros_w, w_in[:, pdim:]), dim=-1)
            policy_view_width = pdim + pad_p
        else:
            x_cat = torch.cat((*cat_parts, l_in), dim=-1)
            if pad_tail > 0:
                x_cat = F.pad(x_cat, (0, pad_tail))
                w_pad = F.pad(w_in, (0, pad_tail))
            else:
                w_pad = w_in
            policy_view_width = pdim
        out = F.linear(x_cat, w_pad, b_in)
        w_lat = w_in[:, pdim : pdim + ldim].contiguous()
        ctx.save_for_backward(x_cat, w_lat)
        ctx.pdim = pdim
        ctx.ldim = ldim
        ctx.total = total
        ctx.split_pad = split_pad
        ctx.pad_p = pad_p
        ctx.pad_tail = pad_tail
        ctx.has_bias = bias is not None
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.latent_dtype = latent.dtype
        policy_obs_view = x_cat[..., :policy_view_width].detach()
        ctx.mark_non_differentiable(policy_obs_view)
        return out, policy_obs_view

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
        _grad_policy_obs: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
    ]:
        x_cat, w_lat = ctx.saved_tensors
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        x2d = x_cat.reshape(-1, x_cat.shape[-1])
        d_latent: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            d_latent = torch.mm(g2d, w_lat).reshape(*grad_out.shape[:-1], ctx.ldim)
            if d_latent.dtype != ctx.latent_dtype:
                d_latent = d_latent.to(ctx.latent_dtype)
        d_weight: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            d_w_full = torch.mm(g2d.transpose(0, 1), x2d)
            if ctx.split_pad:
                lat_start = ctx.pdim + ctx.pad_p
                d_weight = torch.cat(
                    (
                        d_w_full[:, : ctx.pdim],
                        d_w_full[:, lat_start : lat_start + ctx.ldim],
                    ),
                    dim=-1,
                )
            elif ctx.pad_tail > 0:
                d_weight = d_w_full[:, : ctx.total]
            else:
                d_weight = d_w_full
            if d_weight.dtype != ctx.weight_dtype:
                d_weight = d_weight.to(ctx.weight_dtype)
        d_bias: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            d_bias = g2d.sum(dim=0)
            if d_bias.dtype != ctx.bias_dtype:
                d_bias = d_bias.to(ctx.bias_dtype)
        return d_latent, d_weight, d_bias, None, None, None, None, None


def latent_concat_aligned_sequential_forward(
    trunk: nn.Module,
    policy_obs: torch.Tensor,
    latent: torch.Tensor,
    *,
    align_in: int = 8,
) -> torch.Tensor:
    """Run ``trunk(cat(policy_obs, latent))`` with aligned first layer and lean backward."""
    if (
        policy_obs.is_cuda
        and torch.is_grad_enabled()
        and latent.requires_grad
        and not policy_obs.requires_grad
        and _is_plain_unhooked_sequential(trunk)
        and is_plain_unhooked_linear(trunk[0])
    ):
        first_layer = trunk[0]
        assert isinstance(first_layer, nn.Linear)
        if first_layer.in_features == policy_obs.shape[-1] + latent.shape[-1]:
            hidden = _LatentConcatAlignedLinear.apply(
                policy_obs,
                latent,
                first_layer.weight,
                first_layer.bias,
                align_in,
            )
            for layer in trunk[1:]:
                hidden = layer(hidden)
            return hidden
    return aligned_first_layer_sequential_forward(
        trunk,
        torch.cat((policy_obs, latent), dim=-1),
        align_in=align_in,
        pad_inputs=True,
    )


def latent_concat_aligned_sequential_forward_from_parts(
    trunk: nn.Module,
    policy_obs_parts: Sequence[torch.Tensor],
    latent: torch.Tensor,
    *,
    align_in: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``trunk(cat(*policy_obs_parts, latent))`` and return ``(out, policy_obs)``."""
    n_parts = len(policy_obs_parts)
    if n_parts == 1:
        policy_obs = policy_obs_parts[0]
        return (
            latent_concat_aligned_sequential_forward(
                trunk, policy_obs, latent, align_in=align_in
            ),
            policy_obs,
        )
    pdim = sum(part.shape[-1] for part in policy_obs_parts)
    parts_require_grad = any(part.requires_grad for part in policy_obs_parts)
    if (
        2 <= n_parts <= 4
        and policy_obs_parts[0].is_cuda
        and torch.is_grad_enabled()
        and latent.requires_grad
        and not parts_require_grad
        and _is_plain_unhooked_sequential(trunk)
        and is_plain_unhooked_linear(trunk[0])
    ):
        first_layer = trunk[0]
        assert isinstance(first_layer, nn.Linear)
        if first_layer.in_features == pdim + latent.shape[-1]:
            p0 = policy_obs_parts[0]
            p1 = policy_obs_parts[1]
            p2 = policy_obs_parts[2] if n_parts > 2 else None
            p3 = policy_obs_parts[3] if n_parts > 3 else None
            hidden, policy_obs_view = _LatentMultiSliceConcatAlignedLinear.apply(
                latent,
                first_layer.weight,
                first_layer.bias,
                align_in,
                p0,
                p1,
                p2,
                p3,
            )
            for layer in trunk[1:]:
                hidden = layer(hidden)
            return hidden, policy_obs_view
    x_cat = torch.cat((*policy_obs_parts, latent), dim=-1)
    policy_obs = (
        x_cat[..., :pdim].detach()
        if not parts_require_grad
        else torch.cat(tuple(policy_obs_parts), dim=-1)
    )
    hidden = aligned_first_layer_sequential_forward(
        trunk,
        x_cat,
        align_in=align_in,
        pad_inputs=True,
    )
    return hidden, policy_obs


def fused_linear_pair(
    inputs: torch.Tensor,
    head_a: nn.Module,
    head_b: nn.Module,
    *,
    align_out: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute two sibling linear heads in one aligned GEMM when safe.

    Preserves exact parameter tensors, gradients, and hook contracts: if either
    head is wrapped, subclassed, patched, or carries hooks, falls back to
    calling each head individually.
    """
    if (
        not is_plain_unhooked_linear(head_a)
        or not is_plain_unhooked_linear(head_b)
        or (head_a.bias is None) != (head_b.bias is None)
    ):
        return head_a(inputs), head_b(inputs)
    assert isinstance(head_a, nn.Linear)
    assert isinstance(head_b, nn.Linear)
    out_a = head_a.out_features
    out_b = head_b.out_features
    weight = torch.cat((head_a.weight, head_b.weight), dim=0)
    bias = (
        torch.cat((head_a.bias, head_b.bias), dim=0)
        if head_a.bias is not None and head_b.bias is not None
        else None
    )
    if inputs.is_cuda and align_out > 1:
        pad = (-weight.shape[0]) % align_out
        if pad:
            weight = F.pad(weight, (0, 0, 0, pad))
            if bias is not None:
                bias = F.pad(bias, (0, pad))
    combined = F.linear(inputs, weight, bias)
    return combined[..., :out_a], combined[..., out_a : out_a + out_b]


def aligned_first_layer_sequential_forward(
    trunk: nn.Module,
    inputs: torch.Tensor,
    *,
    align_in: int = 8,
    pad_inputs: bool = False,
) -> torch.Tensor:
    """Use an aligned CUDA first-layer linear GEMM when inputs are pre-padded or cheap to pad.

    Padding is only applied to unpadded inputs when ``pad_inputs=True`` (e.g.,
    immediately after a ``torch.cat`` that already materializes a new buffer so
    Inductor fuses the zero-padding without an extra copy). Pre-padded inputs
    of width ``in_features + pad`` always take the aligned path with zero copy.
    """
    if (
        not inputs.is_cuda
        or align_in <= 1
        or not _is_plain_unhooked_sequential(trunk)
        or not is_plain_unhooked_linear(trunk[0])
    ):
        if (
            inputs.is_cuda
            and align_in > 1
            and isinstance(trunk, nn.Sequential)
            and len(trunk) > 0
        ):
            first = trunk[0]
            if isinstance(first, nn.Linear):
                pad = (-first.in_features) % align_in
                if pad and inputs.shape[-1] == first.in_features + pad:
                    inputs = inputs[..., : first.in_features]
        return trunk(inputs)
    first_layer = trunk[0]
    assert isinstance(first_layer, nn.Linear)
    in_features = first_layer.in_features
    pad = (-in_features) % align_in
    is_large_low_precision_train = (
        torch.is_grad_enabled()
        and inputs.ndim == 2
        and inputs.shape[0] >= 4096
        and (
            torch.is_autocast_enabled("cuda")
            or inputs.dtype in (torch.bfloat16, torch.float16)
        )
    )
    if pad == 0:
        if (
            is_large_low_precision_train
            and inputs.shape[-1] == in_features
            and inputs.stride(0) % align_in != 0
        ):
            # Strided slices from an unaligned-stride buffer force backward dW
            # GEMMs onto Turing cutlass_75 align1 (~3x slower). Contiguify once.
            inputs = inputs.contiguous()
        return trunk(inputs)
    if inputs.shape[-1] == in_features + pad:
        padded_inputs = inputs
    elif (pad_inputs or is_large_low_precision_train) and inputs.shape[
        -1
    ] == in_features:
        padded_inputs = F.pad(inputs, (0, pad))
    else:
        return trunk(inputs)
    padded_weight = F.pad(first_layer.weight, (0, pad))
    hidden = F.linear(padded_inputs, padded_weight, first_layer.bias)
    for layer in trunk[1:]:
        hidden = layer(hidden)
    return hidden


def set_scale_buffer(
    buffer: torch.Tensor,
    scale: torch.Tensor,
    *,
    label: str,
    strictly_positive: bool,
) -> torch.Tensor:
    if scale.shape != buffer.shape:
        raise ValueError(
            f"Unexpected {label} shape: expected {tuple(buffer.shape)}, got {tuple(scale.shape)}."
        )
    if not torch.isfinite(scale).all():
        raise ValueError(f"{label} must be finite.")
    if strictly_positive and torch.any(scale <= 0):
        raise ValueError(f"{label} must be strictly positive.")
    return scale.to(device=buffer.device, dtype=torch.float32)


def resolve_log_std_bound_mode(mode: str) -> str:
    key = str(mode).strip().lower()
    if key not in _LOG_STD_BOUND_MODES:
        raise ValueError(
            f"Unsupported log_std_bound_mode: {mode!r}. Use 'clamp' or 'tanh'."
        )
    return key


def log_std_raw_from_bounded(
    initial_log_std: float,
    *,
    min_log_std: float,
    max_log_std: float,
    bound_mode: str,
) -> float:
    mode = resolve_log_std_bound_mode(bound_mode)
    initial = float(initial_log_std)
    minimum = float(min_log_std)
    maximum = float(max_log_std)
    if not all(math.isfinite(value) for value in (initial, minimum, maximum)):
        raise ValueError("log std bounds and initial_log_std must be finite.")
    if maximum < minimum:
        raise ValueError("max_log_std must be greater than or equal to min_log_std.")
    if mode == "clamp":
        return initial
    if maximum <= minimum:
        raise ValueError(
            "log_std_bound_mode='tanh' requires max_log_std > min_log_std."
        )
    if not minimum < initial < maximum:
        raise ValueError(
            "log_std_bound_mode='tanh' requires initial_log_std to be strictly "
            "inside [min_log_std, max_log_std]."
        )
    mid = 0.5 * (minimum + maximum)
    half_range = 0.5 * (maximum - minimum)
    normalized = (initial - mid) / half_range
    return math.atanh(normalized)


def bounded_log_std(
    raw_log_std: torch.Tensor,
    *,
    min_log_std: float,
    max_log_std: float,
    bound_mode: str,
) -> torch.Tensor:
    mode = resolve_log_std_bound_mode(bound_mode)
    minimum = float(min_log_std)
    maximum = float(max_log_std)
    if maximum < minimum:
        raise ValueError("max_log_std must be greater than or equal to min_log_std.")
    if mode == "clamp":
        return torch.clamp(raw_log_std, min=minimum, max=maximum)
    if maximum <= minimum:
        return torch.full_like(raw_log_std, minimum)
    mid = 0.5 * (minimum + maximum)
    half_range = 0.5 * (maximum - minimum)
    return mid + half_range * torch.tanh(raw_log_std)


def physical_log_std(
    log_std: torch.Tensor,
    *,
    min_log_std: float,
    max_log_std: float,
    log_std_scale: torch.Tensor,
    bound_mode: str = "clamp",
) -> torch.Tensor:
    return (
        bounded_log_std(
            log_std,
            min_log_std=min_log_std,
            max_log_std=max_log_std,
            bound_mode=bound_mode,
        )
        + log_std_scale
    )
