"""Frozen MUSUBI activation inference and validation of reusable decoders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from instantmimic.envs.config_access import get_value
from instantmimic.muscle.activation import project_musubi_activation
from instantmimic.rl.models.actor_critic_shared import build_trunk
from instantmimic.rl.normalization import RunningStandardScaler
from instantmimic.utils.network_precision import network_matmul_precision

from .latent_policy import (
    _artifact_ppo_model_settings,
    _infer_trunk_hidden_dims,
    _require_state_dict,
    _require_state_tensor,
    _tensor_to_index_list,
    _validate_runtime_obs_contract,
    load_latent_checkpoint,
)

DECODER_PREFIXES = (
    "actor_trunk.",
    "muscle_activation_head.",
    "prior_trunk.",
    "prior_mu_head.",
)
_ACTIVATIONS = ("elu", "relu", "tanh", "silu", "mish", "leaky_relu")


@dataclass(frozen=True)
class LatentMusubiDecoderSpec:
    latent_dim: int
    actor_layers: tuple[int, ...]
    prior_layers: tuple[int, ...]
    activation: str
    layer_norm: bool

    def architecture_tensor(self) -> torch.Tensor:
        return torch.tensor((_ACTIVATIONS.index(self.activation), self.layer_norm))

    def build_modules(
        self, policy_obs_dim: int, muscle_count: int
    ) -> dict[str, nn.Module]:
        actor, actor_width = build_trunk(
            policy_obs_dim + self.latent_dim,
            self.actor_layers,
            self.activation,
            use_layer_norm=self.layer_norm,
        )
        prior, prior_width = build_trunk(
            policy_obs_dim, self.prior_layers, self.activation
        )
        return {
            "actor_trunk": actor,
            "muscle_activation_head": nn.Linear(actor_width, muscle_count),
            "prior_trunk": prior,
            "prior_mu_head": nn.Linear(prior_width, self.latent_dim),
        }


def _producer_muscle_names(payload: Mapping[str, Any]) -> list[str]:
    """Ordered muscle names the MUSUBI controller recorded in the checkpoint."""
    identity: Any = payload.get("env_state")
    for key in ("musubi", "identity", "muscle_names"):
        identity = identity.get(key) if isinstance(identity, Mapping) else None
    if not isinstance(identity, list) or not all(
        isinstance(name, str) for name in identity
    ):
        raise RuntimeError(
            "Low-level checkpoint does not record the ordered MUSUBI muscle names "
            "(env_state.musubi.identity.muscle_names)."
        )
    return identity


def validate_decoder_muscle_names(
    payload: Mapping[str, Any], muscle_names: Sequence[str]
) -> None:
    """Require the runtime muscle order to equal the decoder's output order."""
    saved = _producer_muscle_names(payload)
    runtime = [str(name) for name in muscle_names]
    for index, (saved_name, runtime_name) in enumerate(
        zip(saved, runtime, strict=False)
    ):
        if saved_name != runtime_name:
            raise RuntimeError(
                f"Low-level checkpoint muscle order differs at index {index}: "
                f"checkpoint={saved_name!r}, runtime={runtime_name!r}"
            )
    if len(saved) != len(runtime):
        raise RuntimeError(
            f"Low-level checkpoint muscle count mismatch: checkpoint={len(saved)}, "
            f"runtime={len(runtime)}"
        )


def load_decoder_spec(
    config,
    payload: Mapping[str, Any],
    *,
    policy_obs_indices: Sequence[int],
    obs_main_dim: int,
    muscle_names: Sequence[str],
    torque_dim: int | None = None,
    privileged_obs_indices: Sequence[int] | None = None,
    command_checkpoint: bool = False,
) -> LatentMusubiDecoderSpec:
    """Validate producer or continuation coordinates before constructing a decoder."""
    network = _require_state_dict(payload, "network")
    muscle_count = len(muscle_names)
    indices_key = (
        "decoder_policy_obs_indices" if command_checkpoint else "policy_obs_indices"
    )
    saved_indices = _tensor_to_index_list(network, indices_key)
    expected = list(policy_obs_indices)
    if not expected or saved_indices != expected:
        raise RuntimeError(
            f"Low-level checkpoint policy_obs_indices mismatch: checkpoint={saved_indices}, runtime={expected}"
        )
    if not command_checkpoint and privileged_obs_indices is not None:
        privileged = _tensor_to_index_list(network, "privileged_obs_indices")
        _validate_runtime_obs_contract(
            checkpoint_policy_obs_indices=saved_indices,
            checkpoint_privileged_obs_indices=privileged,
            runtime_obs_spec={
                "policy_obs_indices": expected,
                "privileged_obs_indices": privileged_obs_indices,
            },
            obs_main_dim=obs_main_dim,
        )
    if not command_checkpoint and (min(expected) < 0 or max(expected) >= obs_main_dim):
        raise RuntimeError(
            "Low-level checkpoint policy observation indices exceed the observation width."
        )
    scaler = _require_state_dict(payload, "obs_scaler")
    for key, shape in (
        ("running_mean", (obs_main_dim,)),
        ("running_variance", (obs_main_dim,)),
        ("current_count", ()),
    ):
        value = scaler.get(key)
        if not isinstance(value, torch.Tensor) or value.shape != shape:
            raise RuntimeError(
                f"Low-level checkpoint observation scaler {key} must have shape {shape}."
            )

    latent_dim = _require_state_tensor(network, "prior_mu_head.bias").numel()
    if latent_dim <= 0:
        raise RuntimeError("Low-level checkpoint latent dimension must be positive.")
    actor_layers = tuple(_infer_trunk_hidden_dims(network, "actor_trunk"))
    prior_layers = tuple(_infer_trunk_hidden_dims(network, "prior_trunk"))
    checks = {
        "actor_trunk.0.weight": (actor_layers[0], len(expected) + latent_dim),
        "prior_trunk.0.weight": (prior_layers[0], len(expected)),
        "prior_mu_head.weight": (latent_dim, prior_layers[-1]),
        "prior_mu_head.bias": (latent_dim,),
        "muscle_activation_head.weight": (muscle_count, actor_layers[-1]),
        "muscle_activation_head.bias": (muscle_count,),
    }
    if torque_dim is not None:
        checks["log_std"] = (torque_dim,)
    for key, shape in checks.items():
        actual = _require_state_tensor(network, key).shape
        if actual != shape:
            raise RuntimeError(
                f"Low-level checkpoint decoder dimension mismatch for {key}: "
                f"checkpoint={tuple(actual)}, runtime={shape}"
            )
    validate_decoder_muscle_names(payload, muscle_names)
    if command_checkpoint:
        architecture = _tensor_to_index_list(network, "decoder_architecture")
        if (
            len(architecture) != 2
            or not 0 <= architecture[0] < len(_ACTIVATIONS)
            or architecture[1] not in (0, 1)
        ):
            raise RuntimeError("Command checkpoint has invalid decoder architecture.")
        activation = _ACTIVATIONS[architecture[0]]
        layer_norm = bool(architecture[1])
    else:
        latent = config.agent.get("latent_prior", {})
        if not latent or not latent.get("enabled"):
            raise RuntimeError(
                "Low-level checkpoint must describe an enabled MUSUBI latent prior."
            )
        if get_value(config.env.get("action"), "type") != "musubi":
            raise RuntimeError("Low-level checkpoint must use MUSUBI action control.")
        if int(latent.get("latent_dim", 16)) != latent_dim:
            raise RuntimeError(
                "Low-level checkpoint latent dimension disagrees with its config."
            )
        settings = _artifact_ppo_model_settings(config)
        activation = str(settings["activation"])
        layer_norm = bool(settings["use_layer_norm"])
    return LatentMusubiDecoderSpec(
        latent_dim, actor_layers, prior_layers, activation, layer_norm
    )


class FrozenLatentActivationAdapter:
    """Run the producer's prior and muscle-activation head with fixed weights."""

    @classmethod
    def from_checkpoint(
        cls,
        *,
        checkpoint_path: str | Path,
        device: str | torch.device,
        muscle_names: Sequence[str],
        runtime_obs_spec: Mapping[str, Any],
    ) -> FrozenLatentActivationAdapter:
        config, payload = load_latent_checkpoint(checkpoint_path)
        return cls(config, payload, device, muscle_names, runtime_obs_spec)

    def __init__(self, config, payload, device, muscle_names, runtime_obs_spec):
        act_dim = len(muscle_names)
        self.device = torch.device(device)
        self.obs_main_dim = int(runtime_obs_spec["obs_main_dim"])
        indices = list(runtime_obs_spec["policy_obs_indices"])
        spec = load_decoder_spec(
            config,
            payload,
            policy_obs_indices=indices,
            obs_main_dim=self.obs_main_dim,
            muscle_names=muscle_names,
            privileged_obs_indices=runtime_obs_spec["privileged_obs_indices"],
        )
        self.latent_dim = spec.latent_dim
        self._indices = torch.tensor(indices, device=self.device, dtype=torch.long)
        self.obs_scaler = RunningStandardScaler(self.obs_main_dim, device=self.device)
        self.obs_scaler.load_state_dict(payload["obs_scaler"])
        network = payload["network"]
        for name, module in spec.build_modules(len(indices), act_dim).items():
            prefix = f"{name}."
            try:
                module.load_state_dict(
                    {
                        key.removeprefix(prefix): value
                        for key, value in network.items()
                        if key.startswith(prefix)
                    }
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Low-level checkpoint {name} state mismatch: {exc}"
                ) from exc
            setattr(self, name, module.to(self.device).eval().requires_grad_(False))
        activation = get_value(config.env.get("action"), "activation", {})
        self.activation_function = str(get_value(activation, "function", "clamp"))
        self.activation_bias = float(get_value(activation, "bias", 0.0))
        self.sigmoid_gain = float(get_value(activation, "sigmoid_gain", 1.0))

    def _scaled_policy_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[-1] != self.obs_main_dim:
            raise ValueError(
                f"Low-level decoder expected observation width {self.obs_main_dim}, got {obs.shape[-1]}"
            )
        obs = obs.to(device=self.device, dtype=torch.float32)
        scaled = self.obs_scaler(obs, train=False)
        return scaled.index_select(-1, self._indices)

    @torch.no_grad()
    def prior_mean(self, obs: torch.Tensor) -> torch.Tensor:
        with network_matmul_precision():
            return self.prior_mu_head(self.prior_trunk(self._scaled_policy_obs(obs)))

    @torch.no_grad()
    def policy_mean(self, obs: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        if latent.shape != (*obs.shape[:-1], self.latent_dim):
            raise ValueError(
                f"Low-level decoder expected latent width {self.latent_dim} and matching batch size."
            )
        latent = latent.to(device=self.device, dtype=torch.float32)
        with network_matmul_precision():
            policy_obs = self._scaled_policy_obs(obs)
            features = self.actor_trunk(torch.cat((policy_obs, latent), dim=-1))
            raw = self.muscle_activation_head(features)
        return project_musubi_activation(
            raw,
            function=self.activation_function,
            bias=self.activation_bias,
            sigmoid_gain=self.sigmoid_gain,
        )
