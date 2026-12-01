"""Shared checkpoint and observation contracts for latent inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from instantmimic.config.artifacts import (
    CHECKPOINT_FORMAT_VERSION,
    CHECKPOINT_METADATA_KEY,
    load_artifact_semantic_config,
)
from instantmimic.config.schema import SemanticConfig
from instantmimic.envs.config_access import get_value as _cfg_get
from instantmimic.rl.build_specs import PPOAgentBuildSpec, lower_agent_build_spec
from instantmimic.rl.checkpoint_io import load_checkpoint_payload


def _artifact_ppo_model_settings(config: SemanticConfig) -> dict[str, object]:
    build_spec = lower_agent_build_spec(config)
    if not isinstance(build_spec, PPOAgentBuildSpec):
        raise RuntimeError("Low-level latent checkpoint must describe a PPO agent.")
    actor = build_spec.actor
    distribution = actor.distribution
    if distribution is None:
        raise RuntimeError(
            "Low-level PPO artifact is missing actor distribution settings."
        )
    architectures = (
        actor.architecture,
        build_spec.critic.architecture if build_spec.critic else "mlp",
    )
    if any(architecture != "mlp" for architecture in architectures):
        raise RuntimeError(
            "Frozen latent policies currently require flat MLP actor and critic networks"
        )
    preprocessor = (
        _cfg_get(config.agent, "state_preprocessor", None) or "RunningStandardScaler"
    )
    if preprocessor != "RunningStandardScaler":
        raise RuntimeError(
            "Frozen latent policies currently require RunningStandardScaler observations"
        )
    if distribution.parameterization != "log":
        raise RuntimeError(
            "Frozen latent policies currently require log standard-deviation parameters"
        )
    critic = build_spec.critic
    actor_kwargs = actor.constructor_kwargs
    critic_kwargs = critic.constructor_kwargs if critic is not None else actor_kwargs
    return {
        "squash_actions": distribution.action_transform == "tanh",
        "activation": actor_kwargs["activation"],
        "initial_log_std": distribution.initial_log_std,
        "min_log_std": distribution.log_std_bounds[0],
        "max_log_std": distribution.log_std_bounds[1],
        "fixed_log_std": distribution.fixed_log_std,
        "fixed_sigma": distribution.fixed_sigma,
        "log_std_bound_mode": distribution.bound_mode,
        "network_type": actor.architecture if build_spec.shared else "mlp",
        "actor_network_type": None if build_spec.shared else actor.architecture,
        "critic_network_type": None
        if build_spec.shared or critic is None
        else critic.architecture,
        "use_layer_norm": actor_kwargs["normalization"] == "layer_norm",
        "use_rms_norm": False,
        "residual_scale": actor_kwargs.get(
            "residual_scale", critic_kwargs.get("residual_scale", 1.0)
        ),
        "separate": not build_spec.shared,
    }


def _require_state_dict(
    payload: Mapping[str, Any], key: str
) -> dict[str, torch.Tensor]:
    state = payload.get(key)
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint is missing a '{key}' state_dict.")
    return state


def _require_state_tensor(network_state: Mapping[str, Any], key: str) -> torch.Tensor:
    value = network_state.get(key)
    if not isinstance(value, torch.Tensor):
        raise RuntimeError(f"Checkpoint network state is missing tensor '{key}'.")
    return value


def _tensor_to_index_list(network_state: Mapping[str, Any], key: str) -> list[int]:
    tensor = _require_state_tensor(network_state, key)
    if tensor.ndim != 1 or tensor.dtype != torch.long:
        raise RuntimeError(
            f"Checkpoint tensor '{key}' must be a 1D integer tensor, "
            f"got shape {tuple(tensor.shape)} and dtype {tensor.dtype}."
        )
    return [int(v) for v in tensor.detach().cpu().tolist()]


def _infer_trunk_hidden_dims(
    network_state: Mapping[str, Any], prefix: str
) -> list[int]:
    indexed_weights: list[tuple[int, torch.Tensor]] = []
    prefix_parts = prefix.split(".")
    for key, value in network_state.items():
        parts = key.split(".")
        if (
            parts[: len(prefix_parts)] == prefix_parts
            and len(parts) == len(prefix_parts) + 2
            and (parts[-1] == "weight")
            and parts[-2].isdigit()
            and isinstance(value, torch.Tensor)
            and (value.ndim == 2)
        ):
            indexed_weights.append((int(parts[-2]), value))
    dims = [int(weight.shape[0]) for _, weight in sorted(indexed_weights)]
    if not dims:
        raise RuntimeError(f"Checkpoint is missing MLP weights for prefix '{prefix}'.")
    return dims


def _validate_runtime_obs_contract(
    *,
    checkpoint_policy_obs_indices: Sequence[int],
    checkpoint_privileged_obs_indices: Sequence[int],
    runtime_obs_spec: Mapping[str, Any],
    obs_main_dim: int,
) -> None:
    runtime_policy_obs_indices = [
        int(v) for v in runtime_obs_spec["policy_obs_indices"]
    ]
    runtime_privileged_obs_indices = [
        int(v) for v in runtime_obs_spec["privileged_obs_indices"]
    ]
    if list(checkpoint_policy_obs_indices) != runtime_policy_obs_indices:
        raise RuntimeError(
            f"Low-level checkpoint policy_obs_indices do not match the current env runtime spec: checkpoint={list(checkpoint_policy_obs_indices)} runtime={runtime_policy_obs_indices}"
        )
    if list(checkpoint_privileged_obs_indices) != runtime_privileged_obs_indices:
        raise RuntimeError(
            f"Low-level checkpoint privileged_obs_indices do not match the current env runtime spec: checkpoint={list(checkpoint_privileged_obs_indices)} runtime={runtime_privileged_obs_indices}"
        )
    combined = list(checkpoint_policy_obs_indices) + list(
        checkpoint_privileged_obs_indices
    )
    if combined and (min(combined) < 0 or max(combined) >= int(obs_main_dim)):
        raise RuntimeError(
            f"Low-level checkpoint observation indices exceed the current env obs_main_dim: "
            f"range=[{min(combined)}, {max(combined)}] obs_main_dim={int(obs_main_dim)}"
        )


def load_latent_checkpoint(
    checkpoint_path: str | Path,
) -> tuple[SemanticConfig, Mapping[str, Any]]:
    path = Path(checkpoint_path).expanduser().resolve()
    payload = load_checkpoint_payload(path)
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"Latent checkpoint {path} must contain a mapping.")
    metadata = _require_state_dict(payload, CHECKPOINT_METADATA_KEY)
    version = metadata.get("checkpoint_format_version")
    if type(version) is not int or version != CHECKPOINT_FORMAT_VERSION:
        raise RuntimeError(
            f"Latent policies require checkpoint format {CHECKPOINT_FORMAT_VERSION}, got {version!r}"
        )
    return load_artifact_semantic_config(path), payload
