"""End-to-end command PPO initialized from a MUSUBI VAE decoder."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn

from instantmimic.inference.latent_musubi import (
    DECODER_PREFIXES,
    LatentMusubiDecoderSpec,
    load_decoder_spec,
)
from instantmimic.inference.latent_policy import load_latent_checkpoint
from instantmimic.rl.models.musubi_actor_critic import (
    MUSUBI_POLICY_MEAN_METHODS,
    MusubiActorCritic,
)
from instantmimic.rl.normalization import adapt_observation_scaler_state
from instantmimic.utils.policy_mean_contract import register_policy_mean_methods


def command_reuse_network_kwargs(config, runtime_spec, *, checkpoint_path=None):
    if runtime_spec is None:
        raise ValueError(
            "End-to-end command reuse requires an environment runtime spec."
        )
    get_contract = getattr(runtime_spec.env_raw, "get_command_reuse_policy_spec", None)
    if not callable(get_contract):
        raise ValueError(
            "End-to-end command reuse requires a producer observation contract."
        )
    contract = get_contract()
    muscle_spec = runtime_spec.muscle_dynamics_spec
    if muscle_spec is None:
        raise ValueError("End-to-end command reuse requires MUSUBI action control.")
    initialization = config.trainer.get("initialization") or {}
    source = checkpoint_path or initialization.get("checkpoint")
    if not source:
        raise ValueError(
            "End-to-end command reuse requires trainer.initialization.checkpoint."
        )
    source = Path(source).expanduser()
    source_cfg, payload = load_latent_checkpoint(source)
    continuation = checkpoint_path is not None or initialization.get("type") == "resume"
    is_command = source_cfg.env.get("command_policy_mode") == "end_to_end"
    if continuation != is_command:
        expected = (
            "a command checkpoint for resume or play"
            if continuation
            else "a MUSUBI VAE checkpoint for policy_init"
        )
        raise ValueError(f"End-to-end command reuse requires {expected}.")
    indices = contract["deployable_obs_indices"]
    command_dim = contract["command_obs_dim"]
    decoder_spec = load_decoder_spec(
        source_cfg,
        payload,
        policy_obs_indices=indices,
        obs_main_dim=len(indices) + command_dim
        if continuation
        else contract["producer_obs_main_dim"],
        privileged_obs_indices=contract["privileged_obs_indices"],
        muscle_names=contract["muscle_names"],
        torque_dim=runtime_spec.policy_action_dim,
        command_checkpoint=continuation,
    )
    return {
        "deployable_obs_indices": indices,
        "command_obs_dim": command_dim,
        "decoder_spec": decoder_spec,
        "producer_obs_main_dim": contract["producer_obs_main_dim"],
        "low_level_residual_scale": float(
            config.env.get("low_level_residual_scale", 1.0)
        ),
    }


class CommandReuseMusubiActorCritic(MusubiActorCritic):
    """Learn a residual latent command while fine-tuning the prior and decoder."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        deployable_obs_indices: Sequence[int],
        command_obs_dim: int,
        decoder_spec: LatentMusubiDecoderSpec,
        producer_obs_main_dim: int,
        low_level_residual_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__(obs_dim=obs_dim, act_dim=act_dim, **kwargs)
        self.reused_policy_obs_indices = tuple(deployable_obs_indices)
        self.deployable_obs_dim = len(self.reused_policy_obs_indices)
        self.latent_dim = decoder_spec.latent_dim
        self.producer_obs_main_dim = producer_obs_main_dim
        self.low_level_residual_scale = low_level_residual_scale
        if self.obs_main_dim != self.deployable_obs_dim + command_obs_dim:
            raise ValueError(
                "Command observation width must equal deployable plus command width."
            )
        if self._separate_actor_critic:
            raise ValueError(
                "End-to-end MUSUBI command reuse requires models.shared=true."
            )
        self.latent_residual_head = nn.Linear(
            self.value_head.in_features, self.latent_dim
        )
        nn.init.zeros_(self.latent_residual_head.weight)
        nn.init.zeros_(self.latent_residual_head.bias)
        for name, module in decoder_spec.build_modules(
            self.deployable_obs_dim, self.muscle_dynamics_layer.muscle_count
        ).items():
            setattr(self, name, module)
        self.register_buffer(
            "decoder_policy_obs_indices", torch.tensor(self.reused_policy_obs_indices)
        )
        self.register_buffer("decoder_architecture", decoder_spec.architecture_tensor())

    def _actor_features(self, main_obs):
        return self._critic_features(main_obs)

    def _policy_activation_latent(self, features, main_obs=None):
        deployable = main_obs[..., : self.deployable_obs_dim]
        prior = self._mlp_forward(
            self.prior_mu_head, self._mlp_forward(self.prior_trunk, deployable)
        )
        residual = self._mlp_forward(self.latent_residual_head, features)
        latent = prior + self.low_level_residual_scale * residual
        decoded = self._mlp_forward(
            self.actor_trunk, torch.cat((deployable, latent), dim=-1)
        )
        return self._mlp_forward(self.muscle_activation_head, decoded).float()

    def prepare_policy_init(self, payload, current_scaler_state):
        """Validate and return the transferred decoder and scaler state."""
        source_network = payload["network"]
        indices = source_network.get("policy_obs_indices")
        if (
            not isinstance(indices, torch.Tensor)
            or tuple(indices.tolist()) != self.reused_policy_obs_indices
        ):
            raise RuntimeError("MUSUBI decoder policy_obs_indices mismatch.")
        current = self.state_dict()
        reused = {
            key: value
            for key, value in current.items()
            if key.startswith(DECODER_PREFIXES)
        }
        for key, destination in reused.items():
            source = source_network.get(key)
            if (
                not isinstance(source, torch.Tensor)
                or source.shape != destination.shape
            ):
                raise RuntimeError(
                    f"MUSUBI decoder checkpoint tensor mismatch for {key}."
                )
            current[key] = source

        source_scaler = payload.get("obs_scaler", {})
        for key, shape in (
            ("running_mean", (self.producer_obs_main_dim,)),
            ("running_variance", (self.producer_obs_main_dim,)),
            ("current_count", ()),
        ):
            value = source_scaler.get(key)
            if not isinstance(value, torch.Tensor) or value.shape != shape:
                raise RuntimeError(
                    f"MUSUBI decoder observation scaler mismatch for {key}."
                )
            if key not in current_scaler_state:
                raise RuntimeError(
                    "MUSUBI command reuse requires RunningStandardScaler."
                )

        def transfer(destination, source):
            destination[: self.deployable_obs_dim].copy_(
                source.index_select(0, indices.to(device=source.device)).to(destination)
            )

        scaler = adapt_observation_scaler_state(
            checkpoint_state=source_scaler,
            current_state=current_scaler_state,
            transfer=transfer,
        )
        scaler["current_count"] = source_scaler["current_count"]
        return current, scaler


register_policy_mean_methods(
    CommandReuseMusubiActorCritic,
    "command_reuse_musubi",
    MUSUBI_POLICY_MEAN_METHODS,
)
