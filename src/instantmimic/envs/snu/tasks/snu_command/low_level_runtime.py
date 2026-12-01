from __future__ import annotations

import torch

from instantmimic.envs.command.latent_low_level_state import LatentLowLevelState
from instantmimic.envs.config_access import get_block, get_value
from instantmimic.envs.snu.tasks.snu_imitation.snu_imitation_env import SNUImitationEnv
from instantmimic.inference.latent_musubi import FrozenLatentActivationAdapter
from instantmimic.rl.ppo.latent_prior import FrozenLatentPolicyAdapter


def initialize_low_level_policy(env) -> None:
    action = get_block(env.cfg, "action")
    action_type = get_value(action, "type")
    if action_type not in {"ctrl", "activation"}:
        raise ValueError(
            "Frozen humanoid command control requires action.type=ctrl or activation"
        )
    if bool(get_value(action, "use_reference", False)):
        raise ValueError(
            "Frozen downstream control requires action.use_reference=false"
        )
    scale = float(get_value(action, "scale", 1.0))
    if scale <= 0:
        raise ValueError("Frozen command control requires a positive action scale")
    spec = env.get_latent_prior_obs_spec()
    indices = torch.tensor(
        spec["policy_obs_indices"], device=env.device, dtype=torch.long
    )
    obs_dim = int(spec["obs_main_dim"])
    if action_type == "activation":
        act_dim = env.fast_muscle.policy_action_dim
        adapter = FrozenLatentActivationAdapter.from_checkpoint(
            checkpoint_path=env.cfg.low_level_checkpoint,
            device=env.device,
            muscle_names=env.fast_muscle.get_mechanics_view().muscle_names,
            runtime_obs_spec=spec,
        )
    else:
        act_dim = int(env.model.nu)
        adapter = FrozenLatentPolicyAdapter.from_checkpoint(
            checkpoint_path=env.cfg.low_level_checkpoint,
            device=env.device,
            obs_dim=obs_dim,
            act_dim=act_dim,
            runtime_obs_spec=spec,
        )
    env.cfg.low_level_action_space = act_dim
    latent_dim = adapter.latent_dim
    append_prior = env._append_prior_to_policy_observation
    policy_dim = (
        len(spec["policy_obs_indices"]) + 4 + (latent_dim if append_prior else 0)
    )

    def zeros(width):
        return torch.zeros(
            (env.num_envs, width), device=env.device, dtype=torch.float32
        )

    low_obs = zeros(obs_dim)
    state = LatentLowLevelState(
        action_scale=scale,
        observation_spec=spec,
        deployable_observation_indices=indices,
        append_prior_to_policy_observation=append_prior,
        residual_scale=float(env.cfg.low_level_residual_scale),
        observation_buffer=low_obs,
        environment_action_buffer=zeros(act_dim),
        adapter=adapter,
        latent_action_buffer=zeros(latent_dim),
        previous_latent_action_buffer=zeros(latent_dim),
        prior_latent_buffer=zeros(latent_dim),
        total_latent_buffer=zeros(latent_dim),
        command_dim=4,
        policy_observation_dim=policy_dim,
        command_observation_buffer=zeros(4),
        observation_mapping={"policy": low_obs},
    )
    env.latent_low_level_state = state
    env.cfg.action_space = latent_dim
    env.obs_buf = {"policy": zeros(policy_dim)}
    env._obs_buf = env.obs_buf["policy"]
    env.finalize_derived_spaces(
        observation_spec=policy_dim, action_spec=latent_dim, observations=env.obs_buf
    )
    if action_type == "ctrl":
        env.actions = state.environment_action_buffer


def refresh_low_level_obs(env) -> None:
    with env.bind_observation_outputs(env.latent_low_level_state.observation_mapping):
        SNUImitationEnv._get_observations(env)


def capture_previous_latent_action(env) -> None:
    state = env.latent_low_level_state
    state.previous_latent_action_buffer.copy_(state.latent_action_buffer)


def apply_latent_action(env, actions: torch.Tensor) -> None:
    state = env.latent_low_level_state
    refresh_low_level_obs(env)
    decoded = state.decode(actions)
    if get_value(env.cfg.action, "type") == "activation":
        env._control_pipeline.pre_physics_step(decoded)
    else:
        decoded.clamp_(-1.0 / state.action_scale, 1.0 / state.action_scale)
        decoded.mul_(state.action_scale)
        env.ref_frame_idx += 1
