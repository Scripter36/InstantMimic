from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from freemusco_runtime_fixtures import build_freemusco_run_cfg

import instantmimic.envs.freemusco.tasks  # noqa: F401
from instantmimic.envs.control_pipeline import ControlPayload
from instantmimic.envs.controls.fast_muscle.control import FastMuscleControl
from instantmimic.envs.freemusco.tasks.freemusco_imitation_env import (
    FreemuscoImitationEnv,
)
from instantmimic.envs.snu.tasks.snu_imitation.snu_imitation_env import (
    SNUImitationEnv,
)
from instantmimic.envs.snu.tasks.snu_run.snu_run_env import SNURunEnv
from instantmimic.play.setup import load_playback_checkpoint
from instantmimic.rl.models.musubi_actor_critic import MusubiActorCritic
from instantmimic.rl.ppo.agent import PPOAgent
from instantmimic.rl.runtime import (
    install_musubi_replay_payload,
    load_env_checkpoint_state,
    prepare_musubi_playback_payload,
    sync_agent_action_scales_from_env,
)
from instantmimic.train.metrics import build_training_iteration_scalars
from instantmimic.train.runtime import _load_environment_resume_state


def _make_musubi_env(**action):
    cfg = build_freemusco_run_cfg(
        species="ostrich",
        include_muscle_observation_blocks=False,
        include_heading_frame_body_state_obs=True,
        action_type="torque",
    )
    cfg.action = {
        **cfg.action,
        "type": "musubi",
        "scale": 10.0,
        "adaptive_scale": {"enabled": True, "warmup_updates": 0, "sample_count": 2},
        **action,
    }
    cfg.muscle = {"passive_force": {"env": False, "actor": True}}
    return gym.make("FreeMusco-Run-v0", cfg=cfg).unwrapped


@pytest.fixture
def musubi_env():
    env = _make_musubi_env()
    try:
        yield env
    finally:
        env.close()


def make_agent(env, obs, *, inference_only=False):
    spec = env.get_control_runtime_spec()
    agent = PPOAgent(
        obs_dim=obs.shape[-1],
        act_dim=spec.policy_action_dim,
        num_envs=env.num_envs,
        device="cpu",
        rollouts=2,
        learning_epochs=1,
        mini_batches=1,
        discount_factor=0.99,
        lam=0.95,
        learning_rate=1e-3,
        grad_norm_clip=1.0,
        ratio_clip=0.2,
        value_clip=0.2,
        clip_predicted_values=True,
        entropy_loss_scale=0.0,
        value_loss_scale=1.0,
        kl_threshold=0.0,
        layers=(8,),
        inference_only=inference_only,
        network_cls=MusubiActorCritic,
        network_kwargs={
            "muscle_dynamics_spec": spec.muscle_dynamics_spec,
            "activation_bound_loss_weight": 1.0,
        },
    )
    assert sync_agent_action_scales_from_env(agent, env)
    return agent


def test_musubi_requires_fresh_replay_and_installs_playback_payload(musubi_env):
    env = musubi_env
    obs, _ = env.reset()
    obs = obs["policy"]
    agent = make_agent(env, obs, inference_only=True)
    actions = agent.policy_mean(obs)
    with pytest.raises(RuntimeError, match="fresh torque replay"):
        env._apply_action()
    with pytest.raises(RuntimeError, match="fresh torque replay"):
        env.step(actions)
    with pytest.raises(ValueError, match="activation.*shape"):
        env.set_control_payload(
            ControlPayload("torque", torch.empty_like(actions), actions)
        )
    prepare_musubi_playback_payload(agent, env, obs, actions)
    next_obs, reward, *_ = env.step(actions)
    assert torch.isfinite(next_obs["policy"]).all()
    assert torch.isfinite(reward).all()
    with pytest.raises(RuntimeError, match="fresh torque replay"):
        env.step(actions)


def test_musubi_adaptive_scale_and_training_resume(musubi_env, tmp_path):
    env = musubi_env
    obs, _ = env.reset()
    obs = obs["policy"]
    agent = make_agent(env, obs)
    controller = env.fast_muscle
    old_scale = controller.get_torque_action_scale().clone()
    old_snapshot = controller.get_policy_action_scale_snapshot().mean_scale
    for step in range(agent.rollouts):
        agent.buffer.obs[step].copy_(obs)
        agent.act_into(step)
        install_musubi_replay_payload(agent, env)
        next_obs, reward, terminated, truncated, _ = env.step(
            agent.buffer.actions[step]
        )
        obs = next_obs["policy"]
        agent.buffer.rewards[step, :, 0].copy_(reward)
        agent.buffer.dones[step, :, 0].copy_(terminated | truncated)
    agent.buffer.obs[-1].copy_(obs)
    scaled = agent._scaled_eval_obs(obs)
    context_width = agent.network.obs_context_dim
    torch.testing.assert_close(scaled[:, -context_width:], obs[:, -context_width:])
    losses = agent.update()
    assert torch.isfinite(torch.tensor(losses["policy"]))
    metrics = controller.maybe_update_adaptive_torque_scale(
        agent=agent,
        rollout_obs=agent.buffer.obs[:-1],
    )
    assert metrics["adaptive_torque_scale_update_count"] == 1
    step, frame = build_training_iteration_scalars(
        last_losses={**losses, **metrics},
        agent=agent,
        env_raw=env,
        frames=32,
        update_count=1,
        last_mean_reward=0.0,
        last_mean_episode_timesteps=1,
        timing_rollouts=1,
        physics_time_ns_acc=1,
        update_time_ns_acc=1,
        active_train_seconds=0.1,
        checkpoint_time_seconds=0.0,
    )
    logged = {
        key: value
        for key, value in step.items()
        if key.startswith("Adaptive torque scale / ")
    }
    assert len(logged) == 11
    assert logged["Adaptive torque scale / Update count"] == 1.0
    assert logged["Adaptive torque scale / Sampled states"] == 2.0
    assert all(frame[f"{key} (frames)"] == value for key, value in logged.items())
    produced = {k for k in metrics if k != "adaptive_torque_scale_valid_bounds"}
    assert len(produced) == len(logged)
    new_scale = controller.get_torque_action_scale().clone()
    assert not torch.equal(old_scale, new_scale)
    torch.testing.assert_close(old_snapshot, old_scale.reciprocal())

    checkpoint = tmp_path / "agent.pt"
    torch.save(
        {**agent.state_dict(), "env_state": env.get_checkpoint_state()}, checkpoint
    )
    controller._apply_torque_action_scale_(old_scale)
    resumed = make_agent(env, obs)
    resumed.load(checkpoint)
    assert env.load_checkpoint_state(torch.load(checkpoint)["env_state"])
    assert sync_agent_action_scales_from_env(resumed, env)
    torch.testing.assert_close(controller.get_torque_action_scale(), new_scale)
    torch.testing.assert_close(resumed.policy_mean(obs), agent.policy_mean(obs))
    assert controller._adaptive_torque_scale_schedule_step == 1


def _collect_and_update_scale(env, agent, obs):
    for step in range(agent.rollouts):
        agent.buffer.obs[step].copy_(obs)
        agent.act_into(step)
        install_musubi_replay_payload(agent, env)
        next_obs, reward, terminated, truncated, _ = env.step(
            agent.buffer.actions[step]
        )
        obs = next_obs["policy"]
        agent.buffer.rewards[step, :, 0].copy_(reward)
        agent.buffer.dones[step, :, 0].copy_(terminated | truncated)
    agent.buffer.obs[-1].copy_(obs)
    agent.update()
    controller = env.fast_muscle
    initial = controller.get_torque_action_scale().clone()
    controller.maybe_update_adaptive_torque_scale(
        agent=agent, rollout_obs=agent.buffer.obs[:-1]
    )
    assert not torch.equal(initial, controller.get_torque_action_scale())
    return obs


def _scale_statistics(controller):
    return (
        controller.get_torque_action_scale().clone(),
        controller._adaptive_torque_scale_ema_log.clone(),
        controller._adaptive_torque_scale_last_target.clone(),
        controller._adaptive_torque_scale_schedule_step,
        controller._adaptive_torque_scale_update_count,
    )


def _assert_statistics_equal(actual, expected):
    for value, wanted in zip(actual, expected, strict=True):
        if isinstance(wanted, torch.Tensor):
            torch.testing.assert_close(value, wanted, rtol=0, atol=0)
        else:
            assert value == wanted


def test_adaptive_scale_restores_into_a_fresh_env_and_requires_its_state(
    musubi_env, tmp_path
):
    env = musubi_env
    obs, _ = env.reset()
    agent = make_agent(env, obs["policy"])
    obs = _collect_and_update_scale(env, agent, obs["policy"])
    trained = _scale_statistics(env.fast_muscle)
    payload = {**agent.state_dict(), "env_state": env.get_checkpoint_state()}
    checkpoint = tmp_path / "agent.pt"
    torch.save(payload, checkpoint)

    # A different starting scale, so a restore cannot match by accident.
    fresh = _make_musubi_env(scale=4.0)
    try:
        fresh_obs, _ = fresh.reset()
        controller = fresh.fast_muscle
        initial = _scale_statistics(controller)
        assert not torch.equal(initial[0], trained[0])

        # policy_init keeps the new run's scale and adaptive statistics, through
        # the training entry point and every environment family's loader.
        assert not _load_environment_resume_state(
            env=fresh, checkpoint_path=checkpoint, checkpoint_load_mode="policy_init"
        )
        pipeline = SimpleNamespace(
            load_policy_init_state=lambda state: FastMuscleControl.load_policy_init_state(
                SimpleNamespace(_require_controller=lambda: controller), state
            )
        )
        musubi_spec = SimpleNamespace(action_mode="musubi")
        for loader, owner in (
            (FreemuscoImitationEnv, SimpleNamespace(fast_muscle=controller)),
            (SNUImitationEnv, SimpleNamespace(_control_pipeline=pipeline)),
            (
                SNURunEnv,
                SimpleNamespace(
                    _control_pipeline=pipeline,
                    get_control_runtime_spec=lambda: musubi_spec,
                ),
            ),
        ):
            assert not loader.load_policy_init_state(owner, payload["env_state"])
        _assert_statistics_equal(_scale_statistics(controller), initial)

        player = make_agent(fresh, fresh_obs["policy"], inference_only=True)
        state = load_playback_checkpoint(
            agent=player, env=fresh, checkpoint_path=checkpoint
        )
        assert state.env_state_restored and state.action_scales_synced
        _assert_statistics_equal(_scale_statistics(controller), trained)
        torch.testing.assert_close(
            player.policy_mean(fresh_obs["policy"]),
            agent.policy_mean(fresh_obs["policy"]),
        )

        missing_env_state = tmp_path / "no_env_state.pt"
        torch.save(
            {k: v for k, v in payload.items() if k != "env_state"}, missing_env_state
        )
        missing_musubi = tmp_path / "no_musubi.pt"
        env_state = {k: v for k, v in payload["env_state"].items() if k != "musubi"}
        torch.save({**payload, "env_state": env_state}, missing_musubi)
        for path in (missing_env_state, missing_musubi):
            with pytest.raises(ValueError, match=r"env_state\.musubi"):
                load_env_checkpoint_state(fresh, path)
            with pytest.raises(ValueError, match=r"env_state\.musubi"):
                load_playback_checkpoint(agent=player, env=fresh, checkpoint_path=path)
            with pytest.raises(ValueError, match=r"env_state\.musubi"):
                _load_environment_resume_state(
                    env=fresh, checkpoint_path=path, checkpoint_load_mode="full"
                )
            # Weight-only initialization keeps the new run's own scale.
            assert not _load_environment_resume_state(
                env=fresh, checkpoint_path=path, checkpoint_load_mode="policy_init"
            )
    finally:
        fresh.close()


@pytest.mark.parametrize("clamp_in_env", [False, True])
def test_first_substep_shortcut_applies_the_general_path_torque(clamp_in_env):
    env = _make_musubi_env(
        adaptive_scale={"enabled": False},
        activation={
            "function": "identity",
            "clamp_in_env": clamp_in_env,
        },
    )
    try:
        spec = env.get_control_runtime_spec()
        assert not spec.clamp_mean
        obs, _ = env.reset()
        obs = obs["policy"]
        agent = make_agent(env, obs, inference_only=True)
        head = agent.network.muscle_activation_head
        latent = torch.linspace(-0.5, 1.5, head.out_features)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(latent)
        actions = agent.policy_mean(obs)
        prepare_musubi_playback_payload(agent, env, obs, actions)
        controller = env.fast_muscle
        controller.pre_physics_step(actions)
        controller.apply_action()
        shortcut = controller._qfrc_applied_view.clone()
        controller._musubi_replay_substep_index = 1
        controller.apply_action()
        general = controller._qfrc_applied_view.clone()
        torch.testing.assert_close(shortcut, general)
    finally:
        env.close()
