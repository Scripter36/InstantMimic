"""Sampled latent-MUSUBI playback replays the latent that produced the action."""

from __future__ import annotations

import pytest
import torch
from muscle_warp_fixtures import make_context, make_muscle_spec

from instantmimic.muscle.runtime_specs import MuscleActorRuntimeSpec
from instantmimic.play.stepper import (
    PlaybackGraphRunnerOptions,
    _HeadlessPlaybackGraphRunner,
    _PlaybackVideoStepGraphRunner,
    _policy_sample_and_install_payload_into,
    _policy_sample_eager_into,
)
from instantmimic.rl.models.latent_prior_musubi import LatentPriorMusubiActorCritic
from instantmimic.rl.ppo.agent import PPOAgent

NUM_ENVS = 4


def make_agent(*, musubi: bool = True) -> PPOAgent:
    spec = MuscleActorRuntimeSpec(make_muscle_spec(), 2)
    return PPOAgent(
        obs_dim=4 + spec.layer.dimensions.obs_context_dim,
        act_dim=2,
        num_envs=NUM_ENVS,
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
        inference_only=True,
        **(
            {}
            if not musubi
            else {
                "network_cls": LatentPriorMusubiActorCritic,
                "network_kwargs": musubi_network_kwargs(spec),
            }
        ),
    )


def musubi_network_kwargs(spec) -> dict:
    return {
        "muscle_dynamics_spec": spec,
        "policy_obs_indices": [1, 3],
        "privileged_obs_indices": [0, 2],
        "latent_dim": 2,
        "posterior_hidden_dims": (8,),
        "prior_hidden_dims": (8,),
        "latent_kl_weight": 0.01,
        "latent_posterior_sample_alpha": 1.0,
    }


class PayloadRecorder:
    """Copies each installed payload the way the fast-muscle controller does."""

    def __init__(self) -> None:
        self.activation: torch.Tensor | None = None
        self.delta: torch.Tensor | None = None
        self.installs = 0

    def set_control_payload(self, payload) -> None:
        assert payload.kind == "torque"
        self.activation = payload.activation.detach().clone()
        self.delta = payload.delta_action.detach().clone()
        self.installs += 1


class StepRecorder(PayloadRecorder):
    """Stands in for ``env_raw`` inside the playback graph-runner bodies."""

    def __init__(self) -> None:
        super().__init__()
        self.payload_at_step: tuple[torch.Tensor, torch.Tensor] | None = None

    def step_with_io(self, io, *, use_cuda_graph: bool) -> None:
        assert use_cuda_graph is False
        assert self.activation is not None and self.delta is not None
        self.payload_at_step = (self.activation.clone(), self.delta.clone())
        io.outputs.rewards.zero_()
        io.outputs.terminated.zero_()
        io.outputs.truncated.zero_()


def fix_policy_noise(agent: PPOAgent, monkeypatch) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    action_eps = torch.randn(agent._policy_eps.shape, generator=generator)
    posterior_eps = 2.0 * torch.randn(agent._policy_aux_eps.shape, generator=generator)

    def fill() -> torch.Tensor:
        agent._policy_eps.copy_(action_eps)
        agent._policy_aux_eps.copy_(posterior_eps)
        return agent._policy_eps

    monkeypatch.setattr(agent, "_fill_policy_noise_", fill)
    return action_eps, posterior_eps


def make_observation(agent: PPOAgent) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(5)
    context = make_context(agent.network.muscle_dynamics_layer, batch=NUM_ENVS)
    return torch.cat((torch.randn(NUM_ENVS, 4), context), dim=-1), context


def sampled_reference(agent, obs, action_eps, posterior_eps):
    scaled = torch.empty_like(obs)
    agent._obs_scale_eval_into_fn(obs, scaled)
    actions = torch.empty(NUM_ENVS, 2)
    log_probs = torch.empty(NUM_ENVS, 1)
    values = torch.empty_like(log_probs)
    activation = torch.empty(NUM_ENVS, agent.network.muscle_dynamics_layer.muscle_count)
    delta = torch.empty_like(actions)
    with torch.no_grad():
        agent.network.act_into(
            scaled,
            actions,
            log_probs,
            values,
            action_eps,
            policy_aux=posterior_eps,
            out_muscle_replay_activation=activation,
            out_muscle_replay_delta=delta,
        )
    return actions, activation, delta


def applied_torque(layer, activation, delta, context):
    """Torque a controller substep applies from an installed replay payload."""
    return (
        layer.torque_from_activation(activation, context, clamp_activation=False)
        + delta
    )


def test_sampled_playback_installs_the_payload_of_the_sampled_latent(monkeypatch):
    agent = make_agent()
    layer = agent.network.muscle_dynamics_layer
    action_eps, posterior_eps = fix_policy_noise(agent, monkeypatch)
    obs, context = make_observation(agent)
    env = PayloadRecorder()
    actions = torch.empty(NUM_ENVS, 2)
    log_probs = torch.empty(NUM_ENVS, 1)
    values = torch.empty_like(log_probs)

    _policy_sample_and_install_payload_into(agent, env, obs, actions, log_probs, values)

    expected_actions, expected_activation, expected_delta = sampled_reference(
        agent, obs, action_eps, posterior_eps
    )
    assert env.installs == 1
    torch.testing.assert_close(actions, expected_actions, rtol=0, atol=0)
    torch.testing.assert_close(env.activation, expected_activation, rtol=0, atol=0)
    torch.testing.assert_close(env.delta, expected_delta, rtol=0, atol=0)

    # The first substep sees the observed geometry, a later substep a moved one.
    moved = context.clone()
    moved[:, 3:6] = torch.tensor([0.6, 0.8, 0.0])
    for geometry in (context, moved):
        torch.testing.assert_close(
            applied_torque(layer, env.activation, env.delta, geometry),
            applied_torque(layer, expected_activation, expected_delta, geometry),
        )
    torch.testing.assert_close(
        applied_torque(layer, env.activation, env.delta, context), expected_actions
    )

    # The moved geometry discriminates: a replay reconstructed from the action
    # alone matches at the observed geometry but not after the body moves.
    rebuilt_activation, rebuilt_delta = agent.musubi_substep_replay_from_actions(
        obs, actions
    )
    torch.testing.assert_close(
        applied_torque(layer, rebuilt_activation, rebuilt_delta, context),
        expected_actions,
    )
    assert not torch.allclose(
        applied_torque(layer, rebuilt_activation, rebuilt_delta, moved),
        applied_torque(layer, expected_activation, expected_delta, moved),
        atol=1e-4,
    )


@pytest.mark.parametrize("runner_cls", ["headless", "video"])
def test_playback_graph_bodies_step_with_the_sampled_payload(monkeypatch, runner_cls):
    agent = make_agent()
    action_eps, posterior_eps = fix_policy_noise(agent, monkeypatch)
    obs, _ = make_observation(agent)
    env = StepRecorder()
    agent_actions = torch.empty(NUM_ENVS, 2)
    options = PlaybackGraphRunnerOptions(
        env=env,
        env_raw=env,
        agent=agent,
        device=torch.device("cpu"),
        obs_policy=obs.clone(),
        agent_actions=agent_actions,
        env_actions=agent_actions,
        play_torch_stream=None,
        play_wp_stream=None,
        stochastic_play=True,
    )
    if runner_cls == "headless":
        runner = _HeadlessPlaybackGraphRunner(options)
        step_body = runner._step_graph_ops
    else:
        runner = _PlaybackVideoStepGraphRunner(
            options, compiled_playback_policy={}, tracking_metrics_runner=None
        )
        step_body = runner._device_step_ops

    step_body()

    expected_actions, expected_activation, expected_delta = sampled_reference(
        agent, obs, action_eps, posterior_eps
    )
    assert env.installs == 1
    torch.testing.assert_close(agent_actions, expected_actions, rtol=0, atol=0)
    activation, delta = env.payload_at_step
    torch.testing.assert_close(activation, expected_activation, rtol=0, atol=0)
    torch.testing.assert_close(delta, expected_delta, rtol=0, atol=0)


def test_eager_sampling_of_other_policies_keeps_the_agent_act_stream(monkeypatch):
    agent = make_agent(musubi=False)
    obs = torch.randn(NUM_ENVS, agent.obs_dim)
    env = PayloadRecorder()
    actions = torch.empty(NUM_ENVS, 2)
    buffers = (torch.empty(NUM_ENVS, 1), torch.empty(NUM_ENVS, 1))
    calls = []
    act = agent.act
    monkeypatch.setattr(agent, "act", lambda o: calls.append("act") or act(o))
    # On CUDA the preallocated noise buffers use a Warp RNG, not Torch's stream.
    monkeypatch.setattr(
        agent, "_fill_policy_noise_", lambda: calls.append("buffer noise")
    )

    torch.manual_seed(23)
    _policy_sample_eager_into(agent, env, obs, actions, *buffers)
    after_playback = torch.get_rng_state()
    assert calls == ["act"]
    monkeypatch.undo()
    torch.manual_seed(23)
    expected, _, _ = agent.act(obs)

    torch.testing.assert_close(actions, expected, rtol=0, atol=0)
    assert torch.equal(after_playback, torch.get_rng_state())
    assert env.installs == 0


def test_eager_sampling_of_musubi_installs_the_sampled_payload(monkeypatch):
    agent = make_agent()
    action_eps, posterior_eps = fix_policy_noise(agent, monkeypatch)
    obs, _ = make_observation(agent)
    env = PayloadRecorder()
    actions = torch.empty(NUM_ENVS, 2)

    _policy_sample_eager_into(
        agent, env, obs, actions, torch.empty(NUM_ENVS, 1), torch.empty(NUM_ENVS, 1)
    )

    expected_actions, expected_activation, expected_delta = sampled_reference(
        agent, obs, action_eps, posterior_eps
    )
    assert env.installs == 1
    torch.testing.assert_close(actions, expected_actions, rtol=0, atol=0)
    torch.testing.assert_close(env.activation, expected_activation, rtol=0, atol=0)
    torch.testing.assert_close(env.delta, expected_delta, rtol=0, atol=0)
