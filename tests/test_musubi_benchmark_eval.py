"""Benchmark eval certifies MUSUBI policies and replays their frozen mean."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from muscle_warp_fixtures import make_context, make_muscle_spec

from instantmimic.muscle.runtime_specs import MuscleActorRuntimeSpec
from instantmimic.rl.models.latent_prior_musubi import LatentPriorMusubiActorCritic
from instantmimic.rl.models.musubi_actor_critic import MusubiActorCritic
from instantmimic.rl.ppo.agent import PPOAgent
from instantmimic.rl.ppo.command_reuse_musubi import CommandReuseMusubiActorCritic
from instantmimic.rl.runtime import prepare_musubi_playback_payload
from instantmimic.train import benchmark_runner as benchmark
from instantmimic.utils.policy_mean_contract import matches_policy_mean_methods

NUM_ENVS = 4
MAIN_DIM = 4


def _network_kwargs(network_cls, spec) -> dict:
    kwargs = {"muscle_dynamics_spec": spec}
    if network_cls is LatentPriorMusubiActorCritic:
        kwargs.update(
            policy_obs_indices=[1, 3],
            privileged_obs_indices=[0, 2],
            latent_dim=2,
            posterior_hidden_dims=(8,),
            prior_hidden_dims=(8,),
            latent_kl_weight=0.01,
            latent_posterior_sample_alpha=1.0,
        )
    return kwargs


def make_agent(network_cls=MusubiActorCritic) -> PPOAgent:
    torch.manual_seed(31)
    spec = MuscleActorRuntimeSpec(make_muscle_spec(), 2)
    agent = PPOAgent(
        obs_dim=MAIN_DIM + spec.layer.dimensions.obs_context_dim,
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
        network_cls=network_cls,
        network_kwargs=_network_kwargs(network_cls, spec),
    )
    agent.obs_scaler.update_stats(torch.randn(32, MAIN_DIM) * 1.5 + 0.25)
    with torch.no_grad():
        agent.network.muscle_activation_head.bias.fill_(0.4)
        agent.network.action_mean_scale.copy_(torch.tensor([0.6, 1.4]))
    return agent


def make_observation(agent: PPOAgent) -> torch.Tensor:
    context = make_context(agent.network.muscle_dynamics_layer, batch=NUM_ENVS)
    return torch.cat((torch.randn(NUM_ENVS, MAIN_DIM), context), dim=-1)


def make_runner(agent: PPOAgent) -> benchmark._BenchmarkPolicyRunner:
    return benchmark._BenchmarkPolicyRunner(
        agent=agent,
        device=torch.device("cpu"),
        obs_dim=agent.obs_dim,
        batch_size=NUM_ENVS,
        compile_enabled=False,
        compile_mode="default",
        use_cuda_graph=False,
    )


class PayloadRecorder:
    """Keeps the installed tensors the way a reference-holding env would."""

    def __init__(self) -> None:
        self.payloads: list[tuple[torch.Tensor, torch.Tensor]] = []

    def set_control_payload(self, payload) -> None:
        assert payload.kind == "torque"
        self.payloads.append((payload.activation, payload.delta_action))


MUSUBI_NETWORKS = [MusubiActorCritic, LatentPriorMusubiActorCritic]


@pytest.mark.parametrize("network_cls", MUSUBI_NETWORKS)
def test_owned_musubi_policies_are_certified_for_the_complete_snapshot(network_cls):
    agent = make_agent(network_cls)
    assert benchmark._owned_policy_mean_matches(agent, agent.network)
    # The native FP32 head snapshot computes no muscle torque.
    assert not benchmark._native_policy_snapshot_matches(agent, agent.network)
    runner = make_runner(agent)
    assert runner._complete_policy_snapshot is not None
    assert not runner.supports_preallocated_policy_mean

    # Capability selection uses device metadata only; CUDA is never started.
    runner._device = torch.device("cuda")
    eval_runner = benchmark.RolloutBenchmarkRunner.__new__(
        benchmark.RolloutBenchmarkRunner
    )
    eval_runner._use_cuda_graph = True
    eval_runner._device = torch.device("cuda")
    eval_runner._torch_stream, eval_runner._wp_stream = object(), object()
    eval_runner._policy_runner = runner
    env = SimpleNamespace(reset_into=lambda *a: None, step_with_io=lambda *a: None)
    assert runner.can_capture_complete_policy_mean
    assert eval_runner._captured_eval_supported(env, env.step_with_io)
    assert not torch.cuda.is_initialized()


def test_command_reuse_musubi_registers_its_own_policy_mean_role():
    network = CommandReuseMusubiActorCritic.__new__(CommandReuseMusubiActorCritic)
    assert matches_policy_mean_methods(network, "command_reuse_musubi")
    # Its replaced feature and latent methods are not the base MUSUBI contract.
    assert not matches_policy_mean_methods(network, "musubi_actor_critic")


def test_musubi_roles_do_not_certify_other_or_modified_policies():
    agent = make_agent()
    network = agent.network
    assert not matches_policy_mean_methods(network, "actor_critic")
    assert not matches_policy_mean_methods(network, "latent_prior")

    handle = network.muscle_activation_head.register_forward_hook(lambda *_: None)
    try:
        assert not benchmark._owned_policy_mean_matches(agent, network)
    finally:
        handle.remove()
    assert benchmark._owned_policy_mean_matches(agent, network)

    layer = network.muscle_dynamics_layer
    original = layer.torque_from_activation
    layer.torque_from_activation = lambda *args, **kwargs: original(*args, **kwargs)
    try:
        assert not benchmark._owned_policy_mean_matches(agent, network)
    finally:
        del layer.torque_from_activation
    assert benchmark._owned_policy_mean_matches(agent, network)

    class ShiftedMusubi(MusubiActorCritic):
        def policy_mean_into(self, obs, out_actions):
            super().policy_mean_into(obs, out_actions)
            out_actions.add_(0.25)

    agent.network.__class__ = ShiftedMusubi
    try:
        assert not benchmark._owned_policy_mean_matches(agent, agent.network)
        runner = make_runner(agent)
        assert runner._complete_policy_snapshot is None
        runner._device = torch.device("cuda")
        assert not runner.can_capture_complete_policy_mean
    finally:
        agent.network.__class__ = MusubiActorCritic
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("network_cls", MUSUBI_NETWORKS)
def test_eval_mean_and_replay_match_playback_into_runner_buffers(network_cls):
    agent = make_agent(network_cls)
    runner = make_runner(agent)
    obs = make_observation(agent)
    expected, actual = torch.empty(NUM_ENVS, 2), torch.empty(NUM_ENVS, 2)
    agent.policy_mean_into(obs, expected)
    runner.policy_mean_into(obs, actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    playback, eval_env = PayloadRecorder(), PayloadRecorder()
    prepare_musubi_playback_payload(agent, playback, obs, expected)
    for _ in range(2):
        runner.install_musubi_replay_payload(eval_env, obs, actual)
    (playback_activation, playback_delta) = playback.payloads[0]
    first, second = eval_env.payloads
    for activation, delta in (first, second):
        torch.testing.assert_close(activation, playback_activation, rtol=0, atol=0)
        torch.testing.assert_close(delta, playback_delta, rtol=0, atol=0)
    # Every step installs the same persistent runner buffers, never a new tensor.
    assert [t.data_ptr() for t in first] == [t.data_ptr() for t in second]
    assert [t.data_ptr() for t in first] == [
        t.data_ptr() for t in runner._musubi_replay
    ]
    # The deterministic mean is replayed without a residual.
    torch.testing.assert_close(second[1], torch.zeros_like(second[1]))


def test_runner_without_musubi_actor_installs_no_payload():
    agent = make_agent()
    agent._musubi_replay_activation = None
    runner = make_runner(agent)
    assert runner._musubi_replay is None
    env = PayloadRecorder()
    obs = make_observation(agent)
    runner.install_musubi_replay_payload(env, obs, torch.zeros(NUM_ENVS, 2))
    assert env.payloads == []


@pytest.mark.parametrize("network_cls", MUSUBI_NETWORKS)
def test_snapshot_follows_the_adaptive_scale_only_after_refresh(network_cls):
    agent = make_agent(network_cls)
    runner = make_runner(agent)
    snapshot = runner._complete_policy_snapshot
    assert snapshot is not None
    scale_ptr = snapshot.network.action_mean_scale.data_ptr()
    obs = make_observation(agent)
    before, actual, updated = (torch.empty(NUM_ENVS, 2) for _ in range(3))
    agent.policy_mean_into(obs, before)

    # Adaptive torque scale writes the actor's bound buffer in place.
    torch.index_select(
        torch.tensor([2.0, 0.25, 3.0]),
        0,
        torch.tensor([0, 1]),
        out=agent.network.action_mean_scale,
    )
    agent.policy_mean_into(obs, updated)
    assert not torch.equal(updated, before)

    # Between refreshes the frozen policy keeps the version it was given.
    runner.policy_mean_into(obs, actual)
    torch.testing.assert_close(actual, before, rtol=0, atol=0)

    runner.refresh_preallocated_policy_state()
    runner.policy_mean_into(obs, actual)
    torch.testing.assert_close(actual, updated, rtol=0, atol=0)
    assert snapshot.network.action_mean_scale.data_ptr() == scale_ptr

    playback, eval_env = PayloadRecorder(), PayloadRecorder()
    shifted = updated + 0.125
    prepare_musubi_playback_payload(agent, playback, obs, shifted)
    runner.install_musubi_replay_payload(eval_env, obs, shifted)
    for expected, actual_payload in zip(
        playback.payloads[0], eval_env.payloads[0], strict=True
    ):
        torch.testing.assert_close(actual_payload, expected, rtol=0, atol=0)
    torch.testing.assert_close(eval_env.payloads[0][1], torch.full_like(shifted, 0.125))


def test_snapshot_of_a_loaded_runtime_actor_shares_kernels_and_steps_the_env():
    import warp as wp
    from test_musubi_replay import _make_musubi_env
    from test_musubi_replay import make_agent as make_runtime_agent

    env = _make_musubi_env()
    try:
        obs = env.reset()[0]["policy"]
        agent = make_runtime_agent(env, obs, inference_only=True)
        expected = torch.empty(obs.shape[0], agent.act_dim)
        # Load the layer's specialized Warp kernels before the snapshot copy.
        agent.policy_mean_into(obs, expected)
        runner = benchmark._BenchmarkPolicyRunner(
            agent=agent,
            device=torch.device("cpu"),
            obs_dim=obs.shape[-1],
            batch_size=obs.shape[0],
            compile_enabled=False,
            compile_mode="default",
            use_cuda_graph=False,
        )
        snapshot = runner._complete_policy_snapshot
        assert snapshot is not None
        layer = agent.network.muscle_dynamics_layer
        copied = snapshot.network.muscle_dynamics_layer
        kernels = [
            name for name, value in vars(layer).items() if isinstance(value, wp.Kernel)
        ]
        assert kernels
        assert all(getattr(copied, name) is getattr(layer, name) for name in kernels)
        wrapping = copied._waypoint_wrapping
        assert wrapping.count
        assert wrapping.point_arc.ptr == wrapping.point_arc_tensor.data_ptr()
        assert (
            wrapping.point_arc_tensor.data_ptr()
            != layer._waypoint_wrapping.point_arc_tensor.data_ptr()
        )

        actual = torch.empty_like(expected)
        runner.policy_mean_into(obs, actual)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        playback = PayloadRecorder()
        prepare_musubi_playback_payload(agent, playback, obs, expected)
        runner.install_musubi_replay_payload(env, obs, actual)
        for installed, reference in zip(
            runner._musubi_replay, playback.payloads[0], strict=True
        ):
            torch.testing.assert_close(installed, reference, rtol=0, atol=0)
        _, reward, *_ = env.step(actual)
        assert torch.isfinite(reward).all()
    finally:
        env.close()
