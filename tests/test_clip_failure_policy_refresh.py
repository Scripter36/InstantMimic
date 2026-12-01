"""Repeated clip evaluation must execute the newly loaded checkpoint policy."""

from types import SimpleNamespace

import pytest
import torch

from instantmimic.rl.ppo.agent import PPOAgent
from instantmimic.train.benchmark_runner import _BenchmarkPolicyRunner
from instantmimic.train.clip_failure_benchmark import ClipFailureBenchmarkRunner


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
def test_reused_analysis_runtime_refreshes_the_frozen_policy_after_load(
    tmp_path, device
):
    agent = PPOAgent(
        obs_dim=5,
        act_dim=2,
        num_envs=2,
        device=device,
        rollouts=2,
        learning_epochs=1,
        mini_batches=1,
        discount_factor=0.99,
        lam=0.95,
        learning_rate=0.001,
        grad_norm_clip=1.0,
        ratio_clip=0.2,
        value_clip=0.2,
        clip_predicted_values=True,
        entropy_loss_scale=0.0,
        value_loss_scale=1.0,
        kl_threshold=0.0,
        layers=(4,),
        squash_actions=False,
        state_preprocessor="RunningStandardScaler",
        value_preprocessor=None,
    )
    with torch.no_grad():
        agent.network.policy_head.weight.zero_()
        agent.network.policy_head.bias.fill_(1.0)
    policy_runner = _BenchmarkPolicyRunner(
        agent=agent,
        device=torch.device(device),
        obs_dim=5,
        batch_size=2,
        compile_enabled=False,
        compile_mode="default",
        use_cuda_graph=device == "cuda",
    )
    snapshot = policy_runner._preallocated_policy
    assert snapshot is not None
    obs = torch.zeros(2, 5, device=device)
    actions = torch.empty(2, 2, device=device)
    snapshot.policy_mean_into(obs, actions)
    torch.testing.assert_close(actions, torch.ones_like(actions))
    with torch.no_grad():
        agent.network.policy_head.bias.fill_(2.0)
    checkpoint = tmp_path / "next_agent.pt"
    torch.save(agent.state_dict(), checkpoint)
    with torch.no_grad():
        agent.network.policy_head.bias.fill_(1.0)
    runtime = SimpleNamespace(
        agent=agent, env_raw=object(), policy_runner=policy_runner
    )
    runner = ClipFailureBenchmarkRunner.__new__(ClipFailureBenchmarkRunner)
    runner._runtime = runtime
    runner._ensure_runtime(checkpoint)
    snapshot.policy_mean_into(obs, actions)
    torch.testing.assert_close(actions, torch.full_like(actions, 2.0))

    # The ordinary runner may use a separate full-policy CUDA graph snapshot.
    policy_runner.policy_mean_into(obs, actions)
    torch.testing.assert_close(actions, torch.full_like(actions, 2.0))


def _direct_env_stub(act_dim):
    from instantmimic.envs.control_pipeline import make_direct_control_runtime_spec

    spec = make_direct_control_runtime_spec(action_dim=act_dim, action_mode="direct")
    return SimpleNamespace(get_control_runtime_spec=lambda: spec)


def test_reloading_an_analysis_runtime_scores_each_loaded_checkpoint(tmp_path):
    from instantmimic.train.clip_failure_analysis import (
        reload_analysis_runtime_checkpoint,
    )

    agent = PPOAgent(
        obs_dim=5,
        act_dim=2,
        num_envs=2,
        device="cpu",
        rollouts=2,
        learning_epochs=1,
        mini_batches=1,
        discount_factor=0.99,
        lam=0.95,
        learning_rate=0.001,
        grad_norm_clip=1.0,
        ratio_clip=0.2,
        value_clip=0.2,
        clip_predicted_values=True,
        entropy_loss_scale=0.0,
        value_loss_scale=1.0,
        kl_threshold=0.0,
        layers=(4,),
        state_preprocessor="RunningStandardScaler",
        value_preprocessor=None,
    )
    checkpoints = {}
    for bias in (1.0, 2.0):
        with torch.no_grad():
            agent.network.policy_head.weight.zero_()
            agent.network.policy_head.bias.fill_(bias)
        agent.obs_scaler.update_stats(torch.randn(16, 5) * bias)
        checkpoints[bias] = tmp_path / f"run_{bias}" / "checkpoints" / "agent.pt"
        checkpoints[bias].parent.mkdir(parents=True)
        torch.save(agent.state_dict(), checkpoints[bias])
    agent.load(checkpoints[1.0])
    policy_runner = _BenchmarkPolicyRunner(
        agent=agent,
        device=torch.device("cpu"),
        obs_dim=5,
        batch_size=2,
        compile_enabled=False,
        compile_mode="default",
        use_cuda_graph=False,
    )
    assert policy_runner.supports_preallocated_policy_mean
    assert policy_runner._complete_policy_snapshot is not None
    runtime = SimpleNamespace(
        agent=agent,
        env_raw=_direct_env_stub(2),
        policy_runner=policy_runner,
        checkpoint_path=checkpoints[1.0],
        run_log_dir=tmp_path,
    )
    obs = torch.randn(2, 5)
    actions = torch.empty(2, 2)
    for bias in (2.0, 1.0):
        reload_analysis_runtime_checkpoint(runtime, checkpoints[bias])
        assert runtime.checkpoint_path == checkpoints[bias].resolve()
        for require_preallocated in (False, True):
            policy_runner.policy_mean_into(
                obs, actions, require_preallocated=require_preallocated
            )
            torch.testing.assert_close(actions, torch.full_like(actions, bias))


def test_reloading_a_musubi_analysis_runtime_replays_the_loaded_policy(tmp_path):
    from test_musubi_replay import _make_musubi_env, make_agent

    from instantmimic.rl.runtime import prepare_musubi_playback_payload
    from instantmimic.train.clip_failure_analysis import (
        reload_analysis_runtime_checkpoint,
    )

    class PayloadRecorder:
        def set_control_payload(self, payload):
            self.payload = (payload.activation.clone(), payload.delta_action.clone())

    env = _make_musubi_env()
    try:
        obs = env.reset()[0]["policy"]
        agent = make_agent(env, obs)
        checkpoints = []
        for bias in (0.2, 0.7):
            with torch.no_grad():
                agent.network.muscle_activation_head.bias.fill_(bias)
            path = tmp_path / f"run_{bias}" / "checkpoints" / "agent.pt"
            path.parent.mkdir(parents=True)
            torch.save(
                {**agent.state_dict(), "env_state": env.get_checkpoint_state()}, path
            )
            checkpoints.append(path)
        policy_runner = _BenchmarkPolicyRunner(
            agent=agent,
            device=torch.device("cpu"),
            obs_dim=obs.shape[-1],
            batch_size=obs.shape[0],
            compile_enabled=False,
            compile_mode="default",
            use_cuda_graph=False,
        )
        runtime = SimpleNamespace(
            agent=agent,
            env_raw=env,
            policy_runner=policy_runner,
            checkpoint_path=checkpoints[1],
            run_log_dir=tmp_path,
        )
        means = []
        for path in checkpoints:
            reload_analysis_runtime_checkpoint(runtime, path)
            expected = torch.empty(obs.shape[0], agent.act_dim)
            actual = torch.empty_like(expected)
            agent.policy_mean_into(obs, expected)
            policy_runner.policy_mean_into(obs, actual)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            playback, analysis = PayloadRecorder(), PayloadRecorder()
            prepare_musubi_playback_payload(agent, playback, obs, expected)
            policy_runner.install_musubi_replay_payload(analysis, obs, actual)
            for installed, reference in zip(
                analysis.payload, playback.payload, strict=True
            ):
                torch.testing.assert_close(installed, reference, rtol=0, atol=0)
            means.append(actual.clone())
        assert not torch.equal(means[0], means[1])
    finally:
        env.close()
