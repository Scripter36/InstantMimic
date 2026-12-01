"""Numerical and lifecycle contracts for the optimized PPO paths."""

from types import SimpleNamespace

import pytest
import torch

from instantmimic.rl.models.actor_critic import ActorCritic
from instantmimic.rl.models.actor_critic_shared import fused_linear_pair
from instantmimic.rl.optimizers import (
    HybridMuonAdamW,
    optimizer_step_parallel_muon_if_finite,
    parallel_muon_branch_count,
    prepare_optimizer_state,
)
from instantmimic.rl.ppo.agent import PPOAgent
from instantmimic.rl.ppo.latent_prior import LatentPriorActorCritic
from instantmimic.train.rollout import EpisodeTotals
from instantmimic.train.runtime import (
    _AsyncEpisodeTotalsReader,
    _can_prelaunch_next_rollout,
)
from instantmimic.utils.cuda_device_tuning import (
    CudaDeviceProfile,
    should_force_template_epilogue_fusion,
)
from instantmimic.utils.network_precision import configure_ieee_float32_precision
from instantmimic.utils.torch_warp_capture import suspend_gc_for_cuda_graph_capture


def _latent(*, full_obs_critic: bool) -> LatentPriorActorCritic:
    return LatentPriorActorCritic(
        obs_dim=8,
        act_dim=3,
        layers=(8,),
        policy_obs_indices=(0, 1, 5, 6),
        privileged_obs_indices=(2, 3, 4, 7),
        latent_dim=4,
        posterior_hidden_dims=(8,),
        prior_hidden_dims=(8,),
        latent_kl_weight=0.2,
        latent_ar1_weight=0.3,
        latent_posterior_sample_alpha=0.5,
        use_full_obs_critic=full_obs_critic,
    )


@pytest.mark.parametrize("network", ["shared", "asymmetric", "latent"])
def test_critic_only_bootstrap_keeps_collection_values_without_the_actor(network):
    if network == "latent":
        model = _latent(full_obs_critic=True)
        policy_aux = torch.randn(7, 4)
    else:
        asymmetric = (
            {"actor_obs_dim": 3, "critic_obs_dim": 5, "separate": True}
            if network == "asymmetric"
            else {}
        )
        model = ActorCritic(8, 3, layers=(8,), **asymmetric)
        policy_aux = None
    obs, eps = torch.randn(7, 8), torch.randn(7, 3)
    actions, logs, values = torch.empty_like(eps), torch.empty(7, 1), torch.empty(7, 1)
    with torch.no_grad():
        model.act_into(obs, actions, logs, values, eps, policy_aux=policy_aux)
        hook = model.policy_head.register_forward_hook(
            lambda *_: pytest.fail("Critic-only bootstrap executed the policy head")
        )
        try:
            assert model.supports_critic_only_bootstrap
            bootstrap = torch.empty_like(values)
            model.critic_values_into(obs, bootstrap)
        finally:
            hook.remove()
    torch.testing.assert_close(bootstrap, values)
    assert not _latent(full_obs_critic=False).supports_critic_only_bootstrap


def test_fused_sibling_heads_match_outputs_and_gradients_and_preserve_hooks():
    first, second = torch.nn.Linear(5, 3), torch.nn.Linear(5, 4)
    inputs = torch.randn(6, 5, requires_grad=True)
    arguments = (inputs, *first.parameters(), *second.parameters())
    expected = (first(inputs), second(inputs))
    expected_grads = torch.autograd.grad(
        sum(x.square().sum() for x in expected), arguments
    )
    actual = fused_linear_pair(inputs, first, second)
    actual_grads = torch.autograd.grad(sum(x.square().sum() for x in actual), arguments)
    for result, reference in zip(
        (*actual, *actual_grads), (*expected, *expected_grads), strict=True
    ):
        torch.testing.assert_close(result, reference)
    with torch.no_grad():
        hook = second.register_forward_hook(lambda _, _inputs, output: output + 2)
        try:
            _, hooked = fused_linear_pair(inputs, first, second)
            torch.testing.assert_close(hooked, expected[1] + 2)
        finally:
            hook.remove()


def test_latent_auxiliary_update_reuses_posterior_and_gathers_permuted_endpoint():
    model = _latent(full_obs_critic=True)
    obs, next_obs, actions = torch.randn(6, 8), torch.randn(6, 8), torch.randn(6, 3)
    indices = torch.tensor([3, 5, 0, 1, 4, 2], dtype=torch.int32)
    dones = torch.tensor([0, 0, 1, 0, 1, 0])
    eps = torch.randn(6, 4)
    expected = model.evaluate_with_aux_losses_and_std_stats(
        obs, actions, policy_aux=eps
    )
    ar1 = model.transition_aux_regularization_loss(obs, next_obs[indices], dones)
    calls = []
    hook = model.posterior_trunk.register_forward_hook(lambda *_: calls.append(1))
    try:
        actual = model.evaluate_with_aux_and_transition_losses_and_std_stats(
            obs, actions, next_obs, dones, next_obs_indices=indices, policy_aux=eps
        )
    finally:
        hook.remove()
    assert len(calls) == 2
    for result, reference in zip(actual, (*expected, ar1), strict=True):
        torch.testing.assert_close(result, reference)


def test_parallel_optimizer_cpu_fallback_preserves_state_on_skip():
    matrices = [
        torch.nn.Parameter(torch.randn(*shape)) for shape in ((3, 4), (3, 4), (4, 4))
    ]
    vector = torch.nn.Parameter(torch.randn(4))
    optimizer = HybridMuonAdamW(
        muon_params=matrices,
        adamw_params=[vector],
        muon_kwargs={"lr": 0.01, "compile_ns": False},
        adamw_kwargs={"lr": 0.01},
    )
    prepare_optimizer_state(optimizer, capturable=False)
    assert parallel_muon_branch_count(optimizer) == 3
    for param in (*matrices, vector):
        param.grad = torch.full_like(param, 0.2)
    optimizer_step_parallel_muon_if_finite(optimizer, torch.zeros(()), fused=None)
    before = {
        param: (
            param.detach().clone(),
            {key: value.clone() for key, value in state.items()},
        )
        for param, state in optimizer.state.items()
    }
    for param in before:
        param.grad.fill_(float("nan"))
    callback = []
    optimizer_step_parallel_muon_if_finite(
        optimizer,
        torch.ones(()),
        fused=None,
        on_main_stream=lambda: callback.append(True),
    )
    assert callback == [True]
    for param, (original, state) in before.items():
        torch.testing.assert_close(param, original, rtol=0, atol=0)
        for key, value in state.items():
            torch.testing.assert_close(
                optimizer.state[param][key], value, rtol=0, atol=0
            )


def test_training_overlap_preserves_checkpoint_boundary_and_cpu_totals():
    totals = EpisodeTotals(count=2, reward_total=9.0, timestep_total=42.0)
    runtime = SimpleNamespace(
        rollout_graph=object(), consume_episode_totals=lambda: totals
    )
    reader = _AsyncEpisodeTotalsReader(torch.device("cpu"))
    assert not reader.begin(runtime)
    assert reader.consume(runtime) == totals
    arguments = dict(
        device=torch.device("cuda"),
        total_rollouts=20,
        next_rollout_idx=3,
        rollout_runtime=runtime,
        train_full_video_recorder=None,
        episode_threshold_enabled=False,
        objective_state=SimpleNamespace(
            enabled=False, threshold_reached=False, timed_out=False
        ),
        objective_warmup_rollouts=0,
        clip_failure_benchmark_due=False,
        train_video_due=False,
        capture_best_candidate_ran=False,
        flush_best_ran=False,
    )
    assert _can_prelaunch_next_rollout(**arguments, checkpoint_due=False)
    assert not _can_prelaunch_next_rollout(**arguments, checkpoint_due=True)


def test_ppo_graph_callback_runs_in_caller_precision_and_restores_it(monkeypatch):
    agent = PPOAgent.__new__(PPOAgent)
    before = torch.get_float32_matmul_precision()
    configure_ieee_float32_precision()

    def update(*, on_graph_launched):
        assert torch.get_float32_matmul_precision() == "high"
        on_graph_launched()
        assert torch.get_float32_matmul_precision() == "high"
        return {}

    monkeypatch.setattr(agent, "_update_unscoped", update)
    seen = []
    try:
        agent.update(
            on_graph_launched=lambda: seen.append(torch.get_float32_matmul_precision())
        )
        assert seen == ["highest"]
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.set_float32_matmul_precision(before)


def test_nested_capture_gc_guard_restores_state_after_error():
    import gc

    initially_enabled = gc.isenabled()
    with (
        pytest.raises(ValueError, match="capture failed"),
        suspend_gc_for_cuda_graph_capture(),
    ):
        assert not gc.isenabled()
        with suspend_gc_for_cuda_graph_capture():
            assert not gc.isenabled()
        assert not gc.isenabled()
        raise ValueError("capture failed")
    assert gc.isenabled() == initially_enabled


def test_epilogue_threshold_uses_dtype_and_l2_traffic():
    device = CudaDeviceProfile(sm_count=80, l2_cache_bytes=16 * 1024**2)
    kwargs = {"batch_size": 2048, "device": device, "max_hidden_dim": 384}
    assert should_force_template_epilogue_fusion(**kwargs, elem_bytes=4)
    assert not should_force_template_epilogue_fusion(**kwargs, elem_bytes=2)
    assert not should_force_template_epilogue_fusion(batch_size=1, device="cpu")
