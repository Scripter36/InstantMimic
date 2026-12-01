from dataclasses import replace
from unittest import mock

import pytest
import torch
from muscle_warp_fixtures import make_context, make_muscle_spec, with_warp_forward

from instantmimic.muscle.muscle_dynamics import MuscleDynamicsLayer
from instantmimic.muscle.runtime_specs import (
    MuscleActivationRuntimeSpec,
    MuscleActorRuntimeSpec,
)
from instantmimic.rl.models.musubi_actor_critic import MusubiActorCritic
from instantmimic.rl.ppo.agent import (
    PPOAgent,
    _muscle_dynamics_lbs_rollout_force_cache_step_view,
    gather_muscle_dynamics_lbs_minibatch_force_cache,
    select_muscle_dynamics_lbs_minibatch_force_cache,
)
from instantmimic.train.rollout import RolloutRuntime


def test_muscle_dynamics_lbs_rollout_force_cache_step_view_is_step_major_view() -> None:
    flat_cache = torch.arange(3 * 4 * 2, dtype=torch.float32).reshape(12, 2)

    step_view = _muscle_dynamics_lbs_rollout_force_cache_step_view(
        flat_cache,
        rollouts=3,
        num_envs=4,
        step=1,
    )

    assert torch.equal(step_view, flat_cache[4:8])
    step_view.fill_(-1.0)
    assert torch.equal(flat_cache[4:8], torch.full((4, 2), -1.0))


def test_gather_muscle_dynamics_lbs_minibatch_force_cache_uses_permutation_slice() -> (
    None
):
    source_unit = torch.arange(12 * 2, dtype=torch.float32).reshape(12, 2)
    source_passive = source_unit + 1000.0
    out_unit = torch.empty(4, 2)
    out_passive = torch.empty(4, 2)
    permutation = torch.tensor([5, 2, 8, 1, 11, 0], dtype=torch.int64)
    batch_slice = slice(1, 5)

    gathered_unit, gathered_passive = gather_muscle_dynamics_lbs_minibatch_force_cache(
        source_unit,
        source_passive,
        permutation,
        batch_slice,
        out_unit,
        out_passive,
    )

    expected_indices = permutation[batch_slice]
    assert gathered_unit is out_unit
    assert gathered_passive is out_passive
    assert torch.equal(out_unit, source_unit.index_select(0, expected_indices))
    assert torch.equal(out_passive, source_passive.index_select(0, expected_indices))


def test_select_muscle_dynamics_lbs_minibatch_force_cache_gathers_per_epoch_order() -> (
    None
):
    source_unit = torch.arange(12 * 2, dtype=torch.float32).reshape(12, 2)
    source_passive = source_unit + 1000.0
    out_unit = torch.empty(4, 2)
    out_passive = torch.empty(4, 2)
    permutation = torch.tensor(
        [11, 6, 4, 9, 0, 8, 3, 2, 10, 7, 5, 1],
        dtype=torch.int64,
    )

    selected_unit, selected_passive = select_muscle_dynamics_lbs_minibatch_force_cache(
        source_unit,
        source_passive,
        shuffle_mode="per_epoch",
        permutation=permutation,
        batch_slice=slice(4, 8),
        out_unit_force=out_unit,
        out_passive_force=out_passive,
    )

    expected_indices = permutation[4:8]
    assert selected_unit is out_unit
    assert selected_passive is out_passive
    assert torch.equal(out_unit, source_unit.index_select(0, expected_indices))
    assert torch.equal(out_passive, source_passive.index_select(0, expected_indices))


def test_select_muscle_dynamics_lbs_minibatch_force_cache_slices_when_shuffle_is_off() -> (
    None
):
    source_unit = torch.arange(12 * 2, dtype=torch.float32).reshape(12, 2)
    source_passive = source_unit + 1000.0

    selected_unit, selected_passive = select_muscle_dynamics_lbs_minibatch_force_cache(
        source_unit,
        source_passive,
        shuffle_mode="off",
        permutation=None,
        batch_slice=slice(4, 8),
        out_unit_force=None,
        out_passive_force=None,
    )

    assert torch.equal(selected_unit, source_unit[4:8])
    assert torch.equal(selected_passive, source_passive[4:8])
    selected_unit.fill_(-1.0)
    assert torch.equal(source_unit[4:8], torch.full((4, 2), -1.0))


def _musubi_spec(*, bounds=False):
    layer = make_muscle_spec(uses_lbs=True)
    layer = replace(
        layer, mechanics=replace(layer.mechanics, include_passive_force_in_output=True)
    )
    return MuscleActorRuntimeSpec(
        layer,
        2,
        MuscleActivationRuntimeSpec(function="sigmoid"),
        clip_action=bounds,
    )


def _observations(network, batch):
    context = make_context(network.muscle_dynamics_layer, batch=batch)
    # Vary muscle length and moment arm. The passive force is nonzero.
    context[:, 3] = torch.linspace(0.18, 0.42, batch)
    features = torch.linspace(-1, 1, 3 * batch).reshape(batch, 3)
    return torch.cat((features, context), dim=-1)


@pytest.mark.parametrize("bounds", [False, True])
def test_cpu_warp_cached_actor_outputs_and_gradients_match_uncached(bounds):
    torch.manual_seed(12)
    spec = _musubi_spec(bounds=bounds)
    network = MusubiActorCritic(
        obs_dim=3 + spec.layer.dimensions.obs_context_dim,
        act_dim=2,
        layers=(8,),
        muscle_dynamics_spec=spec,
        activation_regularization_weight=0.1,
    )
    # The public backend selects Warp on CUDA. The CPU kernels also work when
    # explicitly routed through Warp, so exercise the same dispatcher here.
    layer = with_warp_forward(network.muscle_dynamics_layer)
    obs = _observations(network, 4)
    cache = tuple(torch.empty(4, layer.muscle_count) for _ in range(2))
    prepared = network.precompute_muscle_dynamics_lbs_force_cache_into(obs, *cache)
    assert all(
        out is destination for out, destination in zip(prepared, cache, strict=True)
    )
    assert cache[1].abs().max() > 0
    eps = torch.tensor([[0.25, -0.5], [-0.2, 0.4], [0.25, 0.5], [0.0, 1.0]])

    def collect(force_cache):
        actions = torch.empty_like(eps)
        log_probs = torch.empty_like(eps[:, :1])
        values = torch.empty_like(log_probs)
        mean = torch.empty_like(actions)
        activation = torch.empty_like(cache[0])
        delta = torch.empty_like(actions)
        network.act_into(
            obs,
            actions,
            log_probs,
            values,
            eps,
            lbs_force_cache=force_cache,
            out_policy_mean=mean,
            out_muscle_replay_activation=activation,
            out_muscle_replay_delta=delta,
        )
        old_log_probs = network.evaluate_old_policy_log_probs(
            obs, actions, lbs_force_cache=force_cache
        )
        return actions, log_probs, old_log_probs, values, mean, activation, delta

    with torch.no_grad():
        uncached = collect(None)
        cached = collect(cache)
    torch.testing.assert_close(cached, uncached, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        network.evaluate(obs, uncached[0], lbs_force_cache=cache),
        network.evaluate(obs, uncached[0]),
        rtol=1e-5,
        atol=1e-6,
    )

    def evaluate(force_cache):
        actions = uncached[0] + 0.05
        terms = network.evaluate_with_aux_losses_and_std_stats(
            obs, actions, lbs_force_cache=force_cache
        )
        log_probs, values, entropy, auxiliary = terms[:4]
        loss = -log_probs.mean() + values.square().mean() - entropy.mean() + auxiliary
        return terms, torch.autograd.grad(loss, tuple(network.parameters()))

    terms, gradients = evaluate(cache)
    expected_terms, expected_gradients = evaluate(None)
    torch.testing.assert_close(terms, expected_terms, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gradients, expected_gradients, rtol=1e-5, atol=1e-6)
    head_index = next(
        i
        for i, param in enumerate(network.parameters())
        if param is network.muscle_activation_head.weight
    )
    assert gradients[head_index].abs().sum() > 0


def _agent(
    shuffle_mode,
    *,
    state_preprocessor="RunningStandardScaler",
    network_cls=MusubiActorCritic,
):
    spec = _musubi_spec()
    return PPOAgent(
        obs_dim=3 + spec.layer.dimensions.obs_context_dim,
        act_dim=2,
        num_envs=3,
        device="cpu",
        rollouts=2,
        learning_epochs=2,
        mini_batches=2,
        discount_factor=0.99,
        lam=0.95,
        learning_rate=3e-4,
        grad_norm_clip=1.0,
        ratio_clip=0.2,
        value_clip=0.2,
        clip_predicted_values=True,
        entropy_loss_scale=0.001,
        value_loss_scale=1.0,
        kl_threshold=0.0,
        layers=(8,),
        activation="elu",
        compile=False,
        shuffle_mode=shuffle_mode,
        state_preprocessor=state_preprocessor,
        network_cls=network_cls,
        network_kwargs={"muscle_dynamics_spec": spec},
    )


def test_cache_eligibility_requires_warp_forward():
    agent = _agent("off")
    network = agent.network
    layer = network.muscle_dynamics_layer
    assert agent._rollout_lbs_force_cache is None
    cuda = torch.device("cuda")
    assert network.supports_muscle_dynamics_lbs_force_cache(cuda)
    layer.set_forward_backend("reference")
    assert not network.supports_muscle_dynamics_lbs_force_cache(cuda)
    layer.set_forward_backend("auto")
    assert network.supports_muscle_dynamics_lbs_force_cache(cuda)


def test_actor_subclasses_opt_in_to_the_cache_contract():
    class DerivedMusubiActor(MusubiActorCritic):
        pass

    spec = _musubi_spec()
    network = DerivedMusubiActor(
        obs_dim=3 + spec.layer.dimensions.obs_context_dim,
        act_dim=2,
        layers=(8,),
        muscle_dynamics_spec=spec,
    )
    assert not network.supports_muscle_dynamics_lbs_force_cache(torch.device("cuda"))


def test_old_policy_refresh_uses_the_inherited_actor_only_evaluation():
    class DerivedMusubiActor(MusubiActorCritic):
        pass

    original = MusubiActorCritic.evaluate_old_policy_log_probs
    with mock.patch.object(
        MusubiActorCritic,
        "evaluate_old_policy_log_probs",
        autospec=True,
        side_effect=original,
    ) as refresh:
        agent = _agent("off", network_cls=DerivedMusubiActor)
        agent.buffer.obs.copy_(
            _observations(agent.network, 9).reshape_as(agent.buffer.obs)
        )
        for step in range(agent.rollouts):
            agent.act_into(step)
        agent.buffer.rewards.copy_(
            torch.linspace(0, 1, 6).reshape_as(agent.buffer.rewards)
        )
        agent.update()
    assert refresh.call_count == agent.mini_batches
    assert all(call.args[0] is agent.network for call in refresh.call_args_list)


def test_rollout_publishes_cache_only_after_complete_collection(monkeypatch):
    monkeypatch.setattr(
        MuscleDynamicsLayer,
        "_supports_warp_muscle_dynamics_forward",
        lambda self, device=None: True,
    )
    agent = _agent("off")
    runtime = RolloutRuntime.__new__(RolloutRuntime)
    runtime._muscle_force_cache_agent = agent
    runtime.external_step_capture_window_enabled = False
    runtime._mark_musclenn_rollout_collected = lambda: None

    def rollout_body(*, prewarm_only=False):
        assert not agent._rollout_lbs_force_cache_available
        if not prewarm_only:
            raise RuntimeError("rollout interrupted")

    runtime._rollout_body = rollout_body
    agent.mark_muscle_dynamics_lbs_rollout_force_cache_available()
    runtime.prewarm()
    assert not agent._rollout_lbs_force_cache_available
    agent.mark_muscle_dynamics_lbs_rollout_force_cache_available()
    with pytest.raises(RuntimeError, match="rollout interrupted"):
        runtime.collect()
    assert not agent._rollout_lbs_force_cache_available
    runtime._rollout_body = lambda: None
    runtime.collect()
    assert agent._rollout_lbs_force_cache_available


@pytest.mark.parametrize("shuffle_mode", ["off", "per_update", "per_epoch"])
@pytest.mark.parametrize(
    "state_preprocessor", ["RunningStandardScaler", "RslRlEmpiricalNormalization"]
)
def test_ppo_routes_cache_rows_through_old_policy_and_update(
    monkeypatch, shuffle_mode, state_preprocessor
):
    monkeypatch.setattr(
        MuscleDynamicsLayer,
        "_supports_warp_muscle_dynamics_forward",
        lambda self, device=None: True,
    )
    agent = _agent(shuffle_mode, state_preprocessor=state_preprocessor)
    agent.buffer.obs.copy_(_observations(agent.network, 9).reshape_as(agent.buffer.obs))
    agent.buffer.rewards.copy_(torch.linspace(0, 1, 6).reshape_as(agent.buffer.rewards))
    agent.mark_muscle_dynamics_lbs_rollout_force_cache_stale()
    with mock.patch.object(
        agent.network,
        "precompute_muscle_dynamics_lbs_force_cache_into",
        wraps=agent.network.precompute_muscle_dynamics_lbs_force_cache_into,
    ) as precompute:
        for step in range(agent.rollouts):
            agent.act_into(step)
            agent.update_observation_normalization(agent.buffer.obs[step + 1])
        assert precompute.call_count == agent.rollouts
        cache = agent._rollout_lbs_force_cache
        assert cache is not None
        expected_cache = tuple(torch.empty_like(force) for force in cache)
        precompute(agent.buffer.obs[: agent.rollouts].flatten(0, 1), *expected_cache)
        torch.testing.assert_close(cache, expected_cache, atol=0, rtol=0)
        agent.mark_muscle_dynamics_lbs_rollout_force_cache_available()
        precompute.reset_mock()
        orig_old = agent._evaluate_old_policy_minibatch_fn
        orig_update = agent._run_update_minibatch_fn

        def check_force_cache(obs, *args, lbs_force_cache=None, **kwargs):
            assert lbs_force_cache is not None
            expected_rows = tuple(torch.empty_like(force) for force in lbs_force_cache)
            agent.network.precompute_muscle_dynamics_lbs_force_cache_into(
                obs, *expected_rows
            )
            torch.testing.assert_close(lbs_force_cache, expected_rows, atol=0, rtol=0)

        def check_old(obs, *args, **kwargs):
            check_force_cache(obs, *args, **kwargs)
            return orig_old(obs, *args, **kwargs)

        def check_update(obs, *args, **kwargs):
            check_force_cache(obs, *args, **kwargs)
            return orig_update(obs, *args, **kwargs)

        agent._evaluate_old_policy_minibatch_fn = mock.Mock(side_effect=check_old)
        agent._run_update_minibatch_fn = mock.Mock(side_effect=check_update)
        agent.update()
        assert agent._evaluate_old_policy_minibatch_fn.call_count == agent.mini_batches
        assert (
            agent._run_update_minibatch_fn.call_count
            == agent.mini_batches * agent.learning_epochs
        )
        assert precompute.call_count == agent.mini_batches * (1 + agent.learning_epochs)


def test_loading_checkpoint_invalidates_force_cache_and_primes_on_update(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        MuscleDynamicsLayer,
        "_supports_warp_muscle_dynamics_forward",
        lambda self, device=None: True,
    )
    agent = _agent("off")
    cache = agent._rollout_lbs_force_cache
    assert cache is not None
    path = tmp_path / "agent.pt"
    torch.save(agent.state_dict(), path)
    agent.mark_muscle_dynamics_lbs_rollout_force_cache_available()
    agent.load(path)
    assert not agent._rollout_lbs_force_cache_available
    agent.buffer.obs.copy_(_observations(agent.network, 9).reshape_as(agent.buffer.obs))
    with mock.patch.object(
        agent.network,
        "precompute_muscle_dynamics_lbs_force_cache_into",
        wraps=agent.network.precompute_muscle_dynamics_lbs_force_cache_into,
    ) as precompute:
        agent.update()
    precompute.assert_called_once()
    obs, unit, passive = precompute.call_args.args
    torch.testing.assert_close(obs, agent.buffer.obs[: agent.rollouts].flatten(0, 1))
    assert unit is cache[0] and passive is cache[1]
    assert agent._rollout_lbs_force_cache is cache
