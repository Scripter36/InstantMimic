from types import SimpleNamespace

import pytest
import torch
from muscle_warp_fixtures import make_context, make_muscle_layer, make_muscle_spec

from instantmimic.muscle.runtime_specs import (
    MuscleActivationRuntimeSpec,
    MuscleActorRuntimeSpec,
)
from instantmimic.rl.models.musubi_actor_critic import MusubiActorCritic


@pytest.mark.parametrize(
    ("function", "clamp_in_env"),
    [("clamp", True), ("sigmoid", True), ("identity", True), ("identity", False)],
)
def test_musubi_mean_and_replay_match_physical_activation(function, clamp_in_env):
    layer = make_muscle_layer()
    context = make_context(layer)
    obs = torch.cat((torch.zeros(context.shape[0], 3), context), dim=-1)
    network = MusubiActorCritic(
        obs_dim=obs.shape[-1],
        act_dim=layer.torque_dim,
        layers=(8,),
        muscle_dynamics_spec=MuscleActorRuntimeSpec(
            make_muscle_spec(),
            layer.torque_dim,
            MuscleActivationRuntimeSpec(function=function, clamp_in_env=clamp_in_env),
        ),
    )
    latent = torch.tensor([-0.5, 0.3, 1.4])
    with torch.no_grad():
        network.muscle_activation_head.weight.zero_()
        network.muscle_activation_head.bias.copy_(latent)
    expected = {
        "clamp": latent.clamp(0, 1),
        "sigmoid": latent.sigmoid(),
        "identity": latent,
    }[function]
    mean, _ = network.policy_distribution_params(obs)
    expected = expected.expand(context.shape[0], -1)
    # The mean is the torque of the activation the environment executes; the
    # replay carries the activation before the environment's clamp.
    torch.testing.assert_close(
        mean,
        layer.torque_from_activation(expected, context, clamp_activation=clamp_in_env),
    )
    activation = torch.empty_like(expected)
    residual = torch.empty_like(mean)
    network.musubi_substep_replay_from_scaled_obs(
        obs, mean + 0.125, activation, residual
    )
    torch.testing.assert_close(activation, expected)
    torch.testing.assert_close(residual, torch.full_like(mean, 0.125))
    mean.sum().backward()
    assert network.muscle_activation_head.bias.grad.abs().sum() > 0


def test_activation_boundary_loss_value_gradient_and_old_log_prob():
    spec = MuscleActorRuntimeSpec(make_muscle_spec(), 2)
    network = MusubiActorCritic(
        obs_dim=3 + spec.layer.dimensions.obs_context_dim,
        act_dim=2,
        layers=(8,),
        muscle_dynamics_spec=spec,
        activation_bound_loss_weight=2.0,
        activation_bound_tolerance=(0.1, 0.2),
    )
    with torch.no_grad():
        network.muscle_activation_head.weight.zero_()
        network.muscle_activation_head.bias.copy_(torch.tensor([-0.4, 0.5, 1.5]))
    obs = torch.cat(
        (torch.zeros(4, 3), make_context(network.muscle_dynamics_layer)), dim=-1
    )
    with torch.no_grad():
        action, sampled_log_prob, _ = network.act(obs)
        mean = torch.empty_like(action)
        log_std = torch.empty_like(action)
        recomputed = network.evaluate_old_policy_log_probs(
            obs, action, out_policy_mean=mean, out_policy_log_std=log_std
        )
        torch.testing.assert_close(recomputed, sampled_log_prob)
        torch.testing.assert_close(mean, network.policy_mean(obs))
    _, _, entropy, boundary_loss, *_ = network.evaluate_with_aux_losses_and_std_stats(
        obs, action
    )
    assert entropy.shape == (4, 1)
    torch.testing.assert_close(boundary_loss, torch.tensor(0.12))
    boundary_loss.backward()
    torch.testing.assert_close(
        network.muscle_activation_head.bias.grad, torch.tensor([-0.4, 0.0, 0.4])
    )


@pytest.mark.parametrize("dimension", ["action", "observation"])
def test_musubi_rejects_dimension_mismatch(dimension):
    spec = MuscleActorRuntimeSpec(make_muscle_spec(), 2)
    context_dim = spec.layer.dimensions.obs_context_dim
    with pytest.raises(ValueError, match=dimension):
        MusubiActorCritic(
            obs_dim=context_dim if dimension == "observation" else context_dim + 3,
            act_dim=3 if dimension == "action" else 2,
            layers=(8,),
            muscle_dynamics_spec=spec,
        )


def test_actor_feasible_bounds_clip_actions_and_recompute_log_probs():
    spec = MuscleActorRuntimeSpec(make_muscle_spec(), 2, clip_action=True)
    network = MusubiActorCritic(
        obs_dim=3 + spec.layer.dimensions.obs_context_dim,
        act_dim=2,
        layers=(8,),
        muscle_dynamics_spec=spec,
    )
    context = make_context(network.muscle_dynamics_layer)
    obs = torch.cat((torch.zeros(context.shape[0], 3), context), dim=-1)
    actions = torch.empty(context.shape[0], 2)
    log_prob = torch.empty_like(actions[:, :1])
    with torch.no_grad():
        eps = torch.full_like(actions, 100.0)
        network.act_into(obs, actions, log_prob, torch.empty_like(log_prob), eps)
        _, upper = network.muscle_dynamics_layer.compute_activation_torque_bounds(
            context
        )
        torch.testing.assert_close(actions, upper)
        torch.testing.assert_close(
            log_prob, network.evaluate_old_policy_log_probs(obs, actions)
        )


@pytest.mark.parametrize("clamp_in_env", [False, True])
def test_identity_activation_projects_executed_torque_above_one(clamp_in_env):
    from instantmimic.envs.controls.fast_muscle.config_models import (
        MusubiActionSettings,
    )
    from instantmimic.envs.controls.fast_muscle.torque_runtime import (
        FastMuscleDynamicsMixin,
    )

    settings = MusubiActionSettings(
        type="musubi",
        space=2,
        activation={
            "function": "identity",
            "clamp_in_env": clamp_in_env,
        },
    )
    semantics = FastMuscleDynamicsMixin.get_policy_transform_semantics(
        SimpleNamespace(settings=SimpleNamespace(action=settings))
    )
    # A MUSUBI action is a torque: its Gaussian mean is never clamped.
    assert not semantics.clamp_mean
    layer = make_muscle_layer()
    context = make_context(layer)
    obs = torch.cat((torch.zeros(context.shape[0], 3), context), dim=-1)
    network = MusubiActorCritic(
        obs_dim=obs.shape[-1],
        act_dim=layer.torque_dim,
        layers=(8,),
        clamp_mean=semantics.clamp_mean,
        clamp_mean_min=semantics.clamp_mean_min,
        clamp_mean_max=semantics.clamp_mean_max,
        muscle_dynamics_spec=MuscleActorRuntimeSpec(
            make_muscle_spec(),
            layer.torque_dim,
            MuscleActivationRuntimeSpec(
                function="identity", clamp_in_env=settings.activation.clamp_in_env
            ),
        ),
    )
    latent = torch.full((layer.muscle_count,), 1.5)
    with torch.no_grad():
        network.muscle_activation_head.weight.zero_()
        network.muscle_activation_head.bias.copy_(latent)
        mean = network.policy_mean(obs)
    executed = latent.clamp(0, 1) if clamp_in_env else latent
    expected = layer.torque_from_activation(
        executed.expand(context.shape[0], -1), context, clamp_activation=False
    )
    torch.testing.assert_close(mean, expected)
    # A valid torque above one is not cut by any [-1, 1] mean clamp.
    assert mean.max() > 2.0 * (1.5 if not clamp_in_env else 1.0)


def test_musubi_activation_rejects_a_policy_mean_clamp_key():
    from pydantic import ValidationError

    from instantmimic.envs.controls.fast_muscle.config_models import (
        MusubiActionSettings,
    )

    with pytest.raises(ValidationError, match="clamp_policy_mean"):
        MusubiActionSettings(
            type="musubi", space=2, activation={"clamp_policy_mean": False}
        )


def test_state_dependent_scale_normalizes_the_mean_without_clipping_samples():
    spec = MuscleActorRuntimeSpec(
        make_muscle_spec(), 2, clip_action=True, state_dependent_scale=True
    )
    network = MusubiActorCritic(
        obs_dim=3 + spec.layer.dimensions.obs_context_dim,
        act_dim=2,
        layers=(8,),
        muscle_dynamics_spec=spec,
    )
    context = make_context(network.muscle_dynamics_layer)
    obs = torch.cat((torch.zeros(context.shape[0], 3), context), dim=-1)
    actions = torch.empty(context.shape[0], 2)
    log_prob = torch.empty_like(actions[:, :1])
    with torch.no_grad():
        mean = network.policy_mean(obs)
        assert mean.abs().max() <= 1.0
        eps = torch.full_like(actions, 100.0)
        network.act_into(obs, actions, log_prob, torch.empty_like(log_prob), eps)
        std = network._policy_log_std(mean).exp()
        # actor_clip is required here, but the sample keeps its full offset.
        torch.testing.assert_close(actions, mean + std * eps)
        assert actions.min() > 1.0
        torch.testing.assert_close(
            log_prob, network.evaluate_old_policy_log_probs(obs, actions)
        )


def test_quantile_cpu_matches_linear_interpolation_with_missing_rows():
    from instantmimic.envs.controls.fast_muscle.quantile_cuda import (
        nanquantile_dim0_cuda,
    )

    values = torch.tensor([[1.0, float("nan")], [3.0, 5.0], [7.0, 9.0]])
    torch.testing.assert_close(
        nanquantile_dim0_cuda(values, 0.75), torch.tensor([5.0, 8.0])
    )
