import copy
from unittest import mock

import torch

from instantmimic.rl.ppo.agent import PPOAgent


def _agent(**overrides):
    kwargs = dict(
        obs_dim=4,
        act_dim=2,
        num_envs=2,
        device="cpu",
        rollouts=2,
        learning_epochs=1,
        mini_batches=1,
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
        layers=(4,),
        activation="elu",
        compile=False,
        state_preprocessor="RunningStandardScaler",
        value_preprocessor="RunningStandardScaler",
    )
    kwargs.update(overrides)
    return PPOAgent(**kwargs)


def test_full_update_warmup_does_not_compile_standalone_evaluation():
    agent = _agent()
    agent._compile_full_update = True
    agent._compiled_update_uses_return_path = True
    agent._evaluate_with_std_fn = mock.Mock(
        side_effect=AssertionError("standalone evaluation")
    )
    agent._warmup_compiled_functions(warmup_act_into=False)
    agent._evaluate_with_std_fn.assert_not_called()


def test_model_only_compile_still_warms_evaluation():
    agent = _agent()
    agent._compile_full_update = False
    agent._compiled_update_uses_return_path = True
    original = agent._evaluate_with_std_fn
    agent._evaluate_with_std_fn = mock.Mock(wraps=original)
    agent._warmup_compiled_functions(warmup_act_into=False)
    agent._evaluate_with_std_fn.assert_called_once()


def test_actual_update_warmup_preserves_learning_state_and_uses_actual_grad_context():
    agent = _agent()
    for value in vars(agent.buffer).values():
        if isinstance(value, torch.Tensor):
            value.zero_()
    agent.update()
    parameters = copy.deepcopy(agent.network.state_dict())
    observation = copy.deepcopy(agent.obs_scaler.state_dict())
    values = copy.deepcopy(agent.value_scaler.state_dict())
    optimizer = copy.deepcopy(agent.optimizer.state_dict())
    contexts = []
    original = agent._prepare_update_views_fn

    def prepare():
        contexts.append(torch.is_grad_enabled())
        return original()

    agent._prepare_update_views_fn = prepare
    agent._warmup_compiled_update_minibatch(max_minibatches=1)
    assert contexts == [True]
    for before, after in (
        (parameters, agent.network.state_dict()),
        (observation, agent.obs_scaler.state_dict()),
        (values, agent.value_scaler.state_dict()),
    ):
        for name, value in before.items():
            torch.testing.assert_close(value, after[name], rtol=0, atol=0)
    after = agent.optimizer.state_dict()
    for parameter, state in optimizer["state"].items():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(
                    value, after["state"][parameter][name], rtol=0, atol=0
                )
            else:
                assert value == after["state"][parameter][name]
