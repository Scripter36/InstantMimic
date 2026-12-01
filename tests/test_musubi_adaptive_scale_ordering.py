"""Adaptive MUSUBI torque-scale ordering against the next-rollout prelaunch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from instantmimic.train.eval import TrainingEvalController
from instantmimic.train.runtime import (
    _can_prelaunch_next_rollout_during_update,
    _queue_next_rollout_after_update_launch,
)
from instantmimic.train.update import _run_training_update_cycle

ROLLOUTS = 3


class _ScaleOwner:
    """Records which observations each scale update reads, and when."""

    def __init__(self, events, *, enabled=True, graph_ready=True):
        self.events = events
        self.enabled = enabled
        self.graph_ready = graph_ready
        self.calls = []

    def adaptive_torque_scale_enabled(self):
        return self.enabled

    def has_adaptive_torque_scale_update_graph(self):
        return self.graph_ready

    def maybe_update_adaptive_torque_scale(
        self, *, agent, rollout_obs, collect_metrics=True
    ):
        self.events.append("scale_update")
        self.calls.append((rollout_obs.clone(), collect_metrics))
        return {"adaptive_torque_scale_update_count": 1.0} if collect_metrics else None


class _GraphPPO:
    """PPO stand-in that runs the launch callback before the update returns."""

    def __init__(self, events, stream):
        self.events = events
        self._update_torch_stream = stream
        self._update_graph = object()
        self._detailed_nvtx = False
        self.fail_on_nonfinite_update = False
        self.initial_state_learner = None

    def update(self, *, on_graph_launched=None):
        self.events.append("update_graph")
        if on_graph_launched is not None:
            on_graph_launched()
        self.events.append("update_summary_wait")
        return {"policy": 0.0}


class _Rollout:
    def __init__(self, events, obs, stream):
        self.events = events
        self.obs = obs
        self.torch_stream = stream
        self.rollout_graph = object()
        self.use_step_rollout_graphs = False
        self.detailed_nsys_nvtx = False

    def collect(self):
        # The next rollout overwrites every observation slot.
        self.events.append("collect")
        self.obs[1:].fill_(-1.0)


def _env(owner):
    return SimpleNamespace(fast_muscle=owner)


def _eval_controller(*, interval=0, interval_seconds=None, pending_eval=None):
    plan = SimpleNamespace(
        enabled=interval > 0 or interval_seconds is not None,
        interval=interval,
        interval_seconds=interval_seconds,
    )
    controller = SimpleNamespace(plan=plan, _pending_eval=pending_eval)
    controller.due_by_iteration = lambda index, total: (
        TrainingEvalController.due_by_iteration(controller, index, total)
    )
    controller.has_pending_eval = TrainingEvalController.has_pending_eval.fget(
        controller
    )
    return controller


def _guard(
    env_raw_for_agent,
    *,
    rollout_stream=None,
    eval_controller=None,
    iteration_index=1,
):
    events = []
    stream = rollout_stream if rollout_stream is not None else object()
    return _can_prelaunch_next_rollout_during_update(
        training_stage="full",
        agent_algorithm="ppo",
        agent=_GraphPPO(events, stream),
        env_raw_for_agent=env_raw_for_agent,
        rollout_runtime=_Rollout(events, torch.zeros(ROLLOUTS + 1, 2), stream),
        eval_controller=(
            eval_controller if eval_controller is not None else _eval_controller()
        ),
        checkpoint_controller=SimpleNamespace(best_pending=False),
        best_checkpoint_flush_due=False,
        metrics_sync_due=False,
        logging_due=False,
        iteration_index=iteration_index,
        total_rollouts=10,
        device=torch.device("cuda"),
        next_rollout_idx=iteration_index,
        train_full_video_recorder=None,
        episode_threshold_enabled=False,
        objective_state=SimpleNamespace(
            enabled=False, threshold_reached=False, timed_out=False
        ),
        objective_warmup_rollouts=0,
        checkpoint_due=False,
        clip_failure_benchmark_due=False,
        train_video_due=False,
    )


@pytest.mark.parametrize(
    ("owner", "expected"),
    [
        (None, (True, False)),
        (_ScaleOwner([], enabled=False), (True, False)),
        (_ScaleOwner([], graph_ready=True), (True, True)),
        # Before its update graph exists, the scale update would synchronize
        # the host; the next rollout then waits for it instead of prelaunching.
        (_ScaleOwner([], graph_ready=False), (False, False)),
    ],
)
def test_prelaunch_guard_queues_the_scale_update_only_when_graph_ready(owner, expected):
    assert _guard(_env(owner)) == expected


@pytest.mark.parametrize(
    ("iteration_index", "expected"),
    [(3, (True, True)), (4, (False, False)), (7, (True, True))],
)
def test_iteration_interval_evaluation_blocks_only_its_due_iterations(
    iteration_index, expected
):
    owner = _ScaleOwner([], graph_ready=True)
    assert (
        _guard(
            _env(owner),
            eval_controller=_eval_controller(interval=4),
            iteration_index=iteration_index,
        )
        == expected
    )


def test_time_interval_evaluation_disables_prelaunch():
    owner = _ScaleOwner([], graph_ready=True)
    assert _guard(
        _env(owner), eval_controller=_eval_controller(interval_seconds=60.0)
    ) == (False, False)


def test_prelaunch_guard_refuses_an_owner_that_cannot_report_adaptivity():
    owner = SimpleNamespace(maybe_update_adaptive_torque_scale=lambda **_: None)
    assert _guard(_env(owner)) == (False, False)


def _finished_rollout_obs():
    obs = torch.arange((ROLLOUTS + 1) * 2, dtype=torch.float32).reshape(-1, 2)
    return obs, obs[:ROLLOUTS].clone(), obs[ROLLOUTS].clone()


def _cycle(events, owner, agent, obs, *, callback=None, skip, logging_due=False):
    return _run_training_update_cycle(
        training_stage="full",
        checkpoint_manager=SimpleNamespace(
            wait_for_update_boundary=lambda: events.append("checkpoint_wait")
        ),
        agent=agent,
        env_raw_for_agent=_env(owner),
        rollout_obs=obs[:ROLLOUTS],
        update_count=4,
        on_update_graph_launched=callback,
        collect_adaptive_torque_scale_metrics=logging_due,
        skip_post_update_adaptive_torque_scale=skip,
    )


def test_prelaunch_updates_the_scale_from_the_finished_rollout_before_collection():
    events = []
    obs, finished, bootstrap = _finished_rollout_obs()
    owner = _ScaleOwner(events)
    stream = object()
    agent = _GraphPPO(events, stream)
    rollout = _Rollout(events, obs, None)
    _, run_in_callback = _guard(_env(owner), rollout_stream=stream)
    assert run_in_callback
    state = {"ran": False}

    def on_launch():
        state["ran"] = run_in_callback
        _queue_next_rollout_after_update_launch(
            training_stage="full",
            agent=agent,
            env_raw_for_agent=_env(owner),
            rollout_runtime=rollout,
            obs_buffer=obs,
            rollouts=ROLLOUTS,
            async_episode_totals=SimpleNamespace(
                wait_for_zero_before_rollout=lambda _: events.append("zero_wait")
            ),
            update_adaptive_torque_scale=run_in_callback,
        )

    losses, count, _ = _cycle(
        events, owner, agent, obs, callback=on_launch, skip=lambda: state["ran"]
    )
    assert events == [
        "checkpoint_wait",
        "update_graph",
        "scale_update",
        "zero_wait",
        "collect",
        "update_summary_wait",
    ]
    assert len(owner.calls) == 1
    seen, collect_metrics = owner.calls[0]
    torch.testing.assert_close(seen, finished, rtol=0, atol=0)
    assert collect_metrics is False
    # copy_obs ran after the scale update read slot zero.
    torch.testing.assert_close(obs[0], bootstrap, rtol=0, atol=0)
    assert count == 5 and "adaptive_torque_scale_update_count" not in losses


@pytest.mark.parametrize("logging_due", [False, True])
def test_without_prelaunch_the_scale_updates_once_after_the_policy_update(
    logging_due,
):
    events = []
    obs, finished, _ = _finished_rollout_obs()
    owner = _ScaleOwner(events)
    losses, _, _ = _cycle(
        events,
        owner,
        _GraphPPO(events, object()),
        obs,
        skip=lambda: False,
        logging_due=logging_due,
    )
    assert events == [
        "checkpoint_wait",
        "update_graph",
        "update_summary_wait",
        "scale_update",
    ]
    seen, collect_metrics = owner.calls[0]
    torch.testing.assert_close(seen, finished, rtol=0, atol=0)
    assert collect_metrics is logging_due
    assert ("adaptive_torque_scale_update_count" in losses) is logging_due


def test_scale_sync_gathers_into_the_policy_buffer_without_a_temporary():
    from torch.utils._python_dispatch import TorchDispatchMode

    from instantmimic.envs.controls.fast_muscle.training_runtime import (
        FastMuscleTrainingMixin,
    )

    class _Ops(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(str(func))
            return func(*args, **(kwargs or {}))

    owner = SimpleNamespace(
        _torque_action_scale_inv=torch.tensor([0.5, 0.0, 0.25, 0.125]),
        _adaptive_torque_scale_indices=torch.tensor([0, 2, 3]),
    )
    destination = torch.zeros(3)
    pointer = destination.data_ptr()
    with _Ops() as recorded:
        FastMuscleTrainingMixin._sync_policy_action_mean_scale(owner, destination)
    assert recorded.ops == ["aten.index_select.out"]
    assert destination.data_ptr() == pointer
    torch.testing.assert_close(destination, torch.tensor([0.5, 0.25, 0.125]))


def test_pending_overlap_evaluation_blocks_prelaunch_after_its_due_iteration():
    owner = _ScaleOwner([], graph_ready=True)
    # Iteration 5 is not due, but the evaluation launched at iteration 4 is
    # still pending and reads the policy the next update would change.
    assert _guard(
        _env(owner),
        eval_controller=_eval_controller(interval=4, pending_eval=object()),
        iteration_index=5,
    ) == (False, False)
