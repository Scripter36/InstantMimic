"""Rollout collection runtime for PPO training."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

import torch
import warp as wp

from instantmimic.envs.direct_rl_env import (
    StepInputs,
    StepIO,
    StepOutputs,
    external_step_capture_window,
)
from instantmimic.rl.agent_protocol import (
    CudaGraphCapturePreparationAgent,
    MuscleForceCacheAgent,
    ObservationNormalizationAgent,
    TrainingAgent,
)
from instantmimic.rl.runtime import (
    agent_observation_output_views,
    copy_agent_observation_into,
    install_musubi_replay_payload,
)
from instantmimic.utils.torch_warp_capture import (
    capture_warp_graph,
    stream_handle,
    warp_stream_from_torch,
)

_LOGGER = logging.getLogger(__name__)
_TrainFullVideoPrepareStep = Callable[[int], None]
_TrainFullVideoCaptureStep = Callable[[int], None]


def _use_external_step_capture_window(
    *,
    use_torch_act_graph: bool,
    device: torch.device,
) -> bool:
    return bool(use_torch_act_graph and device.type == "cuda")


@wp.kernel(enable_backward=False)
def _update_episode_stats_kernel(
    rewards: wp.array(dtype=wp.float32),
    dones: wp.array(dtype=wp.bool),
    ep_reward_sum: wp.array(dtype=wp.float32),
    ep_timestep_sum: wp.array(dtype=wp.float32),
    ep_finished_reward: wp.array(dtype=wp.float32),
    ep_finished_timesteps: wp.array(dtype=wp.float32),
    ep_finished_count: wp.array(dtype=wp.int64),
):
    i = wp.tid()

    ep_reward_sum[i] = ep_reward_sum[i] + rewards[i]
    ep_timestep_sum[i] = ep_timestep_sum[i] + 1.0

    if dones[i]:
        ep_finished_reward[i] = ep_finished_reward[i] + ep_reward_sum[i]
        ep_finished_timesteps[i] = ep_finished_timesteps[i] + ep_timestep_sum[i]
        ep_finished_count[i] = ep_finished_count[i] + wp.int64(1)
        ep_reward_sum[i] = 0.0
        ep_timestep_sum[i] = 0.0


_ROLLOUT_POST_STEP_BOOKKEEPING_SNIPPET = r"""
#if defined(__CUDA_ARCH__)
const int i = tid;
int is_timeout_i = 0;
if (i < num_envs) {
    const bool done = (reset_buf.data[i] != 0);
    out_dones.data[i] = done ? 1.0f : 0.0f;

    const float r = rewards.data[i];
    float r_sum = ep_reward_sum.data[i] + r;
    float t_sum = ep_timestep_sum.data[i] + 1.0f;
    if (done) {
        ep_finished_reward.data[i] = ep_finished_reward.data[i] + r_sum;
        ep_finished_timesteps.data[i] = ep_finished_timesteps.data[i] + t_sum;
        ep_finished_count.data[i] = ep_finished_count.data[i] + 1LL;
        r_sum = 0.0f;
        t_sum = 0.0f;
    }
    ep_reward_sum.data[i] = r_sum;
    ep_timestep_sum.data[i] = t_sum;

    if (do_timeout_bootstrap != 0) {
        const bool is_timeout = (timeout_src.data[i] != 0);
        out_tb_mask.data[i] = is_timeout ? 1.0f : 0.0f;
        out_tb_values.data[i] = 0.0f;
        is_timeout_i = is_timeout ? 1 : 0;
    }
}
if (do_timeout_bootstrap != 0) {
    const unsigned int mask = __activemask();
    if (__any_sync(mask, is_timeout_i != 0)) {
        const int leader = __ffs(mask) - 1;
        if ((threadIdx.x & 31) == leader) {
            atomicOr(&out_has_timeout.data[0], 1);
        }
    }
}
#endif
"""


@wp.func_native(snippet=_ROLLOUT_POST_STEP_BOOKKEEPING_SNIPPET)
def _rollout_post_step_bookkeeping_native(
    rewards: wp.array(dtype=wp.float32),
    reset_buf: wp.array(dtype=wp.uint8),
    out_dones: wp.array(dtype=wp.float32),
    ep_reward_sum: wp.array(dtype=wp.float32),
    ep_timestep_sum: wp.array(dtype=wp.float32),
    ep_finished_reward: wp.array(dtype=wp.float32),
    ep_finished_timesteps: wp.array(dtype=wp.float32),
    ep_finished_count: wp.array(dtype=wp.int64),
    timeout_src: wp.array(dtype=wp.uint8),
    out_tb_mask: wp.array(dtype=wp.float32),
    out_tb_values: wp.array(dtype=wp.float32),
    out_has_timeout: wp.array(dtype=wp.int32),
    num_envs: int,
    do_timeout_bootstrap: int,
    tid: int,
): ...


@wp.kernel(enable_backward=False)
def _rollout_post_step_bookkeeping_kernel(
    rewards: wp.array(dtype=wp.float32),
    reset_buf: wp.array(dtype=wp.uint8),
    out_dones: wp.array(dtype=wp.float32),
    ep_reward_sum: wp.array(dtype=wp.float32),
    ep_timestep_sum: wp.array(dtype=wp.float32),
    ep_finished_reward: wp.array(dtype=wp.float32),
    ep_finished_timesteps: wp.array(dtype=wp.float32),
    ep_finished_count: wp.array(dtype=wp.int64),
    timeout_src: wp.array(dtype=wp.uint8),
    out_tb_mask: wp.array(dtype=wp.float32),
    out_tb_values: wp.array(dtype=wp.float32),
    out_has_timeout: wp.array(dtype=wp.int32),
    num_envs: int,
    do_timeout_bootstrap: int,
):
    tid = wp.tid()
    _rollout_post_step_bookkeeping_native(
        rewards,
        reset_buf,
        out_dones,
        ep_reward_sum,
        ep_timestep_sum,
        ep_finished_reward,
        ep_finished_timesteps,
        ep_finished_count,
        timeout_src,
        out_tb_mask,
        out_tb_values,
        out_has_timeout,
        num_envs,
        do_timeout_bootstrap,
        tid,
    )


@dataclass(frozen=True)
class EpisodeTotals:
    count: int
    reward_total: float
    timestep_total: float

    def __iter__(self):
        yield self.count
        yield self.reward_total
        yield self.timestep_total


class EpisodeStatsAccumulator:
    def __init__(
        self,
        *,
        num_envs: int,
        device: torch.device,
    ) -> None:
        self.reward_sum = torch.zeros(num_envs, device=device)
        self.timestep_sum = torch.zeros(num_envs, device=device)
        self.finished_count = torch.zeros(num_envs, device=device, dtype=torch.int64)
        self.finished_reward = torch.zeros(num_envs, device=device)
        self.finished_timesteps = torch.zeros(num_envs, device=device)
        self.totals = torch.zeros(3, device=device, dtype=torch.float32)
        self.wp_device = wp.get_device(str(device))
        self.reward_sum_wp = wp.from_torch(self.reward_sum, dtype=wp.float32)
        self.timestep_sum_wp = wp.from_torch(self.timestep_sum, dtype=wp.float32)
        self.finished_count_wp = wp.from_torch(self.finished_count, dtype=wp.int64)
        self.finished_reward_wp = wp.from_torch(self.finished_reward, dtype=wp.float32)
        self.finished_timesteps_wp = wp.from_torch(
            self.finished_timesteps, dtype=wp.float32
        )
        self._dummy_has_timeout = (
            torch.zeros(1, device=device, dtype=torch.int32)
            if device.type == "cuda"
            else None
        )
        self._dummy_has_timeout_wp = (
            wp.from_torch(self._dummy_has_timeout, dtype=wp.int32)
            if self._dummy_has_timeout is not None
            else None
        )
        if device.type == "cuda":
            wp.load_module(
                module=_rollout_post_step_bookkeeping_kernel.module,
                device=self.wp_device,
            )

    def launch_update(
        self,
        *,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        num_envs: int,
    ) -> None:
        wp.launch(
            _update_episode_stats_kernel,
            dim=num_envs,
            inputs=[
                rewards,
                dones,
                self.reward_sum_wp,
                self.timestep_sum_wp,
                self.finished_reward_wp,
                self.finished_timesteps_wp,
                self.finished_count_wp,
            ],
            device=self.wp_device,
        )

    def consume_totals(self) -> EpisodeTotals:
        self.totals[0].copy_(self.finished_count.sum(dtype=torch.float32))
        self.totals[1].copy_(self.finished_reward.sum())
        self.totals[2].copy_(self.finished_timesteps.sum())
        totals_cpu = self.totals.cpu()
        self.finished_reward.zero_()
        self.finished_timesteps.zero_()
        self.finished_count.zero_()
        return EpisodeTotals(
            count=int(totals_cpu[0].item()),
            reward_total=float(totals_cpu[1].item()),
            timestep_total=float(totals_cpu[2].item()),
        )


class RolloutTiming:
    def __init__(
        self,
        *,
        device: torch.device,
        rollouts: int,
        env_step_timing_enabled: bool,
    ) -> None:
        self.device = device
        self.rollouts = int(rollouts)
        self.env_step_timing_enabled = bool(env_step_timing_enabled)
        self.env_step_event_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.env_step_cpu_fallback_ns: list[int] = []
        self.env_step_cpu_total_ns = 0
        self.env_step_rollout_estimate_ns_acc = 0
        self.env_step_rollout_estimate_count = 0
        self.rollout_start_event = (
            torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        )
        self.rollout_end_event = (
            torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        )
        self.rollout_timing_pending = False
        self.rollout_wall_start_ns: int | None = None
        self.rollout_wall_elapsed_ns = 0

    def record_rollout_start(self, stream: torch.cuda.Stream) -> None:
        if self.rollout_start_event is None:
            self.rollout_wall_start_ns = perf_counter_ns()
            self.rollout_timing_pending = True
            return
        self.rollout_start_event.record(stream)
        self.rollout_timing_pending = True

    def record_rollout_end(self, stream: torch.cuda.Stream) -> None:
        if self.rollout_end_event is None:
            assert self.rollout_wall_start_ns is not None
            self.rollout_wall_elapsed_ns = (
                perf_counter_ns() - self.rollout_wall_start_ns
            )
            return
        self.rollout_end_event.record(stream)

    def consume_rollout_timing_ns(self) -> int:
        if (
            not self.rollout_timing_pending
            or self.rollout_start_event is None
            or self.rollout_end_event is None
        ):
            if not self.rollout_timing_pending:
                return 0
            self.rollout_timing_pending = False
            self.rollout_wall_start_ns = None
            elapsed_ns = self.rollout_wall_elapsed_ns
            self.rollout_wall_elapsed_ns = 0
            return elapsed_ns
        self.rollout_timing_pending = False
        self.rollout_end_event.synchronize()
        return int(self.rollout_start_event.elapsed_time(self.rollout_end_event) * 1e6)

    def record_env_step_start(self, stream: torch.cuda.Stream | None):
        if not self.env_step_timing_enabled:
            return None
        cpu_start_ns = perf_counter_ns()
        if self.device.type != "cuda" or stream is None:
            return None, None, cpu_start_ns
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record(stream)
        return start_event, end_event, cpu_start_ns

    def record_env_step_end(
        self,
        token: tuple[torch.cuda.Event | None, torch.cuda.Event | None, int] | None,
        stream: torch.cuda.Stream | None,
    ) -> None:
        if token is None:
            return
        start_event, end_event, cpu_start_ns = token
        cpu_elapsed_ns = perf_counter_ns() - cpu_start_ns
        self.env_step_cpu_total_ns += cpu_elapsed_ns
        if start_event is None or end_event is None or stream is None:
            self.env_step_cpu_fallback_ns.append(cpu_elapsed_ns)
            return
        end_event.record(stream)
        self.env_step_event_pairs.append((start_event, end_event))

    def add_rollout_estimate(self, rollout_elapsed_ns: int) -> None:
        if not self.env_step_timing_enabled or rollout_elapsed_ns <= 0:
            return
        self.env_step_rollout_estimate_ns_acc += int(rollout_elapsed_ns)
        self.env_step_rollout_estimate_count += 1

    def log_env_step_timing_marker(self, iterations: int, *, num_envs: int) -> None:
        if not self.env_step_timing_enabled:
            return
        source = "cuda_event_env_step"
        estimated = False
        if self.env_step_event_pairs:
            self.env_step_event_pairs[-1][1].synchronize()
            values_ms = [
                float(start.elapsed_time(end))
                for start, end in self.env_step_event_pairs
            ]
        elif self.env_step_cpu_fallback_ns:
            source = "cpu_wall_env_step"
            values_ms = [value * 1e-6 for value in self.env_step_cpu_fallback_ns]
        elif self.env_step_rollout_estimate_count > 0:
            source = "cuda_event_rollout_body_step_estimate"
            estimated = True
            steps = int(self.env_step_rollout_estimate_count * self.rollouts)
            mean_ms = (self.env_step_rollout_estimate_ns_acc * 1e-6) / max(steps, 1)
            _LOGGER.info(
                "ENV_STEP_TIMING source=%s estimated=%s steps=%d num_envs=%d rollouts=%d iterations=%d total_ms=%.6f mean_ms=%.6f p50_ms=%.6f p95_ms=%.6f cpu_total_ms=%.6f cpu_mean_ms=%.6f",
                source,
                str(estimated).lower(),
                steps,
                num_envs,
                self.rollouts,
                iterations,
                self.env_step_rollout_estimate_ns_acc * 1e-6,
                mean_ms,
                mean_ms,
                mean_ms,
                0.0,
                0.0,
            )
            return
        else:
            return

        values_ms.sort()
        total_ms = sum(values_ms)
        steps = len(values_ms)
        _LOGGER.info(
            "ENV_STEP_TIMING source=%s estimated=%s steps=%d num_envs=%d rollouts=%d iterations=%d total_ms=%.6f mean_ms=%.6f p50_ms=%.6f p95_ms=%.6f cpu_total_ms=%.6f cpu_mean_ms=%.6f",
            source,
            str(estimated).lower(),
            steps,
            num_envs,
            self.rollouts,
            iterations,
            total_ms,
            total_ms / max(steps, 1),
            _percentile_from_sorted_ms(values_ms, 50.0),
            _percentile_from_sorted_ms(values_ms, 95.0),
            self.env_step_cpu_total_ns * 1e-6,
            (self.env_step_cpu_total_ns * 1e-6) / max(steps, 1),
        )


class RolloutRuntime:
    def __init__(
        self,
        *,
        env: Any,
        env_raw: Any,
        env_raw_for_agent: Any,
        agent: TrainingAgent,
        device: torch.device,
        num_envs: int,
        rollouts: int,
        nan_debug_enabled: bool,
        use_torch_act_graph: bool,
        detailed_nsys_nvtx: bool,
        rl_torch_stream: torch.cuda.Stream | None,
        time_limit_bootstrap: bool,
        train_full_video_enabled: bool = False,
        train_full_video_prepare_step: _TrainFullVideoPrepareStep | None = None,
        train_full_video_capture_step: _TrainFullVideoCaptureStep | None = None,
    ) -> None:
        self.env = env
        self.env_raw = env_raw
        self.env_raw_for_agent = env_raw_for_agent
        self.agent = agent
        self._cuda_graph_capture_agent = (
            agent if isinstance(agent, CudaGraphCapturePreparationAgent) else None
        )
        self._observation_normalization_agent = (
            agent if isinstance(agent, ObservationNormalizationAgent) else None
        )
        self._muscle_force_cache_agent = (
            agent if isinstance(agent, MuscleForceCacheAgent) else None
        )
        self.device = device
        self.num_envs = int(num_envs)
        self.rollouts = int(rollouts)
        self.time_limit_bootstrap = bool(time_limit_bootstrap)
        self.use_torch_act_graph = bool(use_torch_act_graph)
        self.detailed_nsys_nvtx = bool(detailed_nsys_nvtx)
        self.train_full_video_prepare_step = train_full_video_prepare_step
        self.train_full_video_capture_step = train_full_video_capture_step
        self.buf = agent.buffer
        initial_state_spec_source = getattr(
            env_raw_for_agent, "get_initial_state_spec", None
        )
        initial_state_enabled = bool(
            callable(initial_state_spec_source)
            and initial_state_spec_source() is not None
        )
        self._initial_state_metadata_source = (
            getattr(env_raw_for_agent, "initial_state_sample_metadata", None)
            if initial_state_enabled
            else None
        )
        self._clear_initial_state_pending = (
            getattr(env_raw_for_agent, "clear_initial_state_pending", None)
            if initial_state_enabled
            else None
        )
        if initial_state_enabled and (
            not callable(self._initial_state_metadata_source)
            or not callable(self._clear_initial_state_pending)
            or not callable(getattr(agent, "store_initial_state_samples", None))
        ):
            raise RuntimeError(
                "learned initial states require matching environment and agent hooks"
            )
        requires_policy_scores = getattr(
            env_raw_for_agent,
            "adaptive_sampling_requires_policy_scores",
            None,
        )
        self._adaptive_level_id_source = getattr(
            env_raw_for_agent,
            "adaptive_sampling_episode_start_unit_indices",
            None,
        )
        self.adaptive_sampling_level_ids = (
            torch.empty(
                (self.rollouts, self.num_envs),
                device=device,
                dtype=torch.long,
            )
            if callable(requires_policy_scores) and bool(requires_policy_scores())
            else None
        )
        if self.adaptive_sampling_level_ids is not None and not callable(
            self._adaptive_level_id_source
        ):
            raise RuntimeError(
                "motion PLR requires adaptive_sampling_episode_start_unit_indices()"
            )
        self._step_terminated = torch.empty(
            (self.rollouts, self.num_envs),
            device=device,
            dtype=torch.bool,
        )
        self._step_truncated = torch.empty_like(self._step_terminated)
        self._rollout_step_io_cache: list[StepIO | None] = [None] * self.rollouts
        self.rollout_env_use_cuda_graph = _configure_rollout_env_cuda_graph_mode(
            env_raw,
            nan_debug_enabled=nan_debug_enabled,
            train_full_video_enabled=bool(train_full_video_enabled),
        )
        self.external_step_capture_window_enabled = _use_external_step_capture_window(
            use_torch_act_graph=self.use_torch_act_graph,
            device=device,
        )
        self.stats = EpisodeStatsAccumulator(num_envs=self.num_envs, device=device)
        self.timing = RolloutTiming(
            device=device,
            rollouts=self.rollouts,
            env_step_timing_enabled=self.detailed_nsys_nvtx,
        )
        self._prepare_terminal_observation_buffer()
        self.use_step_rollout_graphs = bool(
            self.detailed_nsys_nvtx
            and self.use_torch_act_graph
            and device.type == "cuda"
        )
        self.rollout_graph: Any | None = None
        self.rollout_step_graphs: list[Any | None] | None = (
            [None] * self.rollouts if self.use_step_rollout_graphs else None
        )
        self._timeout_bootstrap_graphs: list[Any | None] | None = None
        self._timeout_bootstrap_graph_key: tuple[Any, ...] | None = None
        self._timeout_bootstrap_graph_pool: Any | None = None
        self.wp_stream = None
        self.torch_stream = None
        self._setup_graph_streams(rl_torch_stream)

    @property
    def env_step_timing_enabled(self) -> bool:
        return self.timing.env_step_timing_enabled

    def _setup_graph_streams(self, rl_torch_stream: torch.cuda.Stream | None) -> None:
        if not self.use_torch_act_graph:
            return
        if self.device.type != "cuda":
            _LOGGER.warning(
                "runtime.act_cuda_graph=true requested, but CUDA is unavailable; using eager act_into."
            )
            return
        assert rl_torch_stream is not None
        self.torch_stream = rl_torch_stream
        self.wp_stream = warp_stream_from_torch(self.torch_stream)
        if self.use_step_rollout_graphs:
            _LOGGER.info(
                "Detailed Nsight mode: will capture %d rollout step graphs on first rollout "
                "(act_into + step_with_io + episode stats for each step slot).",
                self.rollouts,
            )
        else:
            _LOGGER.info(
                "Will capture 1 fused rollout graph on first rollout "
                "(act_into + step_with_io + episode stats across %d steps).",
                self.rollouts,
            )

    def consume_episode_totals(self) -> EpisodeTotals:
        return self.stats.consume_totals()

    def consume_rollout_timing_ns(self) -> int:
        return self.timing.consume_rollout_timing_ns()

    def add_env_step_rollout_estimate(self, rollout_elapsed_ns: int) -> None:
        self.timing.add_rollout_estimate(rollout_elapsed_ns)

    def log_env_step_timing_marker(self, iterations: int) -> None:
        self.timing.log_env_step_timing_marker(iterations, num_envs=self.num_envs)

    def invalidate_graphs(self) -> None:
        has_captured_graphs = (
            self.rollout_graph is not None
            or getattr(self, "_timeout_bootstrap_graphs", None) is not None
            or (
                self.rollout_step_graphs is not None
                and any(g is not None for g in self.rollout_step_graphs)
            )
        )
        device = getattr(self, "device", None)
        torch_stream = getattr(self, "torch_stream", None)
        if (
            has_captured_graphs
            and device is not None
            and device.type == "cuda"
            and isinstance(torch_stream, torch.cuda.Stream)
        ):
            torch_stream.synchronize()
        self.rollout_graph = None
        self._rollout_step_io_cache = [None] * self.rollouts
        if self.rollout_step_graphs is not None:
            for graph_idx in range(len(self.rollout_step_graphs)):
                self.rollout_step_graphs[graph_idx] = None
        self._timeout_bootstrap_graphs = None
        self._timeout_bootstrap_graph_key = None
        self._timeout_bootstrap_graph_pool = None
        invalidate_agent_tb = getattr(
            getattr(self, "agent", None), "invalidate_timeout_bootstrap_graphs", None
        )
        if callable(invalidate_agent_tb):
            invalidate_agent_tb()
        cache_agent = getattr(self, "_muscle_force_cache_agent", None)
        if cache_agent is not None:
            cache_agent.mark_muscle_dynamics_lbs_rollout_force_cache_stale()

    def prewarm(self) -> None:
        cache_agent = getattr(self, "_muscle_force_cache_agent", None)
        if cache_agent is not None:
            cache_agent.mark_muscle_dynamics_lbs_rollout_force_cache_stale()
        context = (
            external_step_capture_window(self.env_raw)
            if self.external_step_capture_window_enabled
            else nullcontext()
        )
        with context:
            self._rollout_body(prewarm_only=True)

    def collect(self) -> None:
        cache_agent = getattr(self, "_muscle_force_cache_agent", None)
        if cache_agent is not None:
            cache_agent.mark_muscle_dynamics_lbs_rollout_force_cache_stale()
        context = (
            external_step_capture_window(self.env_raw)
            if self.external_step_capture_window_enabled
            else nullcontext()
        )
        with context:
            self._rollout_body()
        if cache_agent is not None:
            cache_agent.mark_muscle_dynamics_lbs_rollout_force_cache_available()
        self._mark_musclenn_rollout_collected()

    def _prepare_external_step_capture_window(self) -> None:
        if not self.external_step_capture_window_enabled:
            return
        prepare = getattr(self.env_raw, "prepare_step_capture_window", None)
        if callable(prepare):
            prepare()

    def _finalize_external_step_capture_window(self) -> None:
        if not self.external_step_capture_window_enabled:
            return
        finalize = getattr(self.env_raw, "finalize_step_capture_window", None)
        if callable(finalize):
            finalize()

    def _rollout_actions_for_step(self, step: int) -> Any:
        adaptive_level_ids = getattr(self, "adaptive_sampling_level_ids", None)
        if adaptive_level_ids is not None:
            assert callable(self._adaptive_level_id_source)
            adaptive_level_ids[step].copy_(self._adaptive_level_id_source())
        initial_state_metadata = (
            initial_state_metadata_source()
            if callable(
                initial_state_metadata_source := getattr(
                    self, "_initial_state_metadata_source", None
                )
            )
            else None
        )
        if initial_state_metadata is not None:
            (
                start_mask,
                samples,
                component_ids,
                old_log_prob,
                versions,
            ) = initial_state_metadata
            self.agent.store_initial_state_samples(
                step=step,
                mask=start_mask,
                samples=samples,
                component_ids=component_ids,
                old_log_prob=old_log_prob,
                versions=versions,
            )
            assert callable(self._clear_initial_state_pending)
            self._clear_initial_state_pending()
        self.agent.act_into(step)
        install_musubi_replay_payload(self.agent, self.env_raw)
        return self._resolve_rollout_action_binding(step)

    def _resolve_rollout_action_binding(self, step: int) -> torch.Tensor:
        return self.buf.actions[step]

    @staticmethod
    def _action_binding_key(actions: torch.Tensor) -> tuple[Any, ...]:
        return (
            actions.data_ptr(),
            actions.untyped_storage().data_ptr(),
            actions.storage_offset(),
            tuple(actions.shape),
            tuple(actions.stride()),
            actions.dtype,
            actions.device,
        )

    def _prewarm_rollout_step_io_cache(self) -> None:
        for step in range(self.rollouts):
            rollout_actions = self._resolve_rollout_action_binding(step)
            cached = self._rollout_step_io_cache[step]
            if cached is not None:
                if self._action_binding_key(
                    cached.inputs.actions
                ) != self._action_binding_key(rollout_actions):
                    self.invalidate_graphs()
                    raise RuntimeError(
                        "Rollout action storage changed after StepIO prewarm; "
                        "prewarm the rollout runtime again before graph capture."
                    )
                continue
            self._rollout_step_io_cache[step] = self._make_step_io(
                step,
                rollout_actions,
            )

    def _cached_rollout_step_io(self, step: int) -> StepIO:
        step_io = self._rollout_step_io_cache[step]
        if step_io is None:
            raise RuntimeError(
                "Rollout StepIO cache is not prewarmed before graph capture."
            )
        return step_io

    def _run_rollout_step_graph_ops(self, step: int) -> None:
        self._set_musclenn_rollout_step(step)
        with self._nvtx_range("rollout_policy"):
            self._rollout_actions_for_step(step)
        self._prepare_train_full_video_step(step)
        with self._nvtx_range("rollout_env_step"):
            outputs, _ = self.env_raw.step_with_io(
                self._cached_rollout_step_io(step),
                use_cuda_graph=False,
            )
            if self._try_run_fused_post_step_bookkeeping(
                step=step,
                outputs=outputs,
            ):
                return
            self.buf.dones[step, :, 0].copy_(self.env_raw.reset_buf)
            self._copy_terminal_observation(step)
            self._update_observation_normalization(self.buf.obs[step + 1])
        self._capture_train_full_video_step(step)
        self._maybe_apply_time_limit_bootstrap(
            step,
            fallback_time_outs=None,
        )
        with self._nvtx_range("rollout_episode_stats"):
            self.stats.launch_update(
                rewards=outputs.rewards,
                dones=self.env_raw.reset_buf,
                num_envs=self.num_envs,
            )

    @staticmethod
    def _tensor_binding_key(tensor: Any) -> tuple[Any, ...] | None:
        if not isinstance(tensor, torch.Tensor):
            return None
        return (
            int(tensor.data_ptr()),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
        )

    def _fused_timeout_bootstrap_binding_key(
        self,
        *,
        wp_stream: Any,
        terminal_obs: Any,
        terminal_policy_obs: torch.Tensor | None,
        terminal_bootstrap: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        obs_key: tuple[Any, ...]
        if terminal_bootstrap is not None and isinstance(terminal_obs, Mapping):
            obs_key = (
                "asymmetric",
                self._tensor_binding_key(terminal_bootstrap),
                self._tensor_binding_key(terminal_obs.get("policy")),
                self._tensor_binding_key(terminal_obs.get("critic")),
            )
        else:
            obs_key = (
                "policy",
                self._tensor_binding_key(terminal_policy_obs),
            )
        return (
            stream_handle(wp_stream),
            int(self.agent._timeout_bootstrap_any_flag.data_ptr()),
            int(self.agent._timeout_bootstrap_values.data_ptr()),
            int(self.agent._timeout_bootstrap_mask.data_ptr()),
            int(self.agent._timeout_bootstrap_dropped.data_ptr()),
            obs_key,
        )

    @torch.no_grad()
    def _run_fused_timeout_bootstrap_body(
        self,
        *,
        step: int,
        terminal_obs: Any,
        terminal_policy_obs: torch.Tensor | None,
        terminal_bootstrap: torch.Tensor | None,
    ) -> None:
        # Reset the shared flag inside the rare timeout branch so the
        # multi-block bookkeeping kernel needs zero memset on non-timeout steps.
        self.agent._timeout_bootstrap_any_flag.zero_()
        bootstrap_obs = terminal_policy_obs
        if terminal_bootstrap is not None and isinstance(terminal_obs, Mapping):
            copy_agent_observation_into(
                agent=self.agent,
                observations=terminal_obs,
                destination=terminal_bootstrap,
            )
            bootstrap_obs = terminal_bootstrap
        assert isinstance(bootstrap_obs, torch.Tensor)
        self.agent.bootstrap_values_into(
            bootstrap_obs,
            out_values=self.agent._timeout_bootstrap_values[step],
        )
        self.agent._keep_timeout_bootstrap_values(step)

    @torch.no_grad()
    def prepare_timeout_bootstrap_graphs(
        self,
        *,
        wp_stream: Any | None = None,
        steps: Sequence[int] | None = None,
    ) -> bool:
        """Pre-capture timeout-bootstrap conditional child graphs in a private Torch pool.

        Passing a PyTorch-allocating callable directly to ``wp.capture_if``
        captures under Warp's internal conditional body capture ID, which
        PyTorch's ``CUDACachingAllocator`` does not track; temporaries then
        allocate from and return to global pool ``(0, 0)``, corrupting live
        tensors on later replay. Pre-capturing each branch with
        ``capture_warp_graph`` isolates temporaries in a private pool retained
        for the lifetime of the enclosing rollout graph(s).
        """
        if not self.time_limit_bootstrap or self.device.type != "cuda":
            return False
        target_wp_stream = self.wp_stream if wp_stream is None else wp_stream
        if (
            target_wp_stream is None
            or stream_handle(target_wp_stream) == 0
            or torch.cuda.is_current_stream_capturing()
            or not wp.is_conditional_graph_supported()
        ):
            return False

        terminal_obs = getattr(self.env_raw, "terminal_obs_buf", None)
        terminal_policy_obs = (
            terminal_obs.get("policy") if isinstance(terminal_obs, Mapping) else None
        )
        terminal_bootstrap = getattr(self, "_terminal_bootstrap_observations", None)
        supports_fused_tb = getattr(
            self.agent, "_supports_fused_captured_timeout_bootstrap", None
        )
        stats = getattr(self, "stats", None)
        can_use_fused = bool(
            "_try_run_fused_post_step_bookkeeping" not in self.__dict__
            and callable(supports_fused_tb)
            and bool(supports_fused_tb())
            and type(stats) is EpisodeStatsAccumulator
            and "launch_update" not in stats.__dict__
            and getattr(stats, "_dummy_has_timeout_wp", None) is not None
            and getattr(self, "train_full_video_capture_step", None) is None
            and not callable(getattr(self.agent, "observe_transition", None))
            and not isinstance(getattr(self.buf, "terminal_obs", None), torch.Tensor)
            and not callable(getattr(self.agent, "store_terminated_mask", None))
            and (
                (
                    terminal_bootstrap is None
                    and isinstance(terminal_policy_obs, torch.Tensor)
                )
                or (
                    terminal_bootstrap is not None and isinstance(terminal_obs, Mapping)
                )
            )
        )
        if not can_use_fused:
            prepare_agent_tb = getattr(
                self.agent, "prepare_timeout_bootstrap_graphs", None
            )
            bootstrap_obs = (
                terminal_bootstrap
                if terminal_bootstrap is not None and isinstance(terminal_obs, Mapping)
                else terminal_policy_obs
            )
            if callable(prepare_agent_tb) and isinstance(bootstrap_obs, torch.Tensor):
                return bool(
                    prepare_agent_tb(
                        bootstrap_obs,
                        wp_stream=target_wp_stream,
                        steps=steps,
                    )
                )
            return False

        target_steps = (
            range(self.rollouts) if steps is None else tuple(int(s) for s in steps)
        )
        key = self._fused_timeout_bootstrap_binding_key(
            wp_stream=target_wp_stream,
            terminal_obs=terminal_obs,
            terminal_policy_obs=terminal_policy_obs,
            terminal_bootstrap=terminal_bootstrap,
        )
        graphs = self._timeout_bootstrap_graphs
        pool = self._timeout_bootstrap_graph_pool
        if self._timeout_bootstrap_graph_key != key or graphs is None:
            graphs = [None] * self.rollouts
            pool = torch.cuda.graphs.graph_pool_handle()
            self._timeout_bootstrap_graphs = graphs
            self._timeout_bootstrap_graph_key = key
            self._timeout_bootstrap_graph_pool = pool
        elif all(graphs[step] is not None for step in target_steps):
            return True

        existing_torch_stream = getattr(target_wp_stream, "_torch_stream", None)
        torch_stream = (
            existing_torch_stream
            if isinstance(existing_torch_stream, torch.cuda.Stream)
            and stream_handle(existing_torch_stream) == stream_handle(target_wp_stream)
            and str(existing_torch_stream.device) == str(target_wp_stream.device)
            else wp.stream_to_torch(target_wp_stream)
        )
        with wp.ScopedStream(target_wp_stream, sync_enter=False, sync_exit=False):
            with torch.cuda.stream(torch_stream):
                for step in target_steps:
                    if graphs[step] is not None:
                        continue
                    with capture_warp_graph(
                        stream=target_wp_stream, pool=pool
                    ) as capture:
                        self._run_fused_timeout_bootstrap_body(
                            step=step,
                            terminal_obs=terminal_obs,
                            terminal_policy_obs=terminal_policy_obs,
                            terminal_bootstrap=terminal_bootstrap,
                        )
                    graphs[step] = capture.graph
                    del capture
        return True

    def _get_prepared_timeout_bootstrap_graph(
        self,
        *,
        step: int,
        wp_stream: Any,
        terminal_obs: Any,
        terminal_policy_obs: torch.Tensor | None,
        terminal_bootstrap: torch.Tensor | None,
    ) -> Any | None:
        graphs = getattr(self, "_timeout_bootstrap_graphs", None)
        if (
            graphs is None
            or step < 0
            or step >= len(graphs)
            or graphs[step] is None
            or getattr(self, "_timeout_bootstrap_graph_key", None)
            != self._fused_timeout_bootstrap_binding_key(
                wp_stream=wp_stream,
                terminal_obs=terminal_obs,
                terminal_policy_obs=terminal_policy_obs,
                terminal_bootstrap=terminal_bootstrap,
            )
        ):
            return None
        return graphs[step]

    def _try_run_fused_post_step_bookkeeping(
        self,
        *,
        step: int,
        outputs: StepOutputs,
    ) -> bool:
        """Fuse dones copy, episode stats, and timeout-bootstrap mask prep into 1 kernel.

        Also keeps episode stats ahead of the conditional graph barrier
        (``wp.capture_if``) so no kernel stalls behind ``set_conditional_if_handle``,
        and defers asymmetric terminal-obs copy inside the timeout branch.
        """
        device = getattr(self, "device", None)
        stats = getattr(self, "stats", None)
        if (
            device is None
            or device.type != "cuda"
            or type(stats) is not EpisodeStatsAccumulator
            or "launch_update" in stats.__dict__
            or getattr(stats, "_dummy_has_timeout_wp", None) is None
            or getattr(self, "train_full_video_capture_step", None) is not None
            or callable(getattr(self.agent, "observe_transition", None))
            or isinstance(getattr(self.buf, "terminal_obs", None), torch.Tensor)
            or callable(getattr(self.agent, "store_terminated_mask", None))
        ):
            return False
        reset_buf = getattr(self.env_raw, "reset_buf", None)
        dones_step = self.buf.dones[step, :, 0]
        rewards_step = outputs.rewards
        if (
            not isinstance(reset_buf, torch.Tensor)
            or reset_buf.dtype != torch.bool
            or not reset_buf.is_cuda
            or not reset_buf.is_contiguous()
            or reset_buf.numel() != self.num_envs
            or dones_step.dtype != torch.float32
            or not dones_step.is_cuda
            or not dones_step.is_contiguous()
            or not isinstance(rewards_step, torch.Tensor)
            or rewards_step.dtype != torch.float32
            or not rewards_step.is_cuda
            or not rewards_step.is_contiguous()
            or rewards_step.numel() != self.num_envs
            or self.stats._dummy_has_timeout_wp is None
        ):
            return False

        wp_stream = warp_stream_from_torch(torch.cuda.current_stream(self.device))
        do_timeout_bootstrap = 0
        timeout_src: torch.Tensor | None = None
        terminal_obs: Any = None
        terminal_policy_obs: torch.Tensor | None = None
        terminal_bootstrap: torch.Tensor | None = None

        if self.time_limit_bootstrap:
            supports_fused_tb = getattr(
                self.agent, "_supports_fused_captured_timeout_bootstrap", None
            )
            if (
                not callable(supports_fused_tb)
                or not bool(supports_fused_tb())
                or not torch.cuda.is_current_stream_capturing()
                or wp_stream.device.captures.get(wp_stream) is None
                or not wp.is_conditional_graph_supported()
            ):
                return False
            timeout_src = _resolve_time_limit_bootstrap_mask(
                self.env_raw, fallback_time_outs=None
            )
            terminal_obs = getattr(self.env_raw, "terminal_obs_buf", None)
            terminal_policy_obs = (
                terminal_obs.get("policy")
                if isinstance(terminal_obs, Mapping)
                else None
            )
            terminal_bootstrap = getattr(self, "_terminal_bootstrap_observations", None)
            if (
                not isinstance(timeout_src, torch.Tensor)
                or timeout_src.dtype != torch.bool
                or not timeout_src.is_cuda
                or not timeout_src.is_contiguous()
                or timeout_src.numel() != self.num_envs
                or (
                    terminal_bootstrap is None
                    and not isinstance(terminal_policy_obs, torch.Tensor)
                )
                or (
                    terminal_bootstrap is not None
                    and not isinstance(terminal_obs, Mapping)
                )
            ):
                return False
            do_timeout_bootstrap = 1

        self._update_observation_normalization(self.buf.obs[step + 1])

        reset_u8_wp = wp.from_torch(
            reset_buf.reshape(-1).view(torch.uint8), dtype=wp.uint8
        )
        dones_wp = wp.from_torch(dones_step.reshape(-1), dtype=wp.float32)
        rewards_wp = wp.from_torch(rewards_step.reshape(-1), dtype=wp.float32)
        if do_timeout_bootstrap:
            assert timeout_src is not None
            timeout_u8_wp = wp.from_torch(
                timeout_src.reshape(-1).view(torch.uint8), dtype=wp.uint8
            )
            out_tb_mask_wp = self.agent._timeout_bootstrap_mask_step_wp[step]
            out_tb_values_wp = self.agent._timeout_bootstrap_values_step_wp[step]
            out_has_timeout_wp = self.agent._timeout_bootstrap_any_flag_wp
        else:
            timeout_u8_wp = reset_u8_wp
            out_tb_mask_wp = dones_wp
            out_tb_values_wp = dones_wp
            out_has_timeout_wp = self.stats._dummy_has_timeout_wp

        with self._nvtx_range("rollout_post_step_bookkeeping"):
            wp.launch(
                _rollout_post_step_bookkeeping_kernel,
                dim=self.num_envs,
                inputs=[
                    rewards_wp,
                    reset_u8_wp,
                    dones_wp,
                    self.stats.reward_sum_wp,
                    self.stats.timestep_sum_wp,
                    self.stats.finished_reward_wp,
                    self.stats.finished_timesteps_wp,
                    self.stats.finished_count_wp,
                    timeout_u8_wp,
                    out_tb_mask_wp,
                    out_tb_values_wp,
                    out_has_timeout_wp,
                    self.num_envs,
                    do_timeout_bootstrap,
                ],
                block_dim=256,
                device=wp_stream.device,
                stream=wp_stream,
            )

        if do_timeout_bootstrap:
            with self._nvtx_range("rollout_time_limit_bootstrap"):
                child_graph = self._get_prepared_timeout_bootstrap_graph(
                    step=step,
                    wp_stream=wp_stream,
                    terminal_obs=terminal_obs,
                    terminal_policy_obs=terminal_policy_obs,
                    terminal_bootstrap=terminal_bootstrap,
                )
                if child_graph is not None:
                    wp.capture_if(
                        self.agent._timeout_bootstrap_any_flag_wp,
                        on_true=child_graph,
                        stream=wp_stream,
                    )
                else:
                    self._run_fused_timeout_bootstrap_body(
                        step=step,
                        terminal_obs=terminal_obs,
                        terminal_policy_obs=terminal_policy_obs,
                        terminal_bootstrap=terminal_bootstrap,
                    )
        return True

    def _nvtx_range(self, name: str):
        """A range only when the run asked for detailed NVTX.

        `_rollout_body` carried an unconditional `@torch.cuda.nvtx.range`
        decorator, so every rollout pushed and popped a range whether or not
        anyone was profiling, with no way to turn it off. This class already
        gates its other profiling on `detailed_nsys_nvtx`.
        """

        # `getattr` because tests build this runtime partially, the way the
        # playback fixtures do; a runtime that never set the flag is not
        # profiling, so no range is the right answer rather than an
        # AttributeError from inside the rollout body.
        if not getattr(self, "detailed_nsys_nvtx", False):
            return contextlib.nullcontext()
        return torch.cuda.nvtx.range(name)

    def _update_observation_normalization(self, obs: torch.Tensor) -> None:
        agent = self._observation_normalization_agent
        if agent is not None:
            agent.update_observation_normalization(obs)

    def _rollout_body(self, *, prewarm_only: bool = False) -> None:
        with self._nvtx_range("rollout_body"):
            self._rollout_body_inner(prewarm_only=prewarm_only)

    def _rollout_body_inner(self, *, prewarm_only: bool = False) -> None:
        self._prepare_musclenn_rollout_sampling()
        if self.use_torch_act_graph and any(
            step_io is None for step_io in self._rollout_step_io_cache
        ):
            self._prewarm_rollout_step_io_cache()

        if (
            self.use_step_rollout_graphs
            and self.rollout_step_graphs is not None
            and self.wp_stream is not None
            and self.torch_stream is not None
        ):
            if self._cuda_graph_capture_agent is not None:
                self._cuda_graph_capture_agent.prepare_cuda_libraries_for_graph_capture()
            self._run_step_graph_rollout(prewarm_only=prewarm_only)
            return

        if (
            self.use_torch_act_graph
            and self.rollout_graph is None
            and self.wp_stream is not None
            and self.torch_stream is not None
        ):
            if self._cuda_graph_capture_agent is not None:
                self._cuda_graph_capture_agent.prepare_cuda_libraries_for_graph_capture()
            self._capture_fused_rollout(prewarm_only=prewarm_only)
            return

        if prewarm_only:
            return

        if self.rollout_graph is not None:
            self._launch_fused_rollout()
            return

        self._run_eager_rollout()

    def _run_step_graph_rollout(self, *, prewarm_only: bool) -> None:
        assert self.rollout_step_graphs is not None
        assert self.wp_stream is not None
        assert self.torch_stream is not None
        self.torch_stream.wait_stream(torch.cuda.current_stream(self.device))
        captured_any_step_graph = False
        if not prewarm_only:
            self.timing.record_rollout_start(self.torch_stream)
        tb_flag = getattr(self.agent, "_timeout_bootstrap_any_flag", None)
        if isinstance(tb_flag, torch.Tensor):
            with torch.cuda.stream(self.torch_stream):
                tb_flag.zero_()
        with wp.ScopedStream(self.wp_stream, sync_enter=False, sync_exit=False):
            with torch.cuda.stream(self.torch_stream):
                missing_steps = [
                    step
                    for step in range(self.rollouts)
                    if self.rollout_step_graphs[step] is None
                ]
                if missing_steps:
                    self.prepare_timeout_bootstrap_graphs(
                        wp_stream=self.wp_stream,
                        steps=missing_steps,
                    )
                for step in range(self.rollouts):
                    step_range_name = f"rollout_step_graph_{step}"
                    step_graph = self.rollout_step_graphs[step]
                    if step_graph is None:
                        with torch.cuda.nvtx.range(f"capture_{step_range_name}"):
                            with capture_warp_graph(stream=self.wp_stream) as capture:
                                self._run_rollout_step_graph_ops(step)
                        self.rollout_step_graphs[step] = capture.graph
                        captured_any_step_graph = True
                        if not prewarm_only:
                            with torch.cuda.nvtx.range(f"launch_{step_range_name}"):
                                wp.capture_launch(capture.graph, stream=self.wp_stream)
                                wp.synchronize_stream(self.wp_stream)
                    elif not prewarm_only:
                        with torch.cuda.nvtx.range(f"replay_{step_range_name}"):
                            wp.capture_launch(step_graph, stream=self.wp_stream)
                            wp.synchronize_stream(self.wp_stream)
        if prewarm_only:
            self.torch_stream.synchronize()
        else:
            self.timing.record_rollout_end(self.torch_stream)
            torch.cuda.current_stream(self.device).wait_stream(self.torch_stream)
        if captured_any_step_graph:
            _LOGGER.info("Captured rollout step graphs for detailed Nsight mode")

    def _capture_fused_rollout(self, *, prewarm_only: bool) -> None:
        assert self.wp_stream is not None
        assert self.torch_stream is not None
        self.torch_stream.wait_stream(torch.cuda.current_stream(self.device))
        tb_flag = getattr(self.agent, "_timeout_bootstrap_any_flag", None)
        if isinstance(tb_flag, torch.Tensor):
            with torch.cuda.stream(self.torch_stream):
                tb_flag.zero_()
        with wp.ScopedStream(self.wp_stream, sync_enter=False, sync_exit=False):
            with torch.cuda.stream(self.torch_stream):
                self.prepare_timeout_bootstrap_graphs(wp_stream=self.wp_stream)
                with torch.cuda.nvtx.range("capture_rollout_graph"):
                    with capture_warp_graph(stream=self.wp_stream) as capture:
                        for step in range(self.rollouts):
                            self._run_rollout_step_graph_ops(step)
                if not prewarm_only:
                    self.timing.record_rollout_start(self.torch_stream)
                    with torch.cuda.nvtx.range("launch_rollout_graph"):
                        wp.capture_launch(capture.graph, stream=self.wp_stream)
                        if self.detailed_nsys_nvtx:
                            wp.synchronize_stream(self.wp_stream)
                    self.timing.record_rollout_end(self.torch_stream)
        self.rollout_graph = capture.graph
        if prewarm_only:
            self.torch_stream.synchronize()
        else:
            torch.cuda.current_stream(self.device).wait_stream(self.torch_stream)
        _LOGGER.info("Captured fused rollout graph")

    def _launch_fused_rollout(self) -> None:
        assert self.wp_stream is not None
        assert self.torch_stream is not None
        self.torch_stream.wait_stream(torch.cuda.current_stream(self.device))
        self.timing.record_rollout_start(self.torch_stream)
        with torch.cuda.nvtx.range("replay_rollout_graph"):
            wp.capture_launch(self.rollout_graph, stream=self.wp_stream)
            if self.detailed_nsys_nvtx:
                wp.synchronize_stream(self.wp_stream)
        self.timing.record_rollout_end(self.torch_stream)
        torch.cuda.current_stream(self.device).wait_stream(self.torch_stream)

    def _run_eager_rollout(self) -> None:
        current_stream = (
            torch.cuda.current_stream(self.device)
            if self.device.type == "cuda"
            else None
        )
        self.timing.record_rollout_start(current_stream)
        with torch.cuda.nvtx.range("rollout_eager"):
            for step in range(self.rollouts):
                step_range_name = (
                    f"rollout_step_{step}"
                    if self.detailed_nsys_nvtx
                    else "rollout_step"
                )
                with self._nvtx_range(step_range_name):
                    self._set_musclenn_rollout_step(step)
                    with self._nvtx_range("rollout_policy"):
                        rollout_actions = self._rollout_actions_for_step(step)
                    self._run_step_with_io_env_step(
                        step=step,
                        rollout_actions=rollout_actions,
                        current_stream=current_stream,
                    )
        self.timing.record_rollout_end(current_stream)

    def _run_step_with_io_env_step(
        self,
        *,
        step: int,
        rollout_actions: Any,
        current_stream: torch.cuda.Stream | None,
    ) -> None:
        env_step_timing_token = self.timing.record_env_step_start(current_stream)
        self._prepare_train_full_video_step(step)
        with self._nvtx_range("rollout_env_step"):
            outputs, _ = self.env_raw.step_with_io(
                self._make_step_io(step, rollout_actions),
                use_cuda_graph=self.rollout_env_use_cuda_graph,
            )
            self.buf.dones[step, :, 0].copy_(self.env_raw.reset_buf)
            self._copy_terminal_observation(step)
            self._update_observation_normalization(self.buf.obs[step + 1])
        self.timing.record_env_step_end(env_step_timing_token, current_stream)
        self._capture_train_full_video_step(step)
        self._maybe_apply_time_limit_bootstrap(step, fallback_time_outs=None)
        self._launch_episode_stats(
            rewards_ref=outputs.rewards,
            dones_ref=self.env_raw.reset_buf,
        )

    def _make_step_io(self, step: int, rollout_actions: Any) -> StepIO:
        return StepIO(
            inputs=StepInputs(actions=rollout_actions),
            outputs=StepOutputs(
                observations=agent_observation_output_views(
                    agent=self.agent,
                    destination=self.buf.obs[step + 1],
                ),
                rewards=self.buf.rewards[step, :, 0],
                terminated=self._step_terminated[step],
                truncated=self._step_truncated[step],
            ),
        )

    def _prepare_train_full_video_step(self, step: int) -> None:
        prepare_step = getattr(self, "train_full_video_prepare_step", None)
        if callable(prepare_step):
            prepare_step(int(step))

    def _capture_train_full_video_step(self, step: int) -> None:
        capture_step = getattr(self, "train_full_video_capture_step", None)
        if callable(capture_step):
            capture_step(int(step))

    def _prepare_terminal_observation_buffer(self) -> None:
        self._terminal_bootstrap_observations: torch.Tensor | None = None
        terminal_obs = getattr(self.buf, "terminal_obs", None)
        agent_bootstrap = getattr(
            self.agent,
            "store_time_limit_bootstrap_values",
            None,
        )
        needs_terminal_obs = isinstance(terminal_obs, torch.Tensor) or (
            self.time_limit_bootstrap and callable(agent_bootstrap)
        )
        if not needs_terminal_obs:
            return
        prepare = getattr(self.env_raw, "prepare_terminal_observation_buffer", None)
        if callable(prepare):
            prepare()
        if (
            self.time_limit_bootstrap
            and callable(agent_bootstrap)
            and bool(getattr(self.agent, "asymmetric_observations", False))
        ):
            self._terminal_bootstrap_observations = torch.empty_like(self.buf.obs[0])
            copy_agent_observation_into(
                agent=self.agent,
                observations=self.env_raw.terminal_obs_buf,
                destination=self._terminal_bootstrap_observations,
            )

    def _copy_terminal_observation(self, step: int) -> None:
        destination = getattr(self.buf, "terminal_obs", None)
        source = getattr(self.env_raw, "terminal_obs_buf", None)
        if not isinstance(destination, torch.Tensor) or not isinstance(source, Mapping):
            return
        source_policy = source.get("policy")
        if not isinstance(source_policy, torch.Tensor):
            return
        destination[int(step)].copy_(source_policy)

    def _launch_episode_stats(
        self,
        *,
        rewards_ref: torch.Tensor,
        dones_ref: torch.Tensor,
    ) -> None:
        with self._nvtx_range("rollout_episode_stats"):
            self.stats.launch_update(
                rewards=rewards_ref,
                dones=dones_ref,
                num_envs=self.num_envs,
            )

    def _maybe_apply_time_limit_bootstrap(
        self,
        step: int,
        *,
        fallback_time_outs: torch.Tensor | None,
    ) -> None:
        if not self.time_limit_bootstrap:
            return
        with self._nvtx_range("rollout_time_limit_bootstrap"):
            timeout_mask = _resolve_time_limit_bootstrap_mask(
                self.env_raw,
                fallback_time_outs=fallback_time_outs,
            ).to(dtype=self.buf.rewards.dtype)
            store_terminated = getattr(self.agent, "store_terminated_mask", None)
            if callable(store_terminated):
                store_terminated(step, self._step_terminated[step])
            store_bootstrap_values = getattr(
                self.agent,
                "store_time_limit_bootstrap_values",
                None,
            )
            terminal_obs = getattr(self.env_raw, "terminal_obs_buf", None)
            terminal_policy_obs = (
                terminal_obs.get("policy")
                if isinstance(terminal_obs, Mapping)
                else None
            )
            terminal_bootstrap = getattr(self, "_terminal_bootstrap_observations", None)
            if terminal_bootstrap is not None and isinstance(terminal_obs, Mapping):
                copy_agent_observation_into(
                    agent=self.agent,
                    observations=terminal_obs,
                    destination=terminal_bootstrap,
                )
                terminal_policy_obs = terminal_bootstrap
            if (
                callable(store_bootstrap_values)
                and isinstance(terminal_policy_obs, torch.Tensor)
                and bool(
                    store_bootstrap_values(
                        step,
                        terminal_policy_obs,
                        timeout_mask,
                    )
                )
            ):
                return
            store_bootstrap = getattr(
                self.agent,
                "store_time_limit_bootstrap_mask",
                None,
            )
            if callable(store_bootstrap) and bool(store_bootstrap(step, timeout_mask)):
                return
            self.buf.rewards[step, :, 0].add_(
                float(self.agent.discount_factor)
                * self.buf.values[step, :, 0]
                * timeout_mask
            )

    def _set_musclenn_rollout_step(self, step: int) -> None:
        set_musclenn_rollout_step = getattr(
            self.env_raw_for_agent, "set_musclenn_rollout_step", None
        )
        if callable(set_musclenn_rollout_step):
            set_musclenn_rollout_step(step)

    def _prepare_musclenn_rollout_sampling(self) -> None:
        prepare_musclenn_rollout_sampling = getattr(
            self.env_raw_for_agent, "prepare_musclenn_rollout_sampling", None
        )
        if callable(prepare_musclenn_rollout_sampling):
            prepare_musclenn_rollout_sampling()

    def _mark_musclenn_rollout_collected(self) -> None:
        mark_musclenn_rollout_collected = getattr(
            self.env_raw_for_agent, "mark_musclenn_rollout_collected", None
        )
        if callable(mark_musclenn_rollout_collected):
            mark_musclenn_rollout_collected()


def _configure_rollout_env_cuda_graph_mode(
    env_raw: Any,
    *,
    nan_debug_enabled: bool,
    train_full_video_enabled: bool = False,
) -> bool | None:
    if not (nan_debug_enabled or train_full_video_enabled):
        return None

    reasons: list[str] = []
    if nan_debug_enabled:
        reasons.append("nan_debug finite checks")
    if train_full_video_enabled:
        reasons.append("full train video capture")
    _LOGGER.info(
        "Preserving env.use_cuda_graph for %s; graph/compile must stay enabled and any incompatibility should be fixed in the graph-safe path.",
        " + ".join(reasons),
    )
    return None


def _resolve_time_limit_bootstrap_mask(
    env_raw: Any,
    *,
    fallback_time_outs: torch.Tensor | None,
) -> torch.Tensor:
    bootstrap_time_outs = getattr(env_raw, "bootstrap_time_outs", None)
    if isinstance(bootstrap_time_outs, torch.Tensor):
        return bootstrap_time_outs
    if fallback_time_outs is not None:
        return fallback_time_outs
    return env_raw.reset_time_outs


def _percentile_from_sorted_ms(values_ms: list[float], pct: float) -> float:
    if not values_ms:
        return float("nan")
    if len(values_ms) == 1:
        return values_ms[0]
    pos = (len(values_ms) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(values_ms) - 1)
    frac = pos - lo
    return values_ms[lo] * (1.0 - frac) + values_ms[hi] * frac
