"""Single-CTA-per-env fused LBS fixed-1 forward and backward CUDA kernels.

For single-body-attachment (fixed1), unwrapped, non-force-velocity models with
``body_count <= FUSED_ENV_MAX_BODIES``,
``apply_segment_count <= FUSED_ENV_MAX_APPLY_SEGMENTS``, and
``muscle_count <= FUSED_ENV_MAX_MUSCLES``, one cooperative block per
environment caches body transforms, cross-body segment vectors, and the 6-DOF
body wrench/adjoint tree in compile-sized shared memory while reducing
body-homogeneous endpoint chunks in registers followed by a single warp scan.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch
import warp as wp

from instantmimic.utils.warp_kernels import expose_kernel_name

FUSED_ENV_MAX_BODIES = 32
FUSED_ENV_MAX_APPLY_SEGMENTS = 512
FUSED_ENV_MAX_MUSCLES = 512
FUSED_ENV_BLOCK_DIM = 96

_BODY_BUCKETS = (8, 16, 24, 26, 32)
_APPLY_SEG_BUCKETS = (64, 128, 256, 388, 512)
_MUSCLE_BUCKETS = (64, 128, 160, 256, 288, 512)

_CUH_PATH = Path(__file__).with_name("lbs_fused_env_fixed1.cuh")


def _select_bucket(count: int, buckets: tuple[int, ...]) -> int:
    value = max(int(count), 1)
    for cap in buckets:
        if value <= cap:
            return cap
    return buckets[-1]


def body_bucket_for(body_count: int) -> int:
    return _select_bucket(body_count, _BODY_BUCKETS)


def apply_segment_bucket_for(apply_segment_count: int) -> int:
    return _select_bucket(apply_segment_count, _APPLY_SEG_BUCKETS)


def muscle_bucket_for(muscle_count: int) -> int:
    return _select_bucket(muscle_count, _MUSCLE_BUCKETS)


def _build_body_homogeneous_chunks(
    event_bodies: list[int],
    target_chunks: int = FUSED_ENV_BLOCK_DIM,
) -> list[tuple[int, int, int]]:
    """Partition body-sorted events into <= target_chunks single-body chunks."""
    if not event_bodies:
        return []
    runs: list[tuple[int, int, int]] = []
    start = 0
    cur_body = event_bodies[0]
    for idx, body in enumerate(event_bodies):
        if body != cur_body:
            runs.append((cur_body, start, idx))
            cur_body = body
            start = idx
    runs.append((cur_body, start, len(event_bodies)))
    if len(runs) > target_chunks:
        raise ValueError("The chunk limit must hold at least one chunk per body")

    # Choose the smallest max events/chunk so total chunks fit in target_chunks.
    max_per_chunk = 1
    while (
        sum(
            (end - begin + max_per_chunk - 1) // max_per_chunk for _, begin, end in runs
        )
        > target_chunks
    ):
        max_per_chunk += 1

    chunks: list[tuple[int, int, int]] = []
    for body, begin, end in runs:
        pos = begin
        while pos < end:
            nxt = min(pos + max_per_chunk, end)
            chunks.append((body, pos, nxt))
            pos = nxt
    if len(chunks) > target_chunks:
        raise ValueError(
            f"Body-homogeneous chunking produced {len(chunks)} chunks, "
            f"exceeding target_chunks={target_chunks}."
        )
    return chunks


@dataclass(frozen=True)
class FusedEnvMetadata:
    """Device-resident static tables for single-CTA fused LBS fixed-1 kernels."""

    body_dof_offsets: wp.array
    body_dof_torque_idx: wp.array
    body_level: wp.array
    body_child_offsets: wp.array
    body_child_ids: wp.array
    apply_seg_meta: wp.array
    apply_seg_lw0: wp.array
    apply_seg_lw1: wp.array
    event_seg_muscle: wp.array
    event_local_signed_w: wp.array
    event_chunks: wp.array
    rigid_const_length: wp.array
    muscle_order: wp.array
    chunk_count: int
    tree_levels: int
    has_rigid_const_lengths: bool


def build_fused_env_metadata(
    *,
    dof_bodyid: torch.Tensor,
    all_muscle_segment_offsets: torch.Tensor,
    apply_muscle_segment_offsets: torch.Tensor,
    apply_segment_muscle_idx: torch.Tensor,
    apply_segment_start_idx: torch.Tensor,
    apply_segment_end_idx: torch.Tensor,
    waypoint_attachment_body2: torch.Tensor,
    waypoint_attachment_local_weight0: torch.Tensor,
    body_count: int,
    muscle_count: int,
    root_dof_count: int,
    torque_dim: int,
    all_segment_start_is_segment_plus_muscle: bool,
    device: torch.device | str,
    body_parentid: torch.Tensor | None = None,
) -> FusedEnvMetadata:
    """Build per-body DOF CSR, body-chunked events, and rigid length offsets."""
    wp_device = wp.get_device(str(torch.device(device)))
    if wp_device.is_capturing:
        raise RuntimeError(
            "fused-env LBS metadata must be prepared before graph capture"
        )

    dof_bodies = dof_bodyid.detach().cpu().numpy().astype(np.int32)
    per_body: list[list[int]] = [[] for _ in range(int(body_count))]
    for torque_idx in range(int(torque_dim)):
        dof = torque_idx + int(root_dof_count)
        body = int(dof_bodies[dof])
        if 0 <= body < int(body_count):
            per_body[body].append(torque_idx)
    dof_offsets = np.zeros(int(body_count) + 1, dtype=np.int32)
    dof_indices: list[int] = []
    for body, entries in enumerate(per_body):
        dof_offsets[body + 1] = dof_offsets[body] + len(entries)
        dof_indices.extend(entries)
    dof_indices_np = (
        np.asarray(dof_indices, dtype=np.int32)
        if dof_indices
        else np.zeros(1, dtype=np.int32)
    )

    seg_muscles = apply_segment_muscle_idx.detach().cpu().numpy().astype(np.int32)
    starts = apply_segment_start_idx.detach().cpu().numpy().astype(np.int32)
    ends = apply_segment_end_idx.detach().cpu().numpy().astype(np.int32)
    wp_body2 = waypoint_attachment_body2.detach().cpu().numpy().astype(np.int32)
    wp_lw0 = waypoint_attachment_local_weight0.detach().cpu().numpy().astype(np.float32)
    apply_seg_count = int(starts.shape[0])

    raw_events: list[tuple[int, int, int, float, float, float, float]] = []
    if apply_seg_count > 0:
        apply_seg_meta_np = np.zeros(apply_seg_count, dtype=np.int32)
        apply_seg_lw0_np = np.zeros((apply_seg_count, 4), dtype=np.float32)
        apply_seg_lw1_np = np.zeros((apply_seg_count, 4), dtype=np.float32)
    else:
        apply_seg_meta_np = np.zeros(1, dtype=np.int32)
        apply_seg_lw0_np = np.zeros((1, 4), dtype=np.float32)
        apply_seg_lw1_np = np.zeros((1, 4), dtype=np.float32)

    for seg in range(apply_seg_count):
        m = int(seg_muscles[seg])
        wp0 = int(starts[seg])
        wp1 = int(ends[seg])
        b0 = int(wp_body2[wp0, 0])
        b1 = int(wp_body2[wp1, 0])
        lw0 = wp_lw0[wp0]
        lw1 = wp_lw0[wp1]
        is_chained = (
            1
            if seg > 0 and int(seg_muscles[seg - 1]) == m and int(ends[seg - 1]) == wp0
            else 0
        )
        apply_seg_meta_np[seg] = np.int32(
            (b0 & 0x7F) | (is_chained << 7) | ((b1 & 0xFF) << 8) | ((m & 0xFFFF) << 16)
        )
        apply_seg_lw0_np[seg] = lw0
        apply_seg_lw1_np[seg] = lw1
        raw_events.append(
            (b0, seg, m, float(lw0[0]), float(lw0[1]), float(lw0[2]), float(lw0[3]))
        )
        raw_events.append(
            (b1, seg, m, float(lw1[0]), float(lw1[1]), float(lw1[2]), -float(lw1[3]))
        )

    # Body tree depth and direct-child CSR for zero-atomic Warp-0 tree folds.
    nb = int(body_count)
    if body_parentid is not None:
        parents_np = body_parentid.detach().cpu().numpy().astype(np.int32)
    else:
        parents_np = np.zeros(nb, dtype=np.int32)
    body_level_np = np.zeros(max(nb, 1), dtype=np.int32)
    children: list[list[int]] = [[] for _ in range(nb)]
    for b in range(nb):
        p = int(parents_np[b]) if b < parents_np.shape[0] else 0
        if 0 <= p < nb and p != b:
            children[p].append(b)
    # Compute depth from roots (handles arbitrary parent ordering).
    computed = [False] * nb

    def _depth(body_i: int) -> int:
        if computed[body_i]:
            return int(body_level_np[body_i])
        p = int(parents_np[body_i]) if body_i < parents_np.shape[0] else 0
        if p < 0 or p >= nb or p == body_i:
            d = 0
        else:
            d = _depth(p) + 1
        body_level_np[body_i] = d
        computed[body_i] = True
        return d

    max_depth = 0
    for b in range(nb):
        max_depth = max(max_depth, _depth(b))
    tree_levels = max_depth + 1
    child_offsets_np = np.zeros(nb + 1, dtype=np.int32)
    child_ids: list[int] = []
    for b in range(nb):
        child_offsets_np[b + 1] = child_offsets_np[b] + len(children[b])
        child_ids.extend(children[b])
    child_ids_np = (
        np.asarray(child_ids, dtype=np.int32)
        if child_ids
        else np.zeros(1, dtype=np.int32)
    )
    raw_events.sort(key=lambda item: (item[0], item[1]))
    event_count = len(raw_events)
    if event_count > 0:
        event_seg_muscle_np = np.asarray(
            [(m << 16) | s for _, s, m, *_ in raw_events], dtype=np.int32
        )
        event_local_sw_np = np.asarray(
            [[lx, ly, lz, sw] for _, _, _, lx, ly, lz, sw in raw_events],
            dtype=np.float32,
        )
        chunks = _build_body_homogeneous_chunks([b for b, *_ in raw_events])
        chunks_np = np.asarray(chunks, dtype=np.int32)
    else:
        event_seg_muscle_np = np.zeros(1, dtype=np.int32)
        event_local_sw_np = np.zeros((1, 4), dtype=np.float32)
        chunks = []
        chunks_np = np.zeros((1, 3), dtype=np.int32)

    # Fold rigid same-body segments (b0 == b1 and w0 == w1) into per-muscle constants.
    all_off = all_muscle_segment_offsets.detach().cpu().numpy().astype(np.int32)
    app_off = apply_muscle_segment_offsets.detach().cpu().numpy().astype(np.int32)
    rigid_const_len = np.zeros(max(int(muscle_count), 1), dtype=np.float32)
    has_rigid_const_lengths = bool(
        all_segment_start_is_segment_plus_muscle
        and all_off.shape[0] == int(muscle_count) + 1
        and app_off.shape[0] == int(muscle_count) + 1
    )
    if has_rigid_const_lengths:
        matched = 0
        for m in range(int(muscle_count)):
            app_pairs = {
                (int(starts[a_seg]), int(ends[a_seg]))
                for a_seg in range(int(app_off[m]), int(app_off[m + 1]))
            }
            const_sum = 0.0
            for seg in range(int(all_off[m]), int(all_off[m + 1])):
                wp0 = seg + m
                wp1 = seg + m + 1
                if (wp0, wp1) in app_pairs:
                    matched += 1
                    continue
                b0 = int(wp_body2[wp0, 0])
                b1 = int(wp_body2[wp1, 0])
                w0 = float(wp_lw0[wp0, 3])
                w1 = float(wp_lw0[wp1, 3])
                if b0 != b1 or w0 != w1:
                    has_rigid_const_lengths = False
                    break
                diff = wp_lw0[wp1, :3].astype(np.float64) - wp_lw0[wp0, :3].astype(
                    np.float64
                )
                len_sq = float(w0 * w0) * float(np.dot(diff, diff))
                const_sum += len_sq / math.sqrt(max(len_sq, 1.0e-16))
            if not has_rigid_const_lengths:
                break
            rigid_const_len[m] = np.float32(const_sum)
        if matched != apply_seg_count:
            has_rigid_const_lengths = False

    # Sort muscles descending by apply-segment count so every warp processes
    # uniform segment counts in Stage 2 (eliminating intra-warp tail stalls).
    if int(muscle_count) > 0 and app_off.shape[0] == int(muscle_count) + 1:
        seg_counts = np.diff(app_off)
        muscle_order_np = np.asarray(
            sorted(range(int(muscle_count)), key=lambda m: (-int(seg_counts[m]), m)),
            dtype=np.int32,
        )
    else:
        muscle_order_np = np.arange(max(int(muscle_count), 1), dtype=np.int32)

    return FusedEnvMetadata(
        body_dof_offsets=wp.array(dof_offsets, dtype=wp.int32, device=wp_device),
        body_dof_torque_idx=wp.array(dof_indices_np, dtype=wp.int32, device=wp_device),
        body_level=wp.array(body_level_np, dtype=wp.int32, device=wp_device),
        body_child_offsets=wp.array(child_offsets_np, dtype=wp.int32, device=wp_device),
        body_child_ids=wp.array(child_ids_np, dtype=wp.int32, device=wp_device),
        apply_seg_meta=wp.array(apply_seg_meta_np, dtype=wp.int32, device=wp_device),
        apply_seg_lw0=wp.array(apply_seg_lw0_np, dtype=wp.vec4, device=wp_device),
        apply_seg_lw1=wp.array(apply_seg_lw1_np, dtype=wp.vec4, device=wp_device),
        event_seg_muscle=wp.array(
            event_seg_muscle_np, dtype=wp.int32, device=wp_device
        ),
        event_local_signed_w=wp.array(
            event_local_sw_np, dtype=wp.vec4, device=wp_device
        ),
        event_chunks=wp.array(chunks_np, dtype=wp.vec3i, device=wp_device),
        rigid_const_length=wp.array(
            rigid_const_len, dtype=wp.float32, device=wp_device
        ),
        muscle_order=wp.array(muscle_order_np, dtype=wp.int32, device=wp_device),
        chunk_count=len(chunks),
        tree_levels=tree_levels,
        has_rigid_const_lengths=has_rigid_const_lengths,
    )


def _load_cuh_source(replacements: dict[str, str]) -> str:
    source = _CUH_PATH.read_text(encoding="utf-8")
    for token, value in replacements.items():
        source = source.replace(token, value)
    return source


@cache
def make_lbs_cached_force_fused_env_fixed1_kernel(
    direct_force: bool = False,
    *,
    include_passive_force: bool = False,
    body_cap: int = FUSED_ENV_MAX_BODIES,
    apply_seg_cap: int = FUSED_ENV_MAX_APPLY_SEGMENTS,
):
    direct_flag = 1 if bool(direct_force) else 0
    passive_flag = 1 if (not direct_flag and bool(include_passive_force)) else 0
    b_cap = body_bucket_for(body_cap)
    s_cap = apply_segment_bucket_for(apply_seg_cap)
    suffix = f"{'direct' if direct_flag else 'act'}_p{passive_flag}_b{b_cap}_s{s_cap}"
    native_source = _load_cuh_source(
        {
            "__INSTANTMIMIC_FUSED_MODE__": "0",
            "__INSTANTMIMIC_DIRECT_FORCE__": str(direct_flag),
            "__INSTANTMIMIC_INCLUDE_PASSIVE__": str(passive_flag),
            "__INSTANTMIMIC_MAX_BODIES__": str(b_cap),
            "__INSTANTMIMIC_MAX_APPLY_SEGS__": str(s_cap),
            "__INSTANTMIMIC_MAX_MUSCLES__": "1",
        }
    )

    def _native_impl(
        env_idx: int,
        lane_idx: int,
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        subtree_com: wp.array2d(dtype=wp.vec3),
        cdof: wp.array3d(dtype=wp.float32),
        unit_force_magnitude: wp.array2d(dtype=wp.float32),
        passive_force_magnitude: wp.array2d(dtype=wp.float32),
        activation: wp.array2d(dtype=wp.float32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        event_seg_muscle: wp.array(dtype=wp.int32),
        event_local_signed_w: wp.array(dtype=wp.vec4),
        event_chunks: wp.array(dtype=wp.vec3i),
        body_rootid: wp.array(dtype=wp.int32),
        dof_bodyid: wp.array(dtype=wp.int32),
        body_level: wp.array(dtype=wp.int32),
        body_child_offsets: wp.array(dtype=wp.int32),
        body_child_ids: wp.array(dtype=wp.int32),
        levels: int,
        body_count: int,
        apply_segment_count: int,
        chunk_count: int,
        root_dof_count: int,
        torque_dim: int,
        mean_out: wp.array2d(dtype=wp.float32),
    ): ...

    native_name = f"native_lbs_cached_force_fused_env_fixed1_{suffix}"
    _native_impl.__name__ = native_name
    _native_impl.__qualname__ = native_name
    native_fn = wp.func_native(native_source)(_native_impl)

    def _kernel(
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        subtree_com: wp.array2d(dtype=wp.vec3),
        cdof: wp.array3d(dtype=wp.float32),
        unit_force_magnitude: wp.array2d(dtype=wp.float32),
        passive_force_magnitude: wp.array2d(dtype=wp.float32),
        activation: wp.array2d(dtype=wp.float32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        event_seg_muscle: wp.array(dtype=wp.int32),
        event_local_signed_w: wp.array(dtype=wp.vec4),
        event_chunks: wp.array(dtype=wp.vec3i),
        body_rootid: wp.array(dtype=wp.int32),
        dof_bodyid: wp.array(dtype=wp.int32),
        body_level: wp.array(dtype=wp.int32),
        body_child_offsets: wp.array(dtype=wp.int32),
        body_child_ids: wp.array(dtype=wp.int32),
        levels: int,
        body_count: int,
        apply_segment_count: int,
        chunk_count: int,
        root_dof_count: int,
        torque_dim: int,
        mean_out: wp.array2d(dtype=wp.float32),
    ):
        env_idx, lane_idx = wp.tid()
        native_fn(
            env_idx,
            lane_idx,
            body_pos,
            body_quat,
            subtree_com,
            cdof,
            unit_force_magnitude,
            passive_force_magnitude,
            activation,
            apply_seg_meta,
            apply_seg_lw0,
            apply_seg_lw1,
            event_seg_muscle,
            event_local_signed_w,
            event_chunks,
            body_rootid,
            dof_bodyid,
            body_level,
            body_child_offsets,
            body_child_ids,
            levels,
            body_count,
            apply_segment_count,
            chunk_count,
            root_dof_count,
            torque_dim,
            mean_out,
        )

    kernel_name = f"eval_lbs_cached_force_fused_env_fixed1_{suffix}_kernel"
    _kernel.__name__ = kernel_name
    _kernel.__qualname__ = kernel_name
    return wp.kernel(enable_backward=False)(expose_kernel_name(_kernel))


@cache
def make_lbs_full_force_fused_env_fixed1_kernel(
    *,
    include_passive_force: bool,
    passive_force_model_id: int = 0,
    passive_force_param0: float = 5.5,
    passive_force_param1: float = 0.3,
    active_force_model: tuple[float, float, float] = (0.0, 0.45, 0.0),
    body_cap: int = FUSED_ENV_MAX_BODIES,
    apply_seg_cap: int = FUSED_ENV_MAX_APPLY_SEGMENTS,
    muscle_cap: int = FUSED_ENV_MAX_MUSCLES,
):
    active_type, active_param0, active_param1 = (float(v) for v in active_force_model)
    if active_type > 1.5:
        native_active_model = 2
        native_active_param0 = 0.0
        native_active_param1 = 0.0
    elif active_type < 0.5:
        native_active_model = 0
        native_active_param0 = 1.0 / active_param0
        native_active_param1 = 0.0
    else:
        native_active_model = 1
        native_active_param0 = active_param0
        native_active_param1 = active_param1
    if not include_passive_force:
        native_passive_model = 0
        native_passive_param0 = 0.0
        native_passive_param1 = 0.0
    elif int(passive_force_model_id) == 0:
        native_passive_model = 1
        native_passive_param0 = float(passive_force_param0) / float(
            passive_force_param1
        )
        native_passive_param1 = 1.0 / math.expm1(float(passive_force_param0))
    elif int(passive_force_model_id) == 1:
        native_passive_model = 2
        native_passive_param0 = 2.0 / (float(passive_force_param0) - 1.0)
        native_passive_param1 = float(passive_force_param1)
    else:
        raise ValueError(
            f"Unsupported passive force model id {passive_force_model_id!r}"
        )

    b_cap = body_bucket_for(body_cap)
    s_cap = apply_segment_bucket_for(apply_seg_cap)
    m_cap = muscle_bucket_for(muscle_cap)
    key = (
        native_active_model,
        native_active_param0,
        native_active_param1,
        native_passive_model,
        native_passive_param0,
        native_passive_param1,
        b_cap,
        s_cap,
        m_cap,
    )
    suffix = hashlib.sha1(repr(key).encode("utf-8")).hexdigest()[:12]
    native_source = _load_cuh_source(
        {
            "__INSTANTMIMIC_FUSED_MODE__": "1",
            "__INSTANTMIMIC_MAX_BODIES__": str(b_cap),
            "__INSTANTMIMIC_MAX_APPLY_SEGS__": str(s_cap),
            "__INSTANTMIMIC_MAX_MUSCLES__": str(m_cap),
            "__INSTANTMIMIC_ACTIVE_MODEL__": str(native_active_model),
            "__INSTANTMIMIC_ACTIVE_PARAM0__": f"{native_active_param0:.9e}f",
            "__INSTANTMIMIC_ACTIVE_PARAM1__": f"{native_active_param1:.9e}f",
            "__INSTANTMIMIC_PASSIVE_MODEL__": str(native_passive_model),
            "__INSTANTMIMIC_PASSIVE_PARAM0__": f"{native_passive_param0:.9e}f",
            "__INSTANTMIMIC_PASSIVE_PARAM1__": f"{native_passive_param1:.9e}f",
        }
    )

    def _native_impl(
        env_idx: int,
        lane_idx: int,
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        subtree_com: wp.array2d(dtype=wp.vec3),
        cdof: wp.array3d(dtype=wp.float32),
        activation: wp.array2d(dtype=wp.float32),
        apply_muscle_segment_offsets: wp.array(dtype=wp.int32),
        muscle_order: wp.array(dtype=wp.int32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        rigid_const_length: wp.array(dtype=wp.float32),
        muscle_force_length_coeff: wp.array(dtype=wp.vec4),
        event_seg_muscle: wp.array(dtype=wp.int32),
        event_local_signed_w: wp.array(dtype=wp.vec4),
        event_chunks: wp.array(dtype=wp.vec3i),
        body_rootid: wp.array(dtype=wp.int32),
        dof_bodyid: wp.array(dtype=wp.int32),
        body_level: wp.array(dtype=wp.int32),
        body_child_offsets: wp.array(dtype=wp.int32),
        body_child_ids: wp.array(dtype=wp.int32),
        levels: int,
        body_count: int,
        muscle_count: int,
        chunk_count: int,
        root_dof_count: int,
        torque_dim: int,
        output_dof_offset: int,
        zero_prefix: int,
        clamp_activation: int,
        muscle_length_norm_min: float,
        muscle_length_norm_max: float,
        has_add_action: int,
        add_action: wp.array2d(dtype=wp.float32),
        add_action_scale: wp.array(dtype=wp.float32),
        output: wp.array2d(dtype=wp.float32),
    ): ...

    native_name = f"native_lbs_full_force_fused_env_fixed1_{suffix}"
    _native_impl.__name__ = native_name
    _native_impl.__qualname__ = native_name
    native_fn = wp.func_native(native_source)(_native_impl)

    def _kernel(
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        subtree_com: wp.array2d(dtype=wp.vec3),
        cdof: wp.array3d(dtype=wp.float32),
        activation: wp.array2d(dtype=wp.float32),
        apply_muscle_segment_offsets: wp.array(dtype=wp.int32),
        muscle_order: wp.array(dtype=wp.int32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        rigid_const_length: wp.array(dtype=wp.float32),
        muscle_force_length_coeff: wp.array(dtype=wp.vec4),
        event_seg_muscle: wp.array(dtype=wp.int32),
        event_local_signed_w: wp.array(dtype=wp.vec4),
        event_chunks: wp.array(dtype=wp.vec3i),
        body_rootid: wp.array(dtype=wp.int32),
        dof_bodyid: wp.array(dtype=wp.int32),
        body_level: wp.array(dtype=wp.int32),
        body_child_offsets: wp.array(dtype=wp.int32),
        body_child_ids: wp.array(dtype=wp.int32),
        levels: int,
        body_count: int,
        muscle_count: int,
        chunk_count: int,
        root_dof_count: int,
        torque_dim: int,
        output_dof_offset: int,
        zero_prefix: int,
        clamp_activation: int,
        muscle_length_norm_min: float,
        muscle_length_norm_max: float,
        has_add_action: int,
        add_action: wp.array2d(dtype=wp.float32),
        add_action_scale: wp.array(dtype=wp.float32),
        output: wp.array2d(dtype=wp.float32),
    ):
        env_idx, lane_idx = wp.tid()
        native_fn(
            env_idx,
            lane_idx,
            body_pos,
            body_quat,
            subtree_com,
            cdof,
            activation,
            apply_muscle_segment_offsets,
            muscle_order,
            apply_seg_meta,
            apply_seg_lw0,
            apply_seg_lw1,
            rigid_const_length,
            muscle_force_length_coeff,
            event_seg_muscle,
            event_local_signed_w,
            event_chunks,
            body_rootid,
            dof_bodyid,
            body_level,
            body_child_offsets,
            body_child_ids,
            levels,
            body_count,
            muscle_count,
            chunk_count,
            root_dof_count,
            torque_dim,
            output_dof_offset,
            zero_prefix,
            clamp_activation,
            muscle_length_norm_min,
            muscle_length_norm_max,
            has_add_action,
            add_action,
            add_action_scale,
            output,
        )

    kernel_name = f"eval_lbs_full_force_fused_env_fixed1_{suffix}_kernel"
    _kernel.__name__ = kernel_name
    _kernel.__qualname__ = kernel_name
    return wp.kernel(enable_backward=False)(expose_kernel_name(_kernel))


@cache
def make_lbs_activation_grad_fused_env_fixed1_kernel(
    *,
    body_cap: int = FUSED_ENV_MAX_BODIES,
):
    b_cap = body_bucket_for(body_cap)
    native_source = _load_cuh_source(
        {
            "__INSTANTMIMIC_FUSED_MODE__": "2",
            "__INSTANTMIMIC_MAX_BODIES__": str(b_cap),
            "__INSTANTMIMIC_MAX_APPLY_SEGS__": "1",
            "__INSTANTMIMIC_MAX_MUSCLES__": "1",
        }
    )

    def _native_impl(
        env_idx: int,
        lane_idx: int,
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        subtree_com: wp.array2d(dtype=wp.vec3),
        cdof: wp.array3d(dtype=wp.float32),
        grad_output: wp.array2d(dtype=wp.float32),
        unit_force_magnitude: wp.array2d(dtype=wp.float32),
        apply_muscle_segment_offsets: wp.array(dtype=wp.int32),
        muscle_order: wp.array(dtype=wp.int32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        body_rootid: wp.array(dtype=wp.int32),
        body_parentid: wp.array(dtype=wp.int32),
        body_level: wp.array(dtype=wp.int32),
        body_dof_offsets: wp.array(dtype=wp.int32),
        body_dof_torque_idx: wp.array(dtype=wp.int32),
        levels: int,
        body_count: int,
        muscle_count: int,
        root_dof_count: int,
        torque_dim: int,
        grad_activation: wp.array2d(dtype=wp.float32),
    ): ...

    native_name = f"native_lbs_activation_grad_fused_env_fixed1_b{b_cap}"
    _native_impl.__name__ = native_name
    _native_impl.__qualname__ = native_name
    native_fn = wp.func_native(native_source)(_native_impl)

    def _kernel(
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        subtree_com: wp.array2d(dtype=wp.vec3),
        cdof: wp.array3d(dtype=wp.float32),
        grad_output: wp.array2d(dtype=wp.float32),
        unit_force_magnitude: wp.array2d(dtype=wp.float32),
        apply_muscle_segment_offsets: wp.array(dtype=wp.int32),
        muscle_order: wp.array(dtype=wp.int32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        body_rootid: wp.array(dtype=wp.int32),
        body_parentid: wp.array(dtype=wp.int32),
        body_level: wp.array(dtype=wp.int32),
        body_dof_offsets: wp.array(dtype=wp.int32),
        body_dof_torque_idx: wp.array(dtype=wp.int32),
        levels: int,
        body_count: int,
        muscle_count: int,
        root_dof_count: int,
        torque_dim: int,
        grad_activation: wp.array2d(dtype=wp.float32),
    ):
        env_idx, lane_idx = wp.tid()
        native_fn(
            env_idx,
            lane_idx,
            body_pos,
            body_quat,
            subtree_com,
            cdof,
            grad_output,
            unit_force_magnitude,
            apply_muscle_segment_offsets,
            muscle_order,
            apply_seg_meta,
            apply_seg_lw0,
            apply_seg_lw1,
            body_rootid,
            body_parentid,
            body_level,
            body_dof_offsets,
            body_dof_torque_idx,
            levels,
            body_count,
            muscle_count,
            root_dof_count,
            torque_dim,
            grad_activation,
        )

    kernel_name = f"eval_lbs_activation_grad_fused_env_fixed1_b{b_cap}_kernel"
    _kernel.__name__ = kernel_name
    _kernel.__qualname__ = kernel_name
    return wp.kernel(enable_backward=False)(expose_kernel_name(_kernel))


@cache
def make_lbs_precompute_force_cache_fused_env_fixed1_kernel(
    *,
    include_passive_force: bool,
    passive_force_model_id: int = 0,
    passive_force_param0: float = 5.5,
    passive_force_param1: float = 0.3,
    active_force_model: tuple[float, float, float] = (0.0, 0.45, 0.0),
    body_cap: int = FUSED_ENV_MAX_BODIES,
):
    active_type, active_param0, active_param1 = (float(v) for v in active_force_model)
    if active_type > 1.5:
        native_active_model = 2
        native_active_param0 = 0.0
        native_active_param1 = 0.0
    elif active_type < 0.5:
        native_active_model = 0
        native_active_param0 = 1.0 / active_param0
        native_active_param1 = 0.0
    else:
        native_active_model = 1
        native_active_param0 = active_param0
        native_active_param1 = active_param1
    if not include_passive_force:
        native_passive_model = 0
        native_passive_param0 = 0.0
        native_passive_param1 = 0.0
    elif int(passive_force_model_id) == 0:
        native_passive_model = 1
        native_passive_param0 = float(passive_force_param0) / float(
            passive_force_param1
        )
        native_passive_param1 = 1.0 / math.expm1(float(passive_force_param0))
    elif int(passive_force_model_id) == 1:
        native_passive_model = 2
        native_passive_param0 = 2.0 / (float(passive_force_param0) - 1.0)
        native_passive_param1 = float(passive_force_param1)
    else:
        raise ValueError(
            f"Unsupported passive force model id {passive_force_model_id!r}"
        )

    b_cap = body_bucket_for(body_cap)
    key = (
        native_active_model,
        native_active_param0,
        native_active_param1,
        native_passive_model,
        native_passive_param0,
        native_passive_param1,
        b_cap,
    )
    suffix = hashlib.sha1(repr(key).encode("utf-8")).hexdigest()[:12]
    native_source = _load_cuh_source(
        {
            "__INSTANTMIMIC_FUSED_MODE__": "3",
            "__INSTANTMIMIC_MAX_BODIES__": str(b_cap),
            "__INSTANTMIMIC_MAX_APPLY_SEGS__": "1",
            "__INSTANTMIMIC_MAX_MUSCLES__": "1",
            "__INSTANTMIMIC_ACTIVE_MODEL__": str(native_active_model),
            "__INSTANTMIMIC_ACTIVE_PARAM0__": f"{native_active_param0:.9e}f",
            "__INSTANTMIMIC_ACTIVE_PARAM1__": f"{native_active_param1:.9e}f",
            "__INSTANTMIMIC_PASSIVE_MODEL__": str(native_passive_model),
            "__INSTANTMIMIC_PASSIVE_PARAM0__": f"{native_passive_param0:.9e}f",
            "__INSTANTMIMIC_PASSIVE_PARAM1__": f"{native_passive_param1:.9e}f",
        }
    )

    def _native_impl(
        env_idx: int,
        lane_idx: int,
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        apply_muscle_segment_offsets: wp.array(dtype=wp.int32),
        muscle_order: wp.array(dtype=wp.int32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        rigid_const_length: wp.array(dtype=wp.float32),
        muscle_force_length_coeff: wp.array(dtype=wp.vec4),
        body_count: int,
        muscle_count: int,
        muscle_length_norm_min: float,
        muscle_length_norm_max: float,
        unit_force_magnitude: wp.array2d(dtype=wp.float32),
        passive_force_magnitude: wp.array2d(dtype=wp.float32),
    ): ...

    native_name = f"native_lbs_precompute_force_cache_fused_env_fixed1_{suffix}"
    _native_impl.__name__ = native_name
    _native_impl.__qualname__ = native_name
    native_fn = wp.func_native(native_source)(_native_impl)

    def _kernel(
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        apply_muscle_segment_offsets: wp.array(dtype=wp.int32),
        muscle_order: wp.array(dtype=wp.int32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        rigid_const_length: wp.array(dtype=wp.float32),
        muscle_force_length_coeff: wp.array(dtype=wp.vec4),
        body_count: int,
        muscle_count: int,
        muscle_length_norm_min: float,
        muscle_length_norm_max: float,
        unit_force_magnitude: wp.array2d(dtype=wp.float32),
        passive_force_magnitude: wp.array2d(dtype=wp.float32),
    ):
        env_idx, lane_idx = wp.tid()
        native_fn(
            env_idx,
            lane_idx,
            body_pos,
            body_quat,
            apply_muscle_segment_offsets,
            muscle_order,
            apply_seg_meta,
            apply_seg_lw0,
            apply_seg_lw1,
            rigid_const_length,
            muscle_force_length_coeff,
            body_count,
            muscle_count,
            muscle_length_norm_min,
            muscle_length_norm_max,
            unit_force_magnitude,
            passive_force_magnitude,
        )

    kernel_name = f"eval_lbs_precompute_force_cache_fused_env_fixed1_{suffix}_kernel"
    _kernel.__name__ = kernel_name
    _kernel.__qualname__ = kernel_name
    return wp.kernel(enable_backward=False)(expose_kernel_name(_kernel))


def build_packed_bounds_csr(
    *,
    torque_active_entry_offsets: torch.Tensor,
    torque_active_segment_idx: torch.Tensor,
    torque_active_muscle_idx: torch.Tensor,
    torque_active_start_coeff: torch.Tensor,
    torque_active_end_coeff: torch.Tensor,
    torque_dim: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compact same-root torque-bounds CSR by dropping zero-torque (1, 1) entries.

    When start and end waypoints share the same root subtree_com, an entry with
    ``start_coeff == end_coeff`` contributes ``coeff * (a x (r0 - r1)) . u == 0``
    identically. Remaining entries have ``(1, 0)`` or ``(0, 1)`` and pack into a
    single int32 ``seg | (muscle << 12) | (is_end << 31)``.
    """
    offs = torque_active_entry_offsets.detach().cpu().numpy().astype(np.int32)
    segs = torque_active_segment_idx.detach().cpu().numpy().astype(np.int32)
    mus = torque_active_muscle_idx.detach().cpu().numpy().astype(np.int32)
    scs = torque_active_start_coeff.detach().cpu().numpy().astype(np.float32)
    ecs = torque_active_end_coeff.detach().cpu().numpy().astype(np.float32)
    if offs.shape[0] != int(torque_dim) + 1:
        return None
    new_offs = np.zeros(int(torque_dim) + 1, dtype=np.int32)
    packed: list[int] = []
    for d in range(int(torque_dim)):
        for e in range(int(offs[d]), int(offs[d + 1])):
            sc = float(scs[e])
            ec = float(ecs[e])
            if sc == ec:
                continue
            if sc == 1.0 and ec == 0.0:
                is_end = 0
            elif sc == 0.0 and ec == 1.0:
                is_end = 1
            else:
                return None
            seg = int(segs[e])
            m = int(mus[e])
            if seg < 0 or seg >= 4096 or m < 0 or m >= (1 << 19):
                return None
            word = (seg & 0xFFF) | ((m & 0x7FFFF) << 12) | (is_end << 31)
            packed.append(word)
        new_offs[d + 1] = len(packed)
    packed_np = (
        np.asarray(packed, dtype=np.uint32).view(np.int32)
        if packed
        else np.zeros(1, dtype=np.int32)
    )
    dev = torque_active_entry_offsets.device
    return (
        torch.tensor(new_offs, dtype=torch.int32, device=dev),
        torch.tensor(packed_np, dtype=torch.int32, device=dev),
    )


@cache
def make_lbs_torque_bounds_fused_env_fixed1_kernel(
    *,
    active_force_model: tuple[float, float, float] = (0.0, 0.45, 0.0),
    body_cap: int = FUSED_ENV_MAX_BODIES,
    apply_seg_cap: int = FUSED_ENV_MAX_APPLY_SEGMENTS,
    muscle_cap: int = FUSED_ENV_MAX_MUSCLES,
):
    active_type, active_param0, active_param1 = (float(v) for v in active_force_model)
    if active_type > 1.5:
        native_active_model = 2
        native_active_param0 = 0.0
        native_active_param1 = 0.0
    elif active_type < 0.5:
        native_active_model = 0
        native_active_param0 = 1.0 / active_param0
        native_active_param1 = 0.0
    else:
        native_active_model = 1
        native_active_param0 = active_param0
        native_active_param1 = active_param1

    b_cap = body_bucket_for(body_cap)
    s_cap = apply_segment_bucket_for(apply_seg_cap)
    m_cap = muscle_bucket_for(muscle_cap)
    key = (
        native_active_model,
        native_active_param0,
        native_active_param1,
        b_cap,
        s_cap,
        m_cap,
    )
    suffix = hashlib.sha1(repr(key).encode("utf-8")).hexdigest()[:12]
    native_source = _load_cuh_source(
        {
            "__INSTANTMIMIC_FUSED_MODE__": "4",
            "__INSTANTMIMIC_MAX_BODIES__": str(b_cap),
            "__INSTANTMIMIC_MAX_APPLY_SEGS__": str(s_cap),
            "__INSTANTMIMIC_MAX_MUSCLES__": str(m_cap),
            "__INSTANTMIMIC_ACTIVE_MODEL__": str(native_active_model),
            "__INSTANTMIMIC_ACTIVE_PARAM0__": f"{native_active_param0:.9e}f",
            "__INSTANTMIMIC_ACTIVE_PARAM1__": f"{native_active_param1:.9e}f",
        }
    )

    def _native_impl(
        env_idx: int,
        lane_idx: int,
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        subtree_com: wp.array2d(dtype=wp.vec3),
        cdof: wp.array3d(dtype=wp.float32),
        apply_muscle_segment_offsets: wp.array(dtype=wp.int32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        rigid_const_length: wp.array(dtype=wp.float32),
        muscle_force_length_coeff: wp.array(dtype=wp.vec4),
        body_rootid: wp.array(dtype=wp.int32),
        bounds_entry_offsets: wp.array(dtype=wp.int32),
        bounds_entry_packed: wp.array(dtype=wp.int32),
        body_count: int,
        muscle_count: int,
        torque_dim: int,
        root_dof_count: int,
        muscle_length_norm_min: float,
        muscle_length_norm_max: float,
        lower_out: wp.array2d(dtype=wp.float32),
        upper_out: wp.array2d(dtype=wp.float32),
    ): ...

    native_name = f"native_lbs_torque_bounds_fused_env_fixed1_{suffix}"
    _native_impl.__name__ = native_name
    _native_impl.__qualname__ = native_name
    native_fn = wp.func_native(native_source)(_native_impl)

    def _kernel(
        body_pos: wp.array2d(dtype=wp.vec3),
        body_quat: wp.array2d(dtype=wp.quat),
        subtree_com: wp.array2d(dtype=wp.vec3),
        cdof: wp.array3d(dtype=wp.float32),
        apply_muscle_segment_offsets: wp.array(dtype=wp.int32),
        apply_seg_meta: wp.array(dtype=wp.int32),
        apply_seg_lw0: wp.array(dtype=wp.vec4),
        apply_seg_lw1: wp.array(dtype=wp.vec4),
        rigid_const_length: wp.array(dtype=wp.float32),
        muscle_force_length_coeff: wp.array(dtype=wp.vec4),
        body_rootid: wp.array(dtype=wp.int32),
        bounds_entry_offsets: wp.array(dtype=wp.int32),
        bounds_entry_packed: wp.array(dtype=wp.int32),
        body_count: int,
        muscle_count: int,
        torque_dim: int,
        root_dof_count: int,
        muscle_length_norm_min: float,
        muscle_length_norm_max: float,
        lower_out: wp.array2d(dtype=wp.float32),
        upper_out: wp.array2d(dtype=wp.float32),
    ):
        env_idx, lane_idx = wp.tid()
        native_fn(
            env_idx,
            lane_idx,
            body_pos,
            body_quat,
            subtree_com,
            cdof,
            apply_muscle_segment_offsets,
            apply_seg_meta,
            apply_seg_lw0,
            apply_seg_lw1,
            rigid_const_length,
            muscle_force_length_coeff,
            body_rootid,
            bounds_entry_offsets,
            bounds_entry_packed,
            body_count,
            muscle_count,
            torque_dim,
            root_dof_count,
            muscle_length_norm_min,
            muscle_length_norm_max,
            lower_out,
            upper_out,
        )

    kernel_name = f"eval_lbs_torque_bounds_fused_env_fixed1_{suffix}_kernel"
    _kernel.__name__ = kernel_name
    _kernel.__qualname__ = kernel_name
    return wp.kernel(enable_backward=False)(expose_kernel_name(_kernel))
