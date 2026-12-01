"""CPU metadata and dispatch tests for single-CTA fused LBS fixed-1 kernels."""

from __future__ import annotations

import math

import pytest
import torch
from muscle_warp_fixtures import make_muscle_layer

from instantmimic.muscle.lbs_fused_env import (
    FUSED_ENV_BLOCK_DIM,
    _build_body_homogeneous_chunks,
    apply_segment_bucket_for,
    body_bucket_for,
    build_fused_env_metadata,
    muscle_bucket_for,
)


def test_fused_env_bucket_helpers() -> None:
    assert body_bucket_for(1) == 8
    assert body_bucket_for(24) == 24
    assert body_bucket_for(25) == 26
    assert body_bucket_for(27) == 32
    assert apply_segment_bucket_for(12) == 64
    assert apply_segment_bucket_for(388) == 388
    assert apply_segment_bucket_for(389) == 512
    assert muscle_bucket_for(3) == 64
    assert muscle_bucket_for(144) == 160
    assert muscle_bucket_for(284) == 288
    assert muscle_bucket_for(289) == 512


def test_build_body_homogeneous_chunks_preserves_coverage_and_body_purity() -> None:
    # 24 bodies with skewed counts (e.g. pelvis heavy, feet light), 776 events total.
    counts = [
        120,
        88,
        72,
        64,
        52,
        48,
        44,
        40,
        36,
        32,
        28,
        24,
        20,
        18,
        16,
        14,
        12,
        10,
        10,
        8,
        8,
        4,
        4,
        4,
    ]
    event_bodies = [b for b, c in enumerate(counts) for _ in range(c)]
    chunks = _build_body_homogeneous_chunks(
        event_bodies, target_chunks=FUSED_ENV_BLOCK_DIM
    )
    assert 0 < len(chunks) <= FUSED_ENV_BLOCK_DIM

    covered = 0
    for body, begin, end in chunks:
        assert begin == covered
        assert end > begin
        assert all(event_bodies[i] == body for i in range(begin, end))
        covered = end
    assert covered == len(event_bodies)


def test_build_fused_env_metadata_sorts_muscle_order_by_segment_count() -> None:
    # 4 muscles with apply-segment counts [1, 3, 0, 2] -> order [1, 3, 0, 2].
    dof_bodyid = torch.tensor([0, 1, 2], dtype=torch.int32)
    app_off = torch.tensor([0, 1, 4, 4, 6], dtype=torch.int32)
    app_m = torch.tensor([0, 1, 1, 1, 3, 3], dtype=torch.int32)
    app_s = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32)
    app_e = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)
    wp_b2 = torch.tensor(
        [[1, 0], [2, 0], [1, 0], [2, 0], [1, 0], [2, 0], [1, 0]], dtype=torch.int32
    )
    wp_lw0 = torch.zeros((7, 4), dtype=torch.float32)
    wp_lw0[:, 3] = 1.0
    meta = build_fused_env_metadata(
        dof_bodyid=dof_bodyid,
        body_parentid=torch.tensor([0, 0, 1], dtype=torch.int32),
        all_muscle_segment_offsets=app_off,
        apply_muscle_segment_offsets=app_off,
        apply_segment_muscle_idx=app_m,
        apply_segment_start_idx=app_s,
        apply_segment_end_idx=app_e,
        waypoint_attachment_body2=wp_b2,
        waypoint_attachment_local_weight0=wp_lw0,
        body_count=3,
        muscle_count=4,
        root_dof_count=1,
        torque_dim=2,
        all_segment_start_is_segment_plus_muscle=False,
        device="cpu",
    )
    order = meta.muscle_order.numpy().tolist()
    assert order == [1, 3, 0, 2]
    assert sorted(order) == [0, 1, 2, 3]


def test_build_fused_env_metadata_folds_rigid_segments_and_rejects_mismatched_weights() -> (
    None
):
    # Muscle 0: wp 0->1 (same body 1, rigid len 3.0), wp 1->2 (cross-body 1->2).
    # Muscle 1: wp 3->4 (cross-body 2->1).
    dof_bodyid = torch.tensor([0, 1, 2], dtype=torch.int32)
    all_off = torch.tensor([0, 2, 3], dtype=torch.int32)
    app_off = torch.tensor([0, 1, 2], dtype=torch.int32)
    app_m = torch.tensor([0, 1], dtype=torch.int32)
    app_s = torch.tensor([1, 3], dtype=torch.int32)
    app_e = torch.tensor([2, 4], dtype=torch.int32)
    wp_b2 = torch.tensor([[1, 0], [1, 0], [2, 0], [2, 0], [1, 0]], dtype=torch.int32)
    wp_lw0 = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [3.0, 4.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    meta = build_fused_env_metadata(
        dof_bodyid=dof_bodyid,
        body_parentid=torch.tensor([0, 0, 1], dtype=torch.int32),
        all_muscle_segment_offsets=all_off,
        apply_muscle_segment_offsets=app_off,
        apply_segment_muscle_idx=app_m,
        apply_segment_start_idx=app_s,
        apply_segment_end_idx=app_e,
        waypoint_attachment_body2=wp_b2,
        waypoint_attachment_local_weight0=wp_lw0,
        body_count=3,
        muscle_count=2,
        root_dof_count=1,
        torque_dim=2,
        all_segment_start_is_segment_plus_muscle=True,
        device="cpu",
    )
    assert meta.has_rigid_const_lengths is True
    rigid = meta.rigid_const_length.numpy()
    assert math.isclose(float(rigid[0]), 5.0, rel_tol=1e-6, abs_tol=1e-6)
    assert float(rigid[1]) == 0.0
    assert meta.tree_levels == 3
    assert meta.body_level.numpy().tolist() == [0, 1, 2]
    assert meta.body_child_offsets.numpy().tolist() == [0, 1, 2, 2]
    assert meta.body_child_ids.numpy().tolist() == [1, 2]
    packed = meta.apply_seg_meta.numpy().astype(int).tolist()
    assert (
        packed[0] & 0x7F,
        (packed[0] >> 7) & 1,
        (packed[0] >> 8) & 0xFF,
        packed[0] >> 16,
    ) == (1, 0, 2, 0)
    assert (
        packed[1] & 0x7F,
        (packed[1] >> 7) & 1,
        (packed[1] >> 8) & 0xFF,
        packed[1] >> 16,
    ) == (2, 0, 1, 1)

    # Same-body segment with mismatched weights cannot be folded as rigid.
    wp_lw0_bad = wp_lw0.clone()
    wp_lw0_bad[1, 3] = 0.5
    meta_bad = build_fused_env_metadata(
        dof_bodyid=dof_bodyid,
        all_muscle_segment_offsets=all_off,
        apply_muscle_segment_offsets=app_off,
        apply_segment_muscle_idx=app_m,
        apply_segment_start_idx=app_s,
        apply_segment_end_idx=app_e,
        waypoint_attachment_body2=wp_b2,
        waypoint_attachment_local_weight0=wp_lw0_bad,
        body_count=3,
        muscle_count=2,
        root_dof_count=1,
        torque_dim=2,
        all_segment_start_is_segment_plus_muscle=True,
        device="cpu",
    )
    assert meta_bad.has_rigid_const_lengths is False


@pytest.mark.parametrize(
    ("wrap_count", "force_velocity", "arity", "eligible"),
    [
        (0, False, 1, True),
        (1, False, 1, False),
        (0, True, 1, False),
        (0, False, 2, False),
    ],
)
def test_single_cta_dispatch_rejects_wrap_velocity_and_fixed2(
    monkeypatch, wrap_count, force_velocity, arity, eligible
) -> None:
    from types import SimpleNamespace

    layer = make_muscle_layer(uses_lbs=True, native_tile=True)
    assert layer.lbs_native_waypoint_attachment_arity == 1
    monkeypatch.setattr(layer._waypoint_wrapping, "count", wrap_count)
    monkeypatch.setattr(layer, "muscle_force_velocity_enabled", force_velocity)
    monkeypatch.setattr(layer, "lbs_native_waypoint_attachment_arity", arity)
    monkeypatch.setattr(layer, "_wrench_projection_topology", lambda _device: object())
    monkeypatch.setattr(
        layer,
        "_fused_env_metadata",
        lambda _device: SimpleNamespace(has_rigid_const_lengths=True),
    )
    assert not layer._supports_fused_env_fixed1("cpu")
    assert layer._supports_fused_env_fixed1("cuda:0") is eligible
    assert layer._supports_fused_env_full_force_fixed1("cuda:0") is eligible


def test_body_homogeneous_chunks_reject_an_impossible_chunk_limit() -> None:
    with pytest.raises(ValueError, match="at least one chunk per body"):
        _build_body_homogeneous_chunks([0, 0, 1], target_chunks=1)
