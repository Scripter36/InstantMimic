from __future__ import annotations

import pytest
import torch

from instantmimic.motion import (
    build_motion_clip_metadata,
    resolve_clip_reference_frames,
)


def test_motion_timeline_matches_snu_frozen_metadata_contract() -> None:
    metadata = build_motion_clip_metadata(
        clip_frame_counts=[5, 3, 4],
        chunk_size=2,
        reset_start_horizon_steps=1,
        device=torch.device("cpu"),
    )

    assert metadata.total_frame_count == 12
    assert metadata.total_unit_count == 7
    assert metadata.clip_start.dtype == torch.int32
    assert metadata.clip_start.is_contiguous()
    assert torch.equal(metadata.clip_start, torch.tensor([0, 5, 8], dtype=torch.int32))
    assert torch.equal(metadata.clip_length, torch.tensor([5, 3, 4], dtype=torch.int32))
    assert torch.equal(
        metadata.clip_reset_start_count,
        torch.tensor([5, 3, 4], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.frame_to_clip_idx,
        torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.clip_unit_start,
        torch.tensor([0, 3, 5], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.clip_unit_count,
        torch.tensor([3, 2, 2], dtype=torch.int32),
    )


def test_motion_frame_resolution_matches_snu_frozen_multi_clip_contract() -> None:
    global_idx, local_idx, cycle_idx = resolve_clip_reference_frames(
        ref_frame_idx=torch.tensor([0, 5, 2, 7], dtype=torch.int32),
        motion_clip_idx=torch.tensor([0, 0, 1, 2], dtype=torch.int32),
        clip_start=torch.tensor([0, 5, 8], dtype=torch.int32),
        clip_length=torch.tensor([5, 3, 4], dtype=torch.int32),
    )

    assert torch.equal(global_idx, torch.tensor([0, 0, 7, 11], dtype=torch.long))
    assert torch.equal(local_idx, torch.tensor([0, 0, 2, 3], dtype=torch.long))
    assert torch.equal(cycle_idx, torch.tensor([0, 1, 0, 1], dtype=torch.long))


@pytest.mark.parametrize(
    ("loop_mode", "loop_kind"),
    [(0, None), (0, "auto"), (0, "clamp"), (1, "clamp")],
)
def test_clamped_motion_final_velocity_repeats_the_last_interval(
    tmp_path, loop_mode, loop_kind
) -> None:
    import mujoco
    import numpy as np

    from instantmimic.motion.loader import load_bvh_file, resolve_motion_loop_kind

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/>"
        "<geom type='sphere' size='.1'/><body pos='0 0 .2'><joint/>"
        "<geom type='sphere' size='.1'/></body></body></worldbody></mujoco>"
    )
    path = tmp_path / "clip.npz"
    frames = np.zeros((3, 7), dtype=np.float32)
    frames[:, 0] = [0.0, 0.1, 0.2]
    frames[:, 6] = [0.0, 0.3, 0.9]
    np.savez(path, frames=frames, fps=10, loop_mode=loop_mode)
    if loop_kind is not None:
        assert resolve_motion_loop_kind(str(path), loop_kind) == "clamp"
    schema_options = (
        {}
        if loop_kind is None
        else {"loop_kind": loop_kind, "velocity_source": "derive"}
    )
    result = load_bvh_file(
        motion_file=str(path),
        motion_scale=1.0,
        motion_offset=[0.0, 0.0, 0.0],
        bvh_map={},
        device=torch.device("cpu"),
        model=model,
        target_dt=0.1,
        loop_boundary_vel_from_first_frame=False,
        **schema_options,
    )
    # A clamped clip has an open end: published releases repeat the last
    # forward difference at the final frame instead of zeroing it.
    torch.testing.assert_close(result["qvel"][:, 0], torch.tensor([1.0, 1.0, 1.0]))
    torch.testing.assert_close(result["qvel"][:, 6], torch.tensor([3.0, 6.0, 6.0]))
    torch.testing.assert_close(result["loop_root_pos"], torch.zeros(3))


def test_motion_cache_from_the_previous_sampling_contract_is_not_reused(
    tmp_path, monkeypatch
) -> None:
    import mujoco
    import numpy as np

    from instantmimic.motion import loader

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/>"
        "<geom type='sphere' size='.1'/><body pos='0 0 .2'><joint/>"
        "<geom type='sphere' size='.1'/></body></body></worldbody></mujoco>"
    )
    path = tmp_path / "clip.npz"
    frames = np.zeros((3, 7), dtype=np.float32)
    frames[:, 0] = [0.0, 0.1, 0.2]
    np.savez(path, frames=frames, fps=10, loop_mode=0)

    def load():
        return loader.load_bvh_file(
            motion_file=str(path),
            motion_scale=1.0,
            motion_offset=[0.0, 0.0, 0.0],
            bvh_map={},
            device=torch.device("cpu"),
            model=model,
            target_dt=0.1,
            loop_kind="auto",
            velocity_source="derive",
            loop_boundary_vel_from_first_frame=False,
            cache_dir=str(tmp_path / "cache"),
            cache_mode="auto",
        )

    stale = torch.tensor([1.0, 1.0, 0.0])
    previous_version = loader._MOTION_SAMPLING_CACHE_CONTRACT_VERSION - 1
    # The previous contract held payloads written by the zero-endpoint loader.
    with monkeypatch.context() as previous:
        previous.setattr(
            loader,
            "_MOTION_SAMPLING_CACHE_CONTRACT_VERSION",
            previous_version,
        )
        previous.setattr(
            loader, "_final_velocity_extrapolates", lambda *, wraps, authored: authored
        )
        torch.testing.assert_close(load()["qvel"][:, 0], stale)
        previous.undo()
        previous.setattr(
            loader,
            "_MOTION_SAMPLING_CACHE_CONTRACT_VERSION",
            previous_version,
        )
        # Same contract: the cache is reused, so the stale payload returns.
        torch.testing.assert_close(load()["qvel"][:, 0], stale)

    torch.testing.assert_close(load()["qvel"][:, 0], torch.tensor([1.0, 1.0, 1.0]))
