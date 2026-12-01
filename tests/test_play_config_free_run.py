from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from instantmimic.play.config import apply_play_free_run_overrides


def _clip(path, *, loop_mode: int | None = None):
    if path.suffix == ".npz":
        np.savez(path, frames=np.zeros((3, 7), np.float32), fps=30, loop_mode=loop_mode)
    else:
        path.write_text("")
    return str(path)


def _cfg(*, schema_version, source, loop):
    env = {
        "action": {"use_reference": False},
        "observations": {
            "root_target": False,
            "joint_state": {"pose": "6d", "velocity": "qvel"},
            "future_reference": {"frames": 1, "step": 1},
            "body_source": "reward",
        },
        "motion": {"source": source, "loop": loop},
        "reward": {
            "alive": 0.05,
            "tracking": {
                "type": "body_state",
                "weights": {
                    "position": 100.0,
                    "rotation": 5.0,
                    "linear_velocity": 0.1,
                    "angular_velocity": 0.1,
                },
            },
            "end_effector": {"position_weight": 2.0, "rotation_weight": 1.0},
        },
        "termination": {
            "min_torso_height": 0.8,
            "motion_end": True,
            "early": {"enabled": True, "type": "reward"},
        },
        "imitation_reward_threshold": 0.15,
    }
    if schema_version is not None:
        env["schema_version"] = schema_version
    return OmegaConf.create({"play_free_run": True, "env": env})


def _applied(cfg):
    apply_play_free_run_overrides(cfg)
    return OmegaConf.to_container(cfg.env)


def test_v2_free_run_applies_the_v1_reward_and_termination_overrides(tmp_path):
    source = _clip(tmp_path / "walk.bvh")
    v1 = _applied(
        _cfg(
            schema_version=None,
            source=source,
            loop={"velocity_extrapolate": False, "velocity_from_first_frame": False},
        )
    )
    v2_cfg = _cfg(
        schema_version=2,
        source=source,
        loop={"kind": "auto", "velocity_from_first_frame": False, "smooth": False},
    )
    v2 = _applied(v2_cfg)

    assert v2_cfg.tracking_require_full_horizon is False
    for key in ("reward", "termination", "imitation_reward_threshold"):
        assert v2[key] == v1[key]
    assert v2["reward"]["alive"] == 0.0
    assert v2["reward"]["com_weight"] == 0.0
    assert set(v2["reward"]["tracking"]["weights"].values()) == {0.0}
    assert v2["reward"]["end_effector"] == {
        "position_weight": 0.0,
        "rotation_weight": 0.0,
    }
    assert v2["termination"] == {
        "min_torso_height": -1.0e9,
        "motion_end": False,
        "early": {"enabled": False, "type": "reward"},
    }
    assert v2["imitation_reward_threshold"] == -1.0e9
    assert (
        v2["observations"]
        == _cfg(schema_version=2, source=source, loop={}).env.observations
    )
    # v1 smooth=true smoothed the wrapping clip and differentiated across its seam.
    assert v1["motion"]["loop"]["smooth"] is True
    assert v2["motion"]["loop"] == {
        "kind": "auto",
        "velocity_from_first_frame": False,
        "smooth": True,
    }


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("auto", (True, False)), ("wrap", (True, False)), ("clamp", (False, False))],
)
def test_v2_free_run_seam_settings(kind, expected):
    env = _applied(
        _cfg(
            schema_version=2,
            source=["clip.h5", "clip.npz"],
            loop={"kind": kind, "velocity_from_first_frame": False, "smooth": False},
        )
    )
    loop = env["motion"]["loop"]
    assert (loop["smooth"], loop["velocity_from_first_frame"]) == expected
    assert env["reward"]["alive"] == 0.0


def _sinusoid(count: int = 40):
    t = np.arange(count, dtype=np.float32) / 30.0
    return t, 0.3 * np.sin(2.0 * t), 0.5 * np.sin(3.0 * t)


def _mimickit_clip(path, *, loop_mode: int) -> None:
    t, yaw, hinge = _sinusoid()
    frames = np.zeros((t.size, 7), dtype=np.float32)
    frames[:, 0] = 0.8 * t
    frames[:, 2] = 0.9 + 0.05 * np.sin(4.0 * t)
    frames[:, 5] = yaw
    frames[:, 6] = hinge
    np.savez(path, frames=frames, fps=30, loop_mode=loop_mode)


def _hdf5_clip(path) -> None:
    import h5py

    t, yaw, hinge = _sinusoid()
    qpos = np.zeros((t.size, 8), dtype=np.float32)
    qpos[:, 0] = 0.8 * t
    qpos[:, 2] = 0.9 + 0.05 * np.sin(4.0 * t)
    qpos[:, 3] = np.cos(0.5 * yaw)
    qpos[:, 6] = np.sin(0.5 * yaw)
    qpos[:, 7] = hinge
    with h5py.File(path, "w") as handle:
        handle["qpos"] = qpos
        handle.attrs["fps"] = 30.0


@pytest.mark.parametrize(
    "sources",
    [
        ["walk.h5"],
        ["*.h?"],
        ["wrap.npz", "clamp.npz", "walk.h5"],
        ["*.npz", "*.h?"],
    ],
    ids=["hdf5", "hdf5-wildcard", "mixed", "mixed-wildcard"],
)
def test_v2_free_run_playlist_matches_the_published_per_clip_load(tmp_path, sources):
    import mujoco
    import torch

    from instantmimic.motion.loader import load_bvh_file
    from instantmimic.utils.project_paths import resolve_project_path_pattern

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/>"
        "<geom type='sphere' size='.1'/><body pos='0 0 .2'><joint/>"
        "<geom type='sphere' size='.1'/></body></body></worldbody></mujoco>"
    )
    _mimickit_clip(tmp_path / "wrap.npz", loop_mode=1)
    _mimickit_clip(tmp_path / "clamp.npz", loop_mode=0)
    _hdf5_clip(tmp_path / "walk.h5")
    patterns = [str(tmp_path / source) for source in sources]
    env = _applied(
        _cfg(
            schema_version=2,
            source=patterns,
            loop={"kind": "auto", "velocity_from_first_frame": False, "smooth": False},
        )
    )
    loop = env["motion"]["loop"]

    def load(path, **loop_options):
        return load_bvh_file(
            motion_file=str(path),
            motion_scale=1.0,
            motion_offset=[0.0, 0.0, 0.0],
            bvh_map={},
            device=torch.device("cpu"),
            model=model,
            target_dt=1.0 / 30.0,
            smooth_cycle_blend_frames=10,
            **loop_options,
        )

    finals = {}
    for path in (
        p for pattern in patterns for p in resolve_project_path_pattern(pattern)
    ):
        v2 = load(
            path,
            loop_kind=loop["kind"],
            velocity_source="derive",
            smooth_cycle=loop["smooth"],
            loop_boundary_vel_from_first_frame=loop["velocity_from_first_frame"],
        )
        # The published loader (459545f) after the v1 free-run override.
        published = load(
            path,
            smooth_cycle=True,
            loop_boundary_vel_from_first_frame=False,
            loop_boundary_vel_extrapolate=False,
        )
        for key in ("qpos", "qvel", "loop_root_pos", "loop_root_quat"):
            assert torch.equal(v2[key], published[key]), (path.name, key)
        finals[path.name] = v2["qvel"]
    assert set(finals) == {
        name
        for name in ("wrap.npz", "clamp.npz", "walk.h5")
        if any(Path(name).match(source) for source in sources)
    }
    # Smoothed HDF5 keeps the authored (open, zero) final velocity.
    assert not finals["walk.h5"][-1].any()
    if "clamp.npz" in finals:
        # A clamped clip stays open: its final velocity repeats the last interval.
        assert torch.equal(finals["clamp.npz"][-1], finals["clamp.npz"][-2])
        assert finals["clamp.npz"][-1].any()
        # A smoothed MimicKit clip derives its final velocity across the seam.
        assert finals["wrap.npz"][-1].any()
        assert not torch.equal(finals["wrap.npz"][-1], finals["wrap.npz"][-2])
