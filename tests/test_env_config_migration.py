"""Schema-1 (v0.2.0) run bundles migrate to schema-2 writers with v0.2.0 layouts."""

import pytest
from omegaconf import OmegaConf

from instantmimic.config.artifacts import load_run_bundle_config
from instantmimic.envs.ant.tasks.observation_config import (
    parse_angular_velocity_scale,
)
from instantmimic.envs.config_migration import (
    EnvConfigMigrationError,
    migrate_env_schema_1_to_2,
    needs_env_schema_migration,
)
from instantmimic.envs.freemusco.tasks.run_observation_config import (
    parse_observations as parse_run_observations,
)
from instantmimic.envs.snu.tasks.snu_command.observation_config import (
    resolve_command_observations,
)
from instantmimic.envs.snu.tasks.snu_imitation.observation_config import (
    FAMILY,
    resolve_writer_options,
)

_V1_SNU_OBS = {
    "include_root_target": False,
    "joint_pose": "6d",
    "future_mode": "phc_v6",
    "future_frames": 1,
    "future_frame_step": 36,
    "previous_action": None,
}
_V1_LOOP = {
    "velocity_extrapolate": False,
    "velocity_from_first_frame": False,
    "smooth": True,
    "blend_frames": 30,
}


def _snu(action_type: str, **env) -> dict:
    return {
        "task": "SNU-Imitation-v0",
        "env": {
            "action": {"type": action_type, "space": 28},
            "observations": dict(_V1_SNU_OBS),
            "motion": {"source": "clip.pkl", "loop": dict(_V1_LOOP)},
            **env,
        },
    }


def test_pd_writer_keeps_previous_action_v020_ignored_null():
    # v0.2.0 sized the previous-action block from model.nu for ctrl writers.
    env = migrate_env_schema_1_to_2(_snu("ctrl"))["env"]
    options, fast = resolve_writer_options(env, FAMILY, env["observations"])
    assert fast is None
    assert options.stored_action
    assert not options.root_target
    assert (options.joint_pose, options.joint_velocity) == ("6d", "qvel")
    assert (options.future_frames, options.future_step) == (1, 36)
    assert env["schema_version"] == 2


@pytest.mark.parametrize("action_type", ["activation", "torque"])
def test_fast_writer_honors_previous_action_null(action_type):
    env = migrate_env_schema_1_to_2(_snu(action_type))["env"]
    _, fast = resolve_writer_options(env, FAMILY, env["observations"])
    assert fast.previous_action is None
    assert fast.muscle_geometry
    assert not fast.applied_torque


def test_motion_loop_keeps_v020_seam_and_velocity_source():
    env = migrate_env_schema_1_to_2(_snu("ctrl"))["env"]
    assert env["motion"]["loop"] == {
        "velocity_from_first_frame": False,
        "smooth": True,
        "blend_frames": 30,
        "kind": "auto",
    }
    assert env["motion"]["velocity_source"] == "prefer_recorded"


def test_absent_first_frame_flag_takes_the_v020_default():
    cfg = _snu("ctrl")
    del cfg["env"]["motion"]["loop"]["velocity_from_first_frame"]
    env = migrate_env_schema_1_to_2(cfg)["env"]
    assert env["motion"]["loop"]["velocity_from_first_frame"] is True


def test_velocity_extrapolate_is_rejected():
    cfg = _snu("ctrl")
    cfg["env"]["motion"]["loop"]["velocity_extrapolate"] = True
    with pytest.raises(EnvConfigMigrationError, match="velocity_extrapolate"):
        migrate_env_schema_1_to_2(cfg)


def test_unknown_observation_key_is_rejected():
    cfg = _snu("ctrl")
    cfg["env"]["observations"]["mystery"] = 1
    with pytest.raises(EnvConfigMigrationError, match="mystery"):
        migrate_env_schema_1_to_2(cfg)


def test_command_moves_writer_and_prior():
    cfg = _snu("ctrl", low_level_append_prior_to_obs=True)
    cfg["task"] = "SNU-Command-v0"
    env = migrate_env_schema_1_to_2(cfg)["env"]
    assert "low_level_append_prior_to_obs" not in env
    (writer, fast), prior = resolve_command_observations(env)
    assert prior and fast is None and writer.stored_action


def test_freemusco_run_fast_and_non_fast():
    v1 = {
        "task": "FreeMusco-Run-v0",
        "env": {
            "action": {"type": "activation", "space": 4},
            "observations": {"previous_action": None, "applied_torque": False},
            "qpos_observation_skip": "first",
            "include_muscle_observation_blocks": False,
            "include_heading_frame_body_state_obs": True,
        },
    }
    env = migrate_env_schema_1_to_2(v1)["env"]
    run, _ = parse_run_observations(env, fast=True)
    assert run.heading_body_state and not run.muscle_state
    assert run.target_forward_velocity and run.velocity_error

    v1["env"]["action"]["type"] = "mujoco_activation"
    env = migrate_env_schema_1_to_2(v1)["env"]
    run, _ = parse_run_observations(env, fast=False)
    assert run.qpos_skip == "first"


def test_ant_scale_moves_under_observations():
    env = migrate_env_schema_1_to_2(
        {"task": "Isaac-Ant-Direct-v0", "env": {"angular_velocity_scale": 0.5}}
    )["env"]
    assert parse_angular_velocity_scale(env) == 0.5


def test_schema_2_and_unmigrated_families_are_untouched():
    current = {"task": "SNU-Imitation-v0", "env": {"schema_version": 2}}
    beyondmimic = {"task": "Unitree-G1-BeyondMimic-Tracking-v0", "env": {}}
    assert not needs_env_schema_migration(current)
    assert not needs_env_schema_migration(beyondmimic)
    assert migrate_env_schema_1_to_2(beyondmimic) == beyondmimic


def test_bundle_loader_migrates_in_memory_only(tmp_path):
    path = tmp_path / "train_config_resolved.yaml"
    OmegaConf.save(OmegaConf.create(_snu("ctrl")), path)
    before = path.read_text()
    loaded = load_run_bundle_config(path)
    assert loaded.env.schema_version == 2
    assert path.read_text() == before


def test_snu_run_previous_action_null_keeps_the_fixed_block():
    from instantmimic.envs.controls.fast_muscle.config_models import (
        FastMuscleObservationSettings,
    )
    from instantmimic.envs.snu.tasks.snu_run.control_resolver import (
        FAMILY as RUN_FAMILY,
    )

    v1 = {
        "task": "SNU-Run-v0",
        "env": {
            "action": {"type": "torque", "space": 50},
            "observations": {"previous_action": None},
            "angular_velocity_scale": 0.25,
        },
    }
    obs = migrate_env_schema_1_to_2(v1)["env"]["observations"]
    assert obs["previous_action"] == {"source": "stored"}
    settings = FastMuscleObservationSettings.from_observations(
        obs, family=RUN_FAMILY, fixed_previous_action=True
    )
    assert settings.previous_action is None


def test_v020_pose_and_future_mode_aliases_are_canonicalized():
    cfg = _snu("ctrl")
    cfg["env"]["observations"]["joint_pose"] = "default"
    cfg["env"]["observations"]["future_mode"] = " PHC_V6 "
    env = migrate_env_schema_1_to_2(cfg)["env"]
    options, _ = resolve_writer_options(env, FAMILY, env["observations"])
    assert options.joint_pose == "qpos"
    assert (options.future_frames, options.future_step) == (1, 36)


def test_unlooped_v020_reset_range_is_kept_as_an_episode_horizon():
    cfg = _snu("ctrl")
    cfg["env"]["motion"]["loop"]["smooth"] = False
    env = migrate_env_schema_1_to_2(cfg)["env"]
    assert env["reset"]["start_range"] == "episode"


def test_looped_v020_reset_range_keeps_the_one_step_horizon():
    # smooth=True in _V1_LOOP; v0.2.0 used the one-step horizon for any clip,
    # including clips that schema 2 would clamp or a wildcard source.
    cfg = _snu("ctrl")
    cfg["env"]["motion"]["source"] = "data/clips/*.pkl"
    env = migrate_env_schema_1_to_2(cfg)["env"]
    assert env["reset"]["start_range"] == "loop"


def test_explicit_v020_reset_horizon_is_kept():
    cfg = _snu("ctrl", reset={"start_horizon_s": 2.0})
    env = migrate_env_schema_1_to_2(cfg)["env"]
    assert env["reset"] == {"start_horizon_s": 2.0}


class _HorizonEnv:
    def __init__(self, start_range, *, wraps, motion_end=False):
        from types import SimpleNamespace

        self.cfg = {"reset": {"start_range": start_range}}
        self.observation_settings = SimpleNamespace(
            future_frames=1, future_frame_step=36
        )
        self.termination_settings = SimpleNamespace(motion_end=motion_end)
        self.motion_settings = SimpleNamespace(
            loop=SimpleNamespace(kind="wrap" if wraps else "clamp")
        )
        self._resolved_motion_sources = ["clip.bvh"]
        self.max_episode_length = 450
        self.step_dt = 1.0 / 30.0


@pytest.mark.parametrize(
    ("start_range", "wraps", "motion_end", "expected"),
    [
        ("auto", True, False, 1),
        ("auto", False, False, 486),
        ("loop", False, False, 1),
        ("episode", True, False, 486),
        ("loop", True, True, 486),
    ],
)
def test_reset_start_range_selects_the_horizon(
    start_range, wraps, motion_end, expected
):
    from instantmimic.envs.snu.tasks.snu_imitation.motion_reference import (
        compute_reset_start_horizon_steps,
    )

    env = _HorizonEnv(start_range, wraps=wraps, motion_end=motion_end)
    assert compute_reset_start_horizon_steps(env) == expected


def test_reset_start_range_rejects_unknown_values():
    from instantmimic.envs.snu.tasks.snu_imitation.motion_reference import (
        compute_reset_start_horizon_steps,
    )

    with pytest.raises(ValueError, match="start_range"):
        compute_reset_start_horizon_steps(_HorizonEnv("sometimes", wraps=True))
