from types import SimpleNamespace

import pytest

from instantmimic.envs.ant.tasks.ant_env import AntEnv
from instantmimic.envs.controls.fast_muscle.config_models import (
    FastMuscleObservationSettings,
)
from instantmimic.envs.freemusco.tasks.freemusco_imitation_env import (
    FreemuscoImitationEnv,
)
from instantmimic.envs.snu.tasks.snu_command.observation_config import (
    resolve_command_observations,
)
from instantmimic.envs.snu.tasks.snu_imitation.observation_config import (
    FAMILY,
    resolve_writer_options,
)
from instantmimic.envs.snu.tasks.snu_imitation.snu_imitation_env import (
    SNUImitationEnv,
)
from instantmimic.envs.snu.tasks.snu_run.snu_run_env import SNURunEnv


@pytest.mark.parametrize("version", [None, 1, "2", 2.0, True, 3])
@pytest.mark.parametrize(
    "env_class", [SNUImitationEnv, FreemuscoImitationEnv, SNURunEnv, AntEnv]
)
def test_environment_versions_are_checked_before_runtime_initialization(
    env_class, version
):
    cfg = SimpleNamespace()
    if version is not None:
        cfg.schema_version = version
    with pytest.raises(ValueError, match=r"env\.schema_version must be the integer 2"):
        env_class(cfg)


def test_snu_imitation_resolves_grouped_writer():
    options, fast = resolve_writer_options(
        {"action": {"type": "ctrl", "space": 3}},
        FAMILY,
        {
            "root_target": False,
            "joint_state": {"pose": "6d", "velocity": "match_reward"},
            "future_reference": {"frames": 2, "step": 5},
            "previous_action": False,
        },
    )
    assert fast is None
    assert (options.joint_pose, options.joint_velocity) == ("6d", "match_reward")
    assert (options.future_frames, options.future_step) == (2, 5)
    assert not options.root_target
    assert not options.stored_action


def test_command_writer_and_prior_are_selected_independently():
    (writer, fast), prior = resolve_command_observations(
        {
            "action": {"type": "ctrl", "space": 3},
            "observations": {
                "low_level": {"future_reference": {"frames": 1, "step": 6}},
                "prior_mean": False,
            },
        }
    )
    assert writer.future_step == 6
    assert writer.stored_action
    assert fast is None
    assert not prior


@pytest.mark.parametrize(
    ("old_value", "path"),
    [
        ({"previous_action": None}, "previous_action"),
        ({"include_root_target": True}, "include_root_target"),
        ({"future_frames": 1}, "future_frames"),
        ({"future_reference": {"frames": True, "step": 1}}, "future_reference.frames"),
    ],
)
def test_snu_imitation_rejects_invalid_observation_groups(old_value, path):
    with pytest.raises(ValueError, match=rf"env\.observations\.{path}"):
        resolve_writer_options(
            {"action": {"type": "ctrl", "space": 3}}, FAMILY, old_value
        )


def test_fast_muscle_groups_resolve_enabled_empty_mappings():
    settings = FastMuscleObservationSettings.from_observations(
        {"previous_action": False, "applied_torque": {}, "muscle_geometry": False},
        family="Test",
    )
    assert settings.previous_action is None
    assert settings.applied_torque
    assert not settings.muscle_geometry
