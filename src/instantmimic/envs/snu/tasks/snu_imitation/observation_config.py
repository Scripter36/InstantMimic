"""Grouped observation settings for the shared SNU imitation writer."""

from dataclasses import dataclass

from instantmimic.envs.config_access import get_value
from instantmimic.envs.controls.fast_muscle.config_models import (
    FastMuscleObservationSettings,
)
from instantmimic.envs.controls.fast_muscle.observation_schema import (
    FAST_KEYS,
    choice,
    config_error,
    option,
    validate_observation_block,
)

from .control_resolver import uses_fast_muscle_control

FAMILY = "SNU Imitation"
CORE_KEYS = frozenset({"root_target", "joint_state", "body_source", "future_reference"})
POSE = ("qpos", "multi_hinge_local_quat", "6d", "match_reward")
VELOCITY = ("qvel", "hinge_local_angvel", "multi_hinge_local_angvel", "match_reward")


@dataclass(frozen=True)
class CoreObservationOptions:
    joint_pose: str = "qpos"
    joint_velocity: str = "qvel"
    future_frames: int = 0
    future_step: int = 0
    root_target: bool = True
    joint_state: bool = True
    body_source: str = "all"
    stored_action: bool = True


def resolve_writer_options(cfg, family, block, *, path="observations"):
    fast = get_value(cfg, "control", None) is None and uses_fast_muscle_control(cfg)
    allowed = CORE_KEYS | (FAST_KEYS if fast else {"previous_action"})
    block = validate_observation_block(block, family, allowed, path=path)
    if fast:
        fast_settings = FastMuscleObservationSettings.from_observations(
            block, family=family, path=path
        )
        stored_action = False
    else:
        fast_settings = None
        previous = option(
            block,
            family,
            "previous_action",
            default=True,
            members=("source",),
            path=path,
        )
        if previous is not None:
            choice(
                family,
                f"{path}.previous_action.source",
                previous.get("source", "action"),
                ("action",),
            )
        stored_action = previous is not None

    root = option(block, family, "root_target", default=True, path=path)
    joint = option(
        block,
        family,
        "joint_state",
        default=True,
        members=("pose", "velocity"),
        path=path,
    )
    joint_config = joint or {}
    future = option(
        block,
        family,
        "future_reference",
        default=False,
        members=("frames", "step"),
        path=path,
    )
    frames, step = 0, 0
    if future is not None:
        frames, step = future.get("frames"), future.get("step")
        if type(frames) is not int or frames < 1:
            raise config_error(
                family, f"{path}.future_reference.frames", "must be a positive integer"
            )
        if type(step) is not int:
            raise config_error(
                family, f"{path}.future_reference.step", "must be an integer"
            )
    return CoreObservationOptions(
        joint_pose=choice(
            family, f"{path}.joint_state.pose", joint_config.get("pose", "qpos"), POSE
        ),
        joint_velocity=choice(
            family,
            f"{path}.joint_state.velocity",
            joint_config.get("velocity", "qvel"),
            VELOCITY,
        ),
        future_frames=frames,
        future_step=step,
        root_target=root is not None,
        joint_state=joint is not None,
        body_source=choice(
            family,
            f"{path}.body_source",
            block.get("body_source", "all"),
            ("all", "reward"),
        ),
        stored_action=stored_action,
    ), fast_settings
