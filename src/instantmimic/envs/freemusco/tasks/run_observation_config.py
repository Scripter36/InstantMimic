"""Observation options for the two FreeMusco Run writers."""

from dataclasses import dataclass

from instantmimic.envs.config_access import get_value
from instantmimic.envs.controls.fast_muscle.observation_schema import (
    FAST_KEYS,
    choice,
    observation_block,
    option,
)

FAMILY = "FreeMusco Run"
_GROUPS = {
    "target_forward_velocity": True,
    "velocity_error": True,
    "heading_body_state": False,
    "muscle_state": True,
}
_FIXED = {"qpos_skip", "target_forward_velocity", "velocity_error"}


@dataclass(frozen=True)
class RunObservations:
    qpos_skip: str
    target_forward_velocity: bool
    velocity_error: bool
    heading_body_state: bool = False
    muscle_state: bool = False


def parse_observations(cfg, *, fast: bool):
    block = observation_block(
        cfg,
        FAMILY,
        {"qpos_skip", *_GROUPS, *FAST_KEYS} if fast else _FIXED,
        retired=(
            "qpos_observation_skip",
            "observation_include_target_forward_velocity",
            "observation_include_velocity_error",
            "include_heading_frame_body_state_obs",
            "include_muscle_observation_blocks",
        ),
    )
    resolved = RunObservations(
        qpos_skip=choice(
            FAMILY,
            "observations.qpos_skip",
            block.get(
                "qpos_skip",
                "forward_joint"
                if get_value(cfg, "forward_joint_name", None)
                else "first",
            ),
            ("first", "forward_joint"),
        ),
        **{
            key: option(block, FAMILY, key, default=default) is not None
            for key, default in _GROUPS.items()
            if fast or key in _FIXED
        },
    )
    return resolved, block
