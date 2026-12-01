"""Ant's fixed observation scale."""

from instantmimic.envs.controls.fast_muscle.observation_schema import (
    finite,
    observation_block,
)

FAMILY = "Ant"
_SCALE = "angular_velocity_scale"


def parse_angular_velocity_scale(cfg) -> float:
    block = observation_block(cfg, FAMILY, {_SCALE}, retired=(_SCALE,))
    return finite(FAMILY, _SCALE, block.get(_SCALE, 1.0))
