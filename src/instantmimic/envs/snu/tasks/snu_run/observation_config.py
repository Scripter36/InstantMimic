"""SNU Run's fixed observations and optional Fast writer settings."""

from instantmimic.envs.config_access import get_value
from instantmimic.envs.controls.fast_muscle.observation_schema import (
    FAST_KEYS,
    finite,
    observation_block,
)

FAMILY = "SNU Run"
_SCALE = "angular_velocity_scale"


def parse_observations(cfg):
    mode = get_value(get_value(cfg, "action", {}), "type", None)
    allowed = {_SCALE}
    if mode in {"torque", "musubi"} and get_value(cfg, "control", None) is None:
        allowed.update(FAST_KEYS)
    block = observation_block(cfg, FAMILY, allowed, retired=(_SCALE,))
    return finite(FAMILY, _SCALE, block.get(_SCALE)), block
