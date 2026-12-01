"""Shared admission helpers for grouped observations."""

import math
from collections.abc import Collection, Mapping
from typing import Any

from instantmimic.envs.config_access import get_value

FAST_KEYS = frozenset(
    {"previous_action", "applied_torque", "muscle_geometry", "actor_context"}
)


def config_error(family: str, path: str, detail: str) -> ValueError:
    return ValueError(f"{family} env.{path} {detail}")


def validate_observation_block(
    block: Any, family: str, allowed: Collection[str], *, path: str = "observations"
) -> Mapping[str, Any]:
    if not isinstance(block, Mapping):
        raise config_error(family, path, "must be a mapping")
    for key in block:
        if key not in allowed:
            raise config_error(family, f"{path}.{key}", "is unsupported by this writer")
    return block


def observation_block(
    cfg: Any, family: str, allowed: Collection[str], *, retired: Collection[str] = ()
) -> Mapping[str, Any]:
    authored = cfg if isinstance(cfg, Mapping) else vars(cfg)
    for key in retired:
        if key in authored:
            raise config_error(family, key, "is retired in schema version 2")
    return validate_observation_block(
        get_value(cfg, "observations", {}), family, allowed
    )


def option(
    block: Mapping[str, Any],
    family: str,
    key: str,
    *,
    default: bool,
    members: Collection[str] = (),
    path: str = "observations",
) -> Mapping[str, Any] | None:
    value = block.get(key, {} if default else False)
    if value is False:
        return None
    path = f"{path}.{key}"
    if not isinstance(value, Mapping):
        raise config_error(family, path, "must be false or a mapping")
    for member in value:
        if member not in members:
            raise config_error(family, f"{path}.{member}", "is unsupported")
    return value


def choice(family: str, path: str, value: Any, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise config_error(family, path, f"must be one of {', '.join(choices)}")
    return value


def finite(family: str, key: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise config_error(family, f"observations.{key}", "must be a finite number")
    return float(value)
