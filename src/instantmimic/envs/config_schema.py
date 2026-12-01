"""Version admission for environment-owned configuration."""

from dataclasses import dataclass
from typing import Any

from instantmimic.envs.config_access import get_value


@dataclass(frozen=True, slots=True)
class EnvConfigSchema:
    family: str
    version: int

    def validate(self, cfg: Any) -> None:
        version = get_value(cfg, "schema_version", 1)
        if type(version) is not int or version != self.version:
            raise ValueError(
                f"{self.family} env.schema_version must be the integer "
                f"{self.version}, got {version!r}"
            )
