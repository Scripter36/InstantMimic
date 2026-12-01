from __future__ import annotations

from typing import Any

from instantmimic.envs.controls.fast_muscle.config_models import (
    ActionSettings,
    ActivationVisualizationSettings,
    FastMuscleObservationSettings,
    MuscleSettings,
)
from instantmimic.envs.controls.fast_muscle.control import (
    FastMuscleBootstrapSettings,
    FastMuscleControlCfg,
)
from instantmimic.envs.controls.fast_muscle.settings import FastMuscleControlSettings
from instantmimic.envs.snu.tasks.snu_imitation.ctrl_control import SNUCtrlControlCfg
from instantmimic.rendering.character import resolve_character_render_mode

from .observation_config import FAMILY


def make_default_control_cfg(
    cfg: Any, *, observations
) -> SNUCtrlControlCfg | FastMuscleControlCfg:
    action = ActionSettings.from_env_cfg(cfg)
    action_mode = action.type
    if action_mode == "ctrl":
        return SNUCtrlControlCfg(
            action_dim=action.space,
            action_scale=action.scale,
            use_ref_action=False,
            action_mode="pd",
            clamp_actions=False,
        )
    if action_mode in {"torque", "musubi"}:
        muscle = MuscleSettings.from_env_cfg(cfg)
        settings = FastMuscleControlSettings.from_validated(
            action=action,
            muscle=muscle,
            observations=FastMuscleObservationSettings.from_observations(
                observations, family=FAMILY, fixed_previous_action=True
            ),
            visualization=ActivationVisualizationSettings.from_env_cfg(cfg),
            character_render_mode=resolve_character_render_mode(cfg),
        )
        return FastMuscleControlCfg(
            settings=settings,
            bootstrap=FastMuscleBootstrapSettings.from_settings(settings),
        )
    raise ValueError(
        f"Unsupported SNU Run env.action.type={action_mode!r}; expected one of "
        "'ctrl', 'torque', or 'musubi'."
    )
