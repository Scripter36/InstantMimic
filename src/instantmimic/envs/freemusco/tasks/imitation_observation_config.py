"""FreeMusco imitation observation groups and motion recipe."""

from dataclasses import dataclass

from instantmimic.envs.config_access import get_value
from instantmimic.envs.controls.fast_muscle.observation_schema import (
    FAST_KEYS,
    choice,
    config_error,
    observation_block,
    option,
)

IMITATION = "FreeMusco Imitation"
COMMAND = "FreeMusco Command"


def parse_observations(cfg, *, family: str, phase_required: bool):
    allowed = {"muscle_state"} | FAST_KEYS
    # Only a frozen decoder has a prior mean to append to the observation.
    if family == COMMAND and get_value(cfg, "command_policy_mode") == "frozen_latent":
        allowed.add("prior_mean")
    if not phase_required:
        allowed.add("phase")
    block = observation_block(
        cfg,
        family,
        allowed,
        retired=(
            "include_muscle_observation_blocks",
            "include_phase_in_policy_obs",
            "include_heading_frame_body_state_obs",
        ),
    )
    return (
        option(block, family, "muscle_state", default=True) is not None,
        phase_required or option(block, family, "phase", default=True) is not None,
        block,
    )


@dataclass(frozen=True)
class MotionRecipe:
    smooth: bool
    blend_frames: int
    derive: bool
    from_first_frame: bool
    extrapolate: bool
    reward_all_frames: bool

    @classmethod
    def from_cfg(cls, cfg, *, family: str, smoothing_mode: str) -> "MotionRecipe":
        supports_seam = smoothing_mode == "extrapolated_root_cycle" and bool(
            get_value(cfg, "motion_loop", False)
        )
        flags = {}
        for key in (
            "smooth_cycle",
            "loop_boundary_vel_from_first_frame",
            "loop_boundary_vel_extrapolate",
        ):
            value = get_value(cfg, key, False)
            if type(value) is not bool:
                raise config_error(family, key, "must be a boolean")
            if value and not supports_seam:
                raise config_error(
                    family,
                    key,
                    "requires looping motion and the extrapolated_root_cycle profile",
                )
            flags[key] = value
        smooth, first, extrapolate = flags.values()
        if first and extrapolate:
            raise config_error(
                family,
                "loop_boundary_vel_extrapolate",
                "requires loop_boundary_vel_from_first_frame=false",
            )
        source = choice(
            family,
            "motion_velocity_source",
            get_value(
                cfg, "motion_velocity_source", "derive" if smooth else "prefer_recorded"
            ),
            ("derive", "prefer_recorded"),
        )
        if source == "prefer_recorded" and (smooth or first or extrapolate):
            raise config_error(
                family,
                "motion_velocity_source",
                "must be derive when smoothing or synthesizing seam velocity",
            )
        blend = get_value(cfg, "smooth_cycle_blend_frames", 30)
        if type(blend) is not int or blend < 0:
            raise config_error(
                family, "smooth_cycle_blend_frames", "must be a nonnegative integer"
            )
        seam = choice(
            family,
            "reward.velocity_seam_policy",
            get_value(
                get_value(cfg, "reward", {}),
                "velocity_seam_policy",
                "all_frames" if first or extrapolate else "fade",
            ),
            ("all_frames", "fade"),
        )
        return cls(
            smooth, blend, source == "derive", first, extrapolate, seam == "all_frames"
        )
