"""Select the low-level writer and the outer command observations."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import DictConfig

from instantmimic.envs.controls.fast_muscle.observation_schema import (
    config_error,
    observation_block,
    option,
)
from instantmimic.envs.snu.tasks.snu_imitation import model_metadata
from instantmimic.envs.snu.tasks.snu_imitation.motion_reference import (
    load_single_motion_reference_data,
)
from instantmimic.envs.snu.tasks.snu_imitation.motion_settings import MotionSettings
from instantmimic.envs.snu.tasks.snu_imitation.observation_config import (
    CoreObservationOptions,
    resolve_writer_options,
)
from instantmimic.utils.project_paths import resolve_project_path_pattern

FAMILY = "SNU Command"


def resolve_command_observations(cfg):
    block = observation_block(
        cfg,
        FAMILY,
        {"low_level", "prior_mean"},
        retired=("low_level_append_prior_to_obs",),
    )
    writer = resolve_writer_options(
        cfg, FAMILY, block.get("low_level", {}), path="observations.low_level"
    )
    prior = option(block, FAMILY, "prior_mean", default=True) is not None
    return writer, prior


@dataclass(frozen=True)
class ProducerObservationRecipe:
    cfg: DictConfig
    bundle_config: Path
    core: CoreObservationOptions

    def resolve_bodies(self, env) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
        """Recover the producer's ordered body columns for the frozen writer."""
        reference = SimpleNamespace(
            cfg=self.cfg,
            model=env.model,
            device=torch.device("cpu"),
            step_dt=env.step_dt,
        )
        reference.root_body_idx = model_metadata.resolve_root_body_id(reference)
        roles = model_metadata.resolve_env_dof_roles(reference)
        if (
            roles.root_body != env.dof_roles.root_body
            or roles.joint_ids != env.dof_roles.joint_ids
            or roles.passive_bodies != env.dof_roles.passive_bodies
        ):
            raise config_error(
                FAMILY,
                "low_level_checkpoint",
                "producer and command must agree on the root body and ordered character coordinates",
            )
        bodies = tuple(i for i in range(roles.nbody) if i not in roles.passive_bodies)
        if not (self.core.body_source == "reward" or self.core.future_frames):
            return bodies, None

        motion = MotionSettings.from_env_cfg(self.cfg)
        if motion.tracking_body_names:
            reference_bodies = {
                env.model.body(name).id for name in motion.tracking_body_names
            }
        else:
            # A valid producer has the same reference mask across its clip bank.
            paths = resolve_project_path_pattern(
                motion.source[0],
                extra_roots=(self.bundle_config.parents[2], self.bundle_config.parent),
            )
            if not paths:
                raise FileNotFoundError(
                    f"Producer motion.source pattern matched no files: {motion.source[0]}"
                )
            reference.motion_settings = motion.model_copy(update={"cache_mode": "off"})
            payload = load_single_motion_reference_data(reference, str(paths[0]))
            reference_bodies = set(
                payload["body_mask"].nonzero(as_tuple=True)[0].tolist()
            )
        reward_bodies = tuple(sorted(reference_bodies - {0, *roles.passive_bodies}))
        return (
            reward_bodies if self.core.body_source == "reward" else bodies,
            reward_bodies,
        )
