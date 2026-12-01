"""One-way migration of v0.2.0 (env schema 1) run configs to env schema 2.

v0.3.0 regrouped the observation keys of every environment family except
BeyondMimic and moved the families to ``env.schema_version: 2``. A run bundle
written by v0.2.0 has no ``env.schema_version``. Playback, a frozen command
producer and MASS ``musclenn_only`` resume read that bundle, so they migrate it
here before an environment admits it.

The migration reproduces what the v0.2.0 writers did, not what the v0.2.0 keys
say: v0.2.0 read some keys only on some paths and ignored them elsewhere, and
its defaults lived in the reading code. Each rule below cites the v0.2.0 read it
reproduces. A setting that schema 2 cannot express is rejected, never dropped.

Command-line overrides are not migrated: new runs use the schema-2 keys.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any

SCHEMA_1 = 1
SCHEMA_2 = 2

_SNU_FAST_ACTIONS = frozenset({"activation", "torque", "mass", "musubi"})
_SNU_RUN_FAST_ACTIONS = frozenset({"torque", "musubi"})
_FREEMUSCO_NON_FAST_ACTION = "mujoco_activation"


class EnvConfigMigrationError(ValueError):
    """A schema-1 run config uses a setting schema 2 cannot reproduce."""


def _group(enabled: Any) -> dict | bool:
    return {} if bool(enabled) else False


def _pop(block: dict, key: str, default: Any) -> Any:
    return block.pop(key) if key in block else default


def _reject_unknown(block: Mapping[str, Any], family: str, path: str) -> None:
    if block:
        raise EnvConfigMigrationError(
            f"{family} v0.2.0 config has env.{path} keys this migration does not "
            f"know: {sorted(block)}. Play it with InstantMimic v0.2.0."
        )


def _fast_observations(obs: dict, *, fixed_previous_action: bool = False) -> dict:
    """v0.2.0 FastMuscleObservationSettings.from_env_cfg read three keys.

    A writer with a fixed-width action block (SNU Run) kept that block when
    v0.2.0 set ``previous_action: null``; schema 2 names it ``source: stored``.
    """
    previous = _pop(obs, "previous_action", "action")
    if previous not in ("action", None):
        raise EnvConfigMigrationError(
            f"v0.2.0 observations.previous_action must be action or null, got {previous!r}"
        )
    # v0.2.0 never read actor_context; schema 2 treats an absent key as unset.
    obs.pop("actor_context", None)
    if previous == "action":
        previous_block: dict | bool = {"source": "action"}
    elif fixed_previous_action:
        previous_block = {"source": "stored"}
    else:
        previous_block = False
    return {
        "previous_action": previous_block,
        "applied_torque": _group(_pop(obs, "applied_torque", False)),
        "muscle_geometry": _group(_pop(obs, "muscle_geometry", True)),
    }


def _drop_fast_observations(obs: dict) -> None:
    """Writers without fast muscle control never read these keys in v0.2.0."""
    for key in (
        "previous_action",
        "applied_torque",
        "muscle_geometry",
        "actor_context",
    ):
        obs.pop(key, None)


def _snu_writer(obs: dict, *, fast: bool, family: str, path: str) -> dict:
    """v0.2.0 observation_runtime.resolve_observation_settings and its prev-action width."""
    obs = dict(obs)
    out: dict[str, Any] = {
        "root_target": _group(_pop(obs, "include_root_target", True)),
    }
    include_joint = bool(_pop(obs, "include_joint_state", True))
    pose = str(_pop(obs, "joint_pose", "qpos")).lower()
    # v0.2.0 resolve_joint_pose_mode accepted "default" as an alias of qpos.
    if pose == "default":
        pose = "qpos"
    velocity = str(_pop(obs, "joint_velocity", "qvel")).lower()
    out["joint_state"] = (
        {"pose": pose, "velocity": velocity} if include_joint else False
    )
    if "future_frames" not in obs:
        raise EnvConfigMigrationError(
            f"{family} v0.2.0 config lacks env.{path}.future_frames, which v0.2.0 required"
        )
    frames = int(obs.pop("future_frames"))
    step = obs.pop("future_frame_step", None)
    # v0.2.0 resolve_future_observation_mode stripped and lowercased the mode.
    mode = str(_pop(obs, "future_mode", "phc_v6")).strip().lower()
    if mode not in ("phc_v6", "none"):
        raise EnvConfigMigrationError(f"unknown v0.2.0 future_mode {mode!r}")
    out["future_reference"] = (
        {"frames": frames, "step": int(step)}
        if mode == "phc_v6" and frames > 0
        else False
    )
    out["body_source"] = str(_pop(obs, "body_source", "all")).lower()
    if fast:
        out.update(_fast_observations(obs))
    else:
        # v0.2.0 sized the previous-action block from model.nu whenever the
        # control pipeline was not fast muscle; previous_action was not read.
        obs.pop("previous_action", None)
        obs.pop("applied_torque", None)
        obs.pop("muscle_geometry", None)
        out["previous_action"] = {"source": "action"}
    _reject_unknown(obs, family, path)
    return out


def _snu_motion(env: dict, family: str) -> None:
    """v0.2.0 MotionLoopSettings defaults and loader seam policy."""
    motion = env.get("motion")
    if not isinstance(motion, dict):
        return
    loop = dict(motion.get("loop") or {})
    if loop.pop("velocity_extrapolate", False):
        raise EnvConfigMigrationError(
            f"{family} env.motion.loop.velocity_extrapolate=true has no schema-2 "
            "equivalent for wrapping clips. Play this run with InstantMimic v0.2.0."
        )
    # v0.2.0 default was true; schema 2 defaults to false.
    loop.setdefault("velocity_from_first_frame", True)
    # v0.2.0 honored a MimicKit/NPZ clip's loop_mode and wrapped BVH and HDF5.
    loop.setdefault("kind", "auto")
    motion["loop"] = loop
    # v0.2.0 used recorded HDF5 qvel when the loader left qpos unmodified.
    motion.setdefault("velocity_source", "prefer_recorded")
    _snu_reset_horizon(env, loop)


def _snu_reset_horizon(env: dict, loop: dict) -> None:
    """Keep v0.2.0's reset start range without reading the motion files.

    v0.2.0 compute_reset_start_horizon_steps used a one-step horizon whenever
    the loop was smoothed or took its seam velocity from the first frame, and
    otherwise the episode length plus the future-reference horizon. Schema 2
    picks the one-step horizon from the clips' loop kind, so the migration
    states the v0.2.0 choice with ``reset.start_range``.
    """
    reset = dict(env.get("reset") or {})
    if reset.get("start_horizon_s") is not None or "start_range" in reset:
        return
    looped = bool(loop.get("smooth", False)) or bool(loop["velocity_from_first_frame"])
    reset["start_range"] = "loop" if looped else "episode"
    env["reset"] = reset


def _snu_imitation(cfg: dict) -> None:
    env = cfg["env"]
    action = env.get("action") or {}
    fast = action.get("type") in _SNU_FAST_ACTIONS and env.get("control") is None
    env["observations"] = _snu_writer(
        env.get("observations") or {},
        fast=fast,
        family="SNU Imitation",
        path="observations",
    )
    _snu_motion(env, "SNU Imitation")


def _snu_command(cfg: dict) -> None:
    env = cfg["env"]
    # v0.2.0 command writers were ctrl producers (low_level_runtime required ctrl).
    low_level = _snu_writer(
        env.get("observations") or {},
        fast=False,
        family="SNU Command",
        path="observations",
    )
    env["observations"] = {
        "low_level": low_level,
        # v0.2.0 low_level_runtime read env.cfg.low_level_append_prior_to_obs;
        # SNUCommandEnvCfg defaulted it to true.
        "prior_mean": _group(_pop(env, "low_level_append_prior_to_obs", True)),
    }
    _snu_motion(env, "SNU Command")


def _snu_run(cfg: dict) -> None:
    env = cfg["env"]
    obs = dict(env.get("observations") or {})
    action = env.get("action") or {}
    fast = action.get("type") in _SNU_RUN_FAST_ACTIONS and env.get("control") is None
    new = _fast_observations(obs, fixed_previous_action=True) if fast else {}
    if not fast:
        _drop_fast_observations(obs)
    _reject_unknown(obs, "SNU Run", "observations")
    if "angular_velocity_scale" not in env:
        raise EnvConfigMigrationError(
            "SNU Run v0.2.0 config lacks env.angular_velocity_scale, which v0.2.0 required"
        )
    new["angular_velocity_scale"] = env.pop("angular_velocity_scale")
    env["observations"] = new


def _ant(cfg: dict) -> None:
    env = cfg["env"]
    obs = dict(env.get("observations") or {})
    _reject_unknown(obs, "Ant", "observations")
    # v0.2.0 AntEnvCfg defaulted the scale to 1.0.
    env["observations"] = {
        "angular_velocity_scale": _pop(env, "angular_velocity_scale", 1.0)
    }


def _freemusco_run(cfg: dict) -> None:
    env = cfg["env"]
    action = env.get("action") or {}
    fast = action.get("type") != _FREEMUSCO_NON_FAST_ACTION
    obs = dict(env.get("observations") or {})
    new: dict[str, Any] = {}
    if "qpos_observation_skip" in env:
        new["qpos_skip"] = str(env.pop("qpos_observation_skip")).strip().lower()
    # v0.2.0 freemusco_run_env read both with default true on every path.
    new["target_forward_velocity"] = _group(
        _pop(env, "observation_include_target_forward_velocity", True)
    )
    new["velocity_error"] = _group(
        _pop(env, "observation_include_velocity_error", True)
    )
    muscle = _pop(env, "include_muscle_observation_blocks", True)
    heading = _pop(env, "include_heading_frame_body_state_obs", False)
    if fast:
        # v0.2.0 read these only after attaching the fast-muscle controller.
        new["muscle_state"] = _group(muscle)
        new["heading_body_state"] = _group(heading)
        new.update(_fast_observations(obs))
    else:
        _drop_fast_observations(obs)
    _reject_unknown(obs, "FreeMusco Run", "observations")
    env["observations"] = new


def _freemusco_imitation(cfg: dict) -> None:
    from instantmimic.envs.freemusco.tasks.freemusco_imitation.runtime import (
        FreemuscoImitationProfile,
    )

    env = cfg["env"]
    profile = FreemuscoImitationProfile.from_cfg(env)
    obs = dict(env.get("observations") or {})
    new: dict[str, Any] = {
        "muscle_state": _group(_pop(env, "include_muscle_observation_blocks", True)),
    }
    # v0.2.0 runtime: a profile that requires phase ignored the flag.
    phase = _pop(env, "include_phase_in_policy_obs", True)
    if profile.phase_observation_mode != "required":
        new["phase"] = _group(phase)
    env.pop("include_heading_frame_body_state_obs", None)  # never read
    new.update(_fast_observations(obs))
    _reject_unknown(obs, "FreeMusco Imitation", "observations")
    env["observations"] = new

    # v0.2.0 runtime smoothed only a looping clip under the
    # extrapolated_root_cycle profile and then forced first-frame seam
    # velocity; otherwise it kept the recorded library. The tracking reward
    # read the raw flags (all with code default false).
    smooth = bool(env.get("smooth_cycle", False))
    first = bool(env.get("loop_boundary_vel_from_first_frame", False))
    extrapolate = bool(env.get("loop_boundary_vel_extrapolate", False))
    applied = (
        smooth
        and bool(env.get("motion_loop", True))
        and profile.smoothing_mode == "extrapolated_root_cycle"
    )
    env["smooth_cycle"] = applied
    env["loop_boundary_vel_from_first_frame"] = applied
    env["loop_boundary_vel_extrapolate"] = False
    env["motion_velocity_source"] = "derive" if applied else "prefer_recorded"
    reward = dict(env.get("reward") or {})
    reward["velocity_seam_policy"] = (
        "all_frames" if (smooth or first or extrapolate) else "fade"
    )
    env["reward"] = reward


_FAMILIES: dict[str, Callable[[dict], None]] = {
    "SNU-Imitation-v0": _snu_imitation,
    "SNU-Command-v0": _snu_command,
    "SNU-Run-v0": _snu_run,
    "FreeMusco-Run-v0": _freemusco_run,
    "Isaac-Ant-Direct-v0": _ant,
}


def _family_migration(task: str) -> Callable[[dict], None] | None:
    if task in _FAMILIES:
        return _FAMILIES[task]
    if task.startswith("FreeMusco-") and ("Imitation" in task or "Command" in task):
        return _freemusco_imitation
    return None


def needs_env_schema_migration(cfg: Mapping[str, Any]) -> bool:
    task = str(cfg.get("task", ""))
    env = cfg.get("env") or {}
    return _family_migration(task) is not None and "schema_version" not in env


def migrate_env_schema_1_to_2(cfg: Mapping[str, Any]) -> dict:
    """Return a schema-2 copy of a v0.2.0 run config (plain containers)."""

    out = copy.deepcopy(dict(cfg))
    out["env"] = copy.deepcopy(dict(out.get("env") or {}))
    migrate = _family_migration(str(out.get("task", "")))
    if migrate is None or "schema_version" in out["env"]:
        return out
    migrate(out)
    out["env"]["schema_version"] = SCHEMA_2
    return out


__all__ = [
    "EnvConfigMigrationError",
    "migrate_env_schema_1_to_2",
    "needs_env_schema_migration",
]
