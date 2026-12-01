# Configuration

Every run is described by one Hydra config under `config/`. A task config is
usually short: it lists shared files in its `defaults` and overrides only what
differs. For example, `config/humanoid/imitation/walk_pd.yaml` builds on the
shared humanoid settings in `base.yaml` and sets its own motion (abridged):

```yaml
# @package _global_
defaults:
  - base
  - _self_

env:
  motion:
    source: data/humanoid/motions/mimickit/humanoid_walk_sanitized.pkl
experiment:
  directory: humanoid/imitation/walk_pd
```

Because values come from several files, print the resolved config to see what
a run will actually use:

```bash
uv run train --config-name humanoid/imitation/walk_pd --cfg job --resolve
```

## Sections

| Section | Contents | Page |
| --- | --- | --- |
| `env` | Simulation, motion, observations, rewards, resets and termination | [Environment](environment.md) |
| `env.action`, `env.muscle` | Action types and the muscle model | [Actions and muscles](actions-and-muscles.md) |
| `models` | Actor and critic networks and the action distribution | [Models](models.md) |
| `agent` | PPO rollouts, losses and optimizer | [PPO](ppo.md) |
| `trainer` | Iteration count, benchmark evaluation, stopping and resuming | [Training and playback](training-and-playback.md) |
| `experiment` | Run directory, logger and checkpoints | [Training and playback](training-and-playback.md) |
| `runtime` | Compilation, CUDA graphs and precision | [Training and playback](training-and-playback.md) |
| `play` | Playback, viewer, camera and video | [Training and playback](training-and-playback.md) |

The top level also holds `schema_version` (always `1`), `seed` (`-1` picks a
random seed, which is then saved with the run) and `task`, the Gymnasium
environment to create, such as `SNU-Imitation-v0`.

Each environment family owns its config version. Use `env.schema_version: 2`
for SNU imitation, command and Run, FreeMusco Run, imitation and command, and
Ant. BeyondMimic uses its own version-1 environment settings. Checkpoint format
`2` stores the run configuration in the adjacent `run_bundle/`.

## Overrides

Change any value from the command line with its full dotted path, and prefix a
key with `+` to add one that the config does not define:

```bash
uv run train --config-name humanoid/imitation/walk_pd \
  trainer.max_iterations=300 +experiment.group=walk-sweep
```

Quote lists and mappings for the shell, for example
`'env.spawn_offset=[0,0,0.05]'`.

## Units

- Training lengths and intervals (`trainer.max_iterations`,
  `trainer.benchmark.interval`, checkpoint intervals) count **iterations**. One
  PPO iteration collects `agent.rollouts` control steps from every environment
  and then updates the policy, so `num_envs: 2048` with `rollouts: 6` collects
  12,288 transitions per iteration.
- Episode, benchmark and playback lengths count **control steps** unless the
  key ends in `_s` or `_seconds`.
- Physical values are in SI units (metres, seconds, kilograms, radians), and keys in
  degrees end in `_deg`.
- A range is written as a two-element list, `[min, max]`, with both ends
  included.

## Validation

When a run starts, the config is checked before anything large is allocated.
Unknown keys, values out of range, incompatible combinations (for example a
compile mode that conflicts with the CUDA graph settings) and PPO batches that
do not divide evenly into minibatches are reported as errors. The `env` section
is checked by the environment itself when it is created.

To check every config in the repository without starting a run:

```bash
uv run python -m instantmimic.tools.validate_configs --allow-unprepared-assets --json
```

## Saved configs

Each run saves its resolved config and model files in `run_bundle/` next to its
checkpoints. `play` rebuilds the environment, model and agent from that bundle,
so a checkpoint plays only if the installed environment accepts the saved
`env.schema_version`. A bundle without that key was written by v0.2.0 and is
migrated when it is read. See
[configs and checkpoints from v0.2.0](#configs-and-checkpoints-from-v020).
Overrides under `play.*` change playback only. Overriding other sections at
playback time changes the restored config and prints a warning.

Training from a checkpoint with `trainer.initialization` uses the config given
on the command line, not the bundle. To resume a run, pass the same task config
it was started with.

## Configs and checkpoints from v0.2.0

v0.3.0 moved every environment family except BeyondMimic to
`env.schema_version: 2`: SNU imitation (including `humanoid/imitation/*_pd` and
the AMASS imitation configs), SNU command, SNU Run, FreeMusco Run, imitation and
command, and Ant.

v0.2.0 checkpoints still work. Their run bundle has no `env.schema_version`, so
`play`, command tasks loading a low-level checkpoint and MASS `musclenn_only`
resume convert the saved config on load and print a warning. The file is left
as is. Observations, reset frames (`reset.start_range`) and the network match
v0.2.0.

- To resume, pass the v0.3.0 config of the same name.
- FreeMusco imitation: add `env.reward.velocity_seam_policy=all_frames` to keep
  the v0.2.0 reward.
- A bundle with `env.motion.loop.velocity_extrapolate: true` can't be
  converted. Play it with v0.2.0.

Custom configs and overrides need the new keys below, all under `env`.
Observation groups take `{}` (on) or `false` (off), so `true` becomes `{}`.

| Family | v0.2.0 key | v0.3.0 key |
| --- | --- | --- |
| SNU imitation and command | `observations.include_root_target` | `observations.root_target` |
| | `observations.include_joint_state` | `observations.joint_state` |
| | `observations.joint_pose` | `observations.joint_state.pose` |
| | `observations.joint_velocity` | `observations.joint_state.velocity` |
| | `observations.future_frames` | `observations.future_reference.frames` |
| | `observations.future_frame_step` | `observations.future_reference.step` |
| | `observations.future_mode: none` | `observations.future_reference: false`, the default |
| | `observations.future_mode: phc_v6` | Removed. `future_reference` always uses this encoding |
| | `observations.previous_action: action` | `observations.previous_action: {source: action}` |
| | `observations.previous_action: null` | `observations.previous_action: false` with fast muscle control. v0.2.0 ignored the key for other controls and always observed the previous action, so use `{source: action}` |
| | `motion.loop.velocity_extrapolate` | Removed |
| SNU command | Low-level writer keys under `observations` | The same keys under `observations.low_level` |
| | `low_level_append_prior_to_obs` | `observations.prior_mean` |
| Fast muscle control | `observations.applied_torque: true` | `observations.applied_torque: {}` |
| | `observations.muscle_geometry: true` | `observations.muscle_geometry: {}` |
| FreeMusco Run | `qpos_observation_skip` | `observations.qpos_skip` |
| | `observation_include_target_forward_velocity` | `observations.target_forward_velocity` |
| | `observation_include_velocity_error` | `observations.velocity_error` |
| | `include_heading_frame_body_state_obs` | `observations.heading_body_state` |
| | `include_muscle_observation_blocks` | `observations.muscle_state` |
| FreeMusco imitation and command | `include_muscle_observation_blocks` | `observations.muscle_state` |
| | `include_phase_in_policy_obs` | `observations.phase` |
| | `include_heading_frame_body_state_obs` | Removed. These tasks did not read it |
| SNU Run and Ant | `angular_velocity_scale` | `observations.angular_velocity_scale` |

Each observation writer rejects keys it does not use. For example, remove
`observations.applied_torque: false` from a task without fast muscle control.
Two defaults also changed: `motion.loop.velocity_from_first_frame` and the
FreeMusco `smooth_cycle` now default to `false`.

The HPO search space `hpo/search_space/pd_training` lists the new observation
keys. It no longer lists `env.observations.previous_action` or
`env.motion.loop.velocity_extrapolate`, and it forbids `env.schema_version`.
