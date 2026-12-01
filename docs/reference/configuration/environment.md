# Environment

The `env` section belongs to the environment selected by `task`. This page
describes the motion-imitation environment (`SNU-Imitation-v0`) used by the
humanoid, SNU and AMASS imitation tasks. Tasks that select another
environment define their own `env` keys in their resolved config.

See [Actions and muscles](actions-and-muscles.md) for controller settings.

The humanoid walk, for example, resolves to (abridged):

```yaml
env:
  schema_version: 2
  sim:
    mjcf_path: data/humanoid/mjcf/humanoid_pd.xml
    hz: 120
    integrator: implicitfast
  scene:
    num_envs: 2048
  decimation: 4
  episode_length_s: 15.0
  motion:
    source: data/humanoid/motions/mimickit/humanoid_walk_sanitized.pkl
  observations:
    root_target: false
    joint_state: {pose: 6d, velocity: qvel}
    future_reference: {frames: 1, step: 1}
    previous_action: {source: action}
  reset:
    random_start: true
    motion_noise_std: 0.02
  reward:
    tracking:
      type: body_state
      frame: world
      weights: {position: 100.0, rotation: 5.0, linear_velocity: 0.1, angular_velocity: 0.1}
    combination:
      type: power_sum
      q: 2.0
  termination:
    min_torso_height: 0.8
    early:
      type: reward
      reward_threshold: 0.15
      consecutive_steps: 4
```

## Simulation

| Key | Meaning |
| --- | --- |
| `sim.mjcf_path` | The MuJoCo model |
| `sim.hz` | Physics rate in Hz |
| `decimation` | Physics steps per policy step. The policy runs at `hz / decimation` |
| `sim.integrator` | `implicitfast`, `euler` or `rk4` |
| `sim.njmax`, `sim.nconmax` | Constraint and contact capacity per environment |
| `sim.iterations`, `sim.ls_iterations` | Solver and line-search iterations |
| `scene.num_envs` | Number of parallel environments |
| `episode_length_s` | Maximum episode length in seconds |

`use_cuda_graph`, `use_parallelized_kernel_launch` and `use_optimized_kernel`
control how the simulation step is executed (see
[Simulation](../simulation.md#configuration)).

## Motion

`motion.source` is a path, a glob pattern or a list of either, relative to the
repository root. MimicKit `.pkl` and `.npz`, BVH and HDF5 motion files are
supported. With several clips, each episode starts from one of them.

| Key | Meaning |
| --- | --- |
| `motion.scale`, `motion.offset` | Scale and translate the motion before use |
| `motion.bvh_map` | Maps BVH joint names to model body names |
| `motion.loop.kind` | `auto` follows the clip format and its loop metadata. `wrap` computes a root transform across the seam. `clamp` uses an open endpoint |
| `motion.loop.smooth` | For wrap clips, blend the end into the start over `blend_frames` frames. Set `mode` to `tail_warp` or `c1_bridge` |
| `motion.loop.velocity_from_first_frame` | For wrap clips, derive the final velocity across the seam. For BVH and MimicKit wrap clips, `smooth: true` also implies it; for HDF5 clips, smoothing leaves this setting unchanged |
| `motion.velocity_source` | `derive` differentiates poses. `prefer_recorded` uses recorded HDF5 velocities when compatible with pose processing |
| `reward.reference_velocity.seam_policy` | `all_frames` includes the seam in velocity tracking. `exclude_last` masks the final frame |
| `spawn_offset` | Offset added to the character's starting position |

## Observations

An observation group uses a mapping to include the block and `false` to omit
it. Use `{}` to include a group with its default settings.

| SNU imitation key | Meaning |
| --- | --- |
| `observations.root_target` | Reference root position and rotation, included by default |
| `observations.joint_state` | `pose` selects `qpos`, `6d` or `multi_hinge_local_quat`. `velocity` selects `qvel`, `hinge_local_angvel` or `multi_hinge_local_angvel`. Both support `match_reward` |
| `observations.body_source` | `all` uses the full body set. `reward` uses the bodies selected for tracking |
| `observations.future_reference` | `frames` sets the number of future samples and `step` sets the spacing in motion frames. The first sample is the next frame. The group is optional |
| `observations.previous_action` | `{source: action}` includes the previous action. This group is included by default |
| `observations.applied_torque` | For fast muscle control, include applied torques on character joints |
| `observations.muscle_geometry` | For MASS, include the policy's muscle geometry input, enabled by default |

`future_reference` uses the [PHC](https://arxiv.org/abs/2305.06456) encoding
for the root and reward bodies. It includes differences in position, rotation
and velocities, together with the reference position and rotation in the
character's heading frame.

SNU command configs, including AMASS, put the tracking writer under
`observations.low_level`. With checkpoint autoload enabled, the producer's
schema-v2 run bundle supplies that writer. The command config owns
`observations.prior_mean`, which controls whether the outer policy sees the
frozen prior mean.

FreeMusco Command (ostrich) accepts `env.observations.prior_mean` only with
`env.command_policy_mode=frozen_latent`; the direct and end-to-end modes reject
it. When enabled, the frozen decoder's prior mean is appended after the command
columns, so the policy observation is the deployable state, then the command,
then the prior mean.

FreeMusco Run groups forward speed targets and errors under
`observations.target_forward_velocity` and `observations.velocity_error`.
`observations.qpos_skip` selects `first` or `forward_joint`. Its fast writer
also supports `observations.heading_body_state` and
`observations.muscle_state`. FreeMusco imitation and command use
`observations.muscle_state` and support `observations.phase` on profiles
with configurable phase. Set `motion_velocity_source` and
`reward.velocity_seam_policy` to control reference velocity and tracking at
the seam.

Ant and SNU Run set the angular velocity scale with
`observations.angular_velocity_scale`.

## Resets

| Key | Meaning |
| --- | --- |
| `reset.random_start` | Start each episode from a random frame instead of the first |
| `reset.motion_noise_std` | Noise added to the reference pose at reset |
| `reset.deterministic` | Use the same start every time |
| `reset.motion_index`, `reset.start_frame` | Start from a specific clip and frame |
| `reset.start_range` | Frames a random start may use: `auto` (default) any frame if every clip loops, else frames with a full episode of motion left; `loop` any frame; `episode` frames with a full episode left. Ignored with `termination.motion_end` or `reset.start_horizon_s` |

`adaptive_sampling` starts more episodes from the parts of the motion where the
policy does poorly. With `enabled: true` and the default
`method: reward_softmax`, the motion is split into chunks of
`chunk_size` frames, each chunk keeps a running average (`ema_alpha`) of the
episode `metric` (`reward` or `length`) started from it, and chunks are sampled
with a softmax at `temperature`. `random_sample_prob` keeps some uniform
sampling. Adaptive sampling only applies with `reset.random_start: true` and
`reset.deterministic: false`.

## Reward

The tracking reward compares the character with the reference at every step.

`reward.tracking.type` selects what is compared:

- `body_state`: the position, rotation, linear and angular velocity of each
  body, in the `frame` given (`world` for the included tasks). `weights` sets
  the weight of each of the four errors, and `body_weights` can weight bodies
  individually.
- `joint`: joint angles and velocities.

`reward.combination.type` turns the weighted errors into one reward:

| Type | Reward |
| --- | --- |
| `product` | Product of the per-term rewards `exp(-weight * error)` |
| `weighted_sum` | Sum of the per-term rewards, weighted by `combination.weights` |
| `raw_sum` | `reward.alive` minus the weighted errors |
| `power_sum` | One reward from the total weighted error $E$: $\exp(-\beta E)$ for `q: 1`, and $(1 + (q - 1)\beta E)^{-1/(q-1)}$ otherwise. `beta` is $\beta$, and `epsilon` is the smallest reward |

In `product` and `weighted_sum`, `reward.alive` (default 0) sets a floor on
each per-term reward, which becomes `alive + (1 - alive) * exp(-weight * error)`.
`reward.combination.scale` multiplies the result. Logged per-term rewards are
unscaled.

`reward.action_smoothness` adds a term `exp(-weight * mean(delta^2))` that
penalizes changes in the command from one control step to the next. It works
with `torque` actions, where the command is the joint torque divided by
`torque_gain`, and with `mass` pose output, where it is the PD target. `source`
selects `torque`, `pd_target` or `auto` (the one that fits the action type).
Other action types, including `musubi`, are rejected at startup.

## Termination

An episode ends when the time limit is reached, when the torso falls below
`termination.min_torso_height`, or, with `termination.nonfinite: true`, when the
simulation produces non-finite values. By default a clip loops when the
episode outlasts it. With `termination.motion_end: true`, reaching the clip's
last frame ends the episode instead.

`termination.early` optionally ends episodes where the character has lost
track of the reference:

| `type` | Ends the episode when |
| --- | --- |
| `reward` | The reward stays below `reward_threshold` for `consecutive_steps` steps |
| `phc_tracking` | The mean body position error exceeds `distance` (in metres) |
| `deviation_bounds` | The centre of mass (`com_distance`), chosen bodies (`body_distance`) or joints (`joint_angle`) move too far from the reference |

## Observation noise

`observation_noise` adds Gaussian noise to the policy's observations during
training. `std` sets its size and `units` its scale: `normalized` (relative to
the observation normalizer, the default) or `raw`. Benchmarks and playback see
clean observations.

## Debugging non-finite states

With `nan_debug.enabled: true`, the environment keeps the last `buffer_size`
steps of every environment and, when one produces a non-finite state, renders up
to `max_env_videos` videos of what led to it in `output_directory`. Training
then stops, unless `raise_on_nan` is set to `false`.
