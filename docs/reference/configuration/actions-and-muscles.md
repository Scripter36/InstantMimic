# Actions and muscles

`env.action` defines what the policy outputs and how it moves the character.
`env.muscle` configures the muscle model used by the muscle-actuated tasks.

## Action types

| `env.action.type` | The policy outputs | Used by |
| --- | --- | --- |
| `ctrl` | Controls for the model's MuJoCo actuators, such as PD targets | Humanoid PD imitation |
| `musubi` | Muscle activations, mapped to joint torques inside the policy; PPO explores around those torques | [MUSUBI](../../guides/muscle-control.md#musubi) |
| `mujoco_activation` | Activations for the model's MuJoCo muscle actuators | No included config |
| `activation` | One excitation per muscle, clamped to $[0, 1]$ | Activation-output baselines |
| `torque` | Joint torques | Direct-torque baselines |
| `mass` | A pose or torque target that MuscleNN turns into muscle activations | [MASS](../../guides/muscle-control.md#mass-baseline) |

`env.action.space` is the action size, which depends on the model.

An action type comes with matching observation, model and agent settings, so
switch between them by choosing another task config or by adding a preset to a
config's `defaults` rather than overriding `env.action.type` alone:

```yaml
defaults:
  - base
  - presets/activation_mode@_global_
  - _self_
```

The SNU presets are in `config/snu_humanoid/imitation/presets/`.

### `ctrl`

`scale` multiplies the action. With `use_reference: true`, the action is added
to the reference motion's actuator targets, so the policy learns a correction
to the reference instead of the full command.

### `torque`

`scale` maps the policy output to torques. A number scales every joint
equally, a list gives one scale per joint, and `auto` uses the torque range the muscles can produce in the rest pose.
`bounds.env_clip: true` clips the torque to what the muscles can produce in the
current pose (the muscle-bounded baseline), and `false` leaves it unconstrained.

### `musubi`

The actor outputs one value per muscle. `activation.function` turns it into an
activation, and the policy's differentiable muscle layer turns the activations
into joint torques in the current pose. These torques, divided by `scale`, are
the mean of the action distribution. The environment applies the muscle torques
of the same activations on every physics substep, recomputed in the current
pose, plus the sampled offset from the mean (see
[MUSUBI](../../guides/muscle-control.md#musubi)).

| Key | Meaning |
| --- | --- |
| `scale` | Torque per unit of policy action. A positive number applies to every joint coordinate, a list gives one nonnegative value per coordinate (0 removes that coordinate from the action), and `auto` starts from `adaptive_scale.margin` times half the torque range the muscles can produce in the rest pose, floored at `adaptive_scale.min_scale` |
| `activation.function` | `clamp` limits the actor output to $[0, 1]$, `sigmoid` applies a logistic function, and `identity` uses it unchanged. Default `clamp` |
| `activation.bias` | Added to the actor output before `function`. Default 0 |
| `activation.sigmoid_gain` | With `sigmoid`, the activation is `sigmoid(sigmoid_gain * (output + bias))`. Default 1 |
| `activation.clamp_in_env` | Clamp the activations the environment applies to $[0, 1]$. The actor projects its torque mean from the same clamped activations, so the mean is the torque the environment applies. Only changes the result with `identity`, since `clamp` and `sigmoid` already stay in that range. Default `true` |
| `bounds.env_clip` | Clip the applied torque to the range the muscles can produce in the current pose. Default `false` |
| `bounds.actor_clip` | Clip the sampled action to the range the muscles can produce in the pose the actor sees. Default `false`. With `state_dependent_scale` it is required, but the sampled action is not clipped: the range only normalizes the mean, so use `bounds.env_clip` to limit the applied torque |
| `bounds.chunk_size` | Joint coordinates processed together when computing torque ranges. It changes memory use and speed, not results. Default 8 |
| `state_dependent_scale` | Express the action in units of half the torque range of the current pose instead of `scale`. Requires `bounds.actor_clip` and cannot be combined with `adaptive_scale.enabled`. Default `false`; no included config enables it |

`adaptive_scale` updates `scale` during training. After each PPO update and
before the next rollout, it samples states of the rollout that update used,
computes the half torque range of each joint coordinate in each state, and sets
a target scale from a percentile of those ranges. The scale moves toward the
target through an exponential moving average of its logarithm, limited per
update by `update_ratio`. Checkpoints save the adapted scale in their
environment state; resuming or playing back an adaptive-scale checkpoint
without it is an error. `policy_init` loads only the policy weights and always
starts from the new run's scale and adaptive statistics:

| Key | Meaning |
| --- | --- |
| `enabled` | Turn the update on. With `false`, the starting scale is kept. Default `false` |
| `percentile` | Percentile of the half torque ranges used as the target, in $(0, 100]$. Default 95 |
| `margin` | Positive factor applied to that percentile, and to the `auto` starting scale. Default 1 |
| `ema_alpha` | Weight of the new target in the moving average, in $(0, 1]$. Default 0.2 |
| `update_ratio` | Ascending, positive `[min, max]` factor by which the scale may change in one update. Default `[0.98, 1.02]` |
| `min_scale` | Lower limit of the target and the `auto` starting scale, at least $10^{-6}$. Default $10^{-3}$ |
| `sample_count` | Rollout states sampled per update, spread evenly over the rollout. Default 4096 |
| `batch_size` | States evaluated at once. Default 512 |
| `warmup_updates` | PPO updates before the first scale update. Default 5 |
| `update_interval` | PPO updates between scale updates. Default 1 |

The SNU imitation configs use `ema_alpha: 0.05`, `sample_count: 1024`,
`batch_size: 1024` and `update_ratio: [0.98, 1.02]`; `snu_humanoid/run/musubi`
uses `ema_alpha: 0.05` with `sample_count: 4096` and `batch_size: 512`, and the
LAFAN latent policy `ema_alpha: 0.01` with `update_ratio: [0.998, 1.002]`. The
FreeMusco configs use `ema_alpha: 0.15`, `sample_count: 4096`, `batch_size: 512`
and `update_ratio: [0.95, 1.05]`; the Chimanoid single-clip imitation, the
ostrich multi-clip, latent-policy and `e2e` configs leave the update off and use
a fixed per-coordinate `scale`. All use `percentile: 95`, `margin: 1`,
`warmup_updates: 5` and `update_interval: 1`.

`env.muscle.passive_force.actor: true` adds passive muscle forces to the actor's
torques, and the MUSUBI configs set `passive_force.env: false` so that the
environment does not apply them a second time. `agent.activation_bounds` adds
the boundary loss and `agent.activation_regularization` a penalty on the
activations (see [PPO](ppo.md#optional-blocks)).

### `mass`

`policy_output` sets what the policy controls:

| Key | Meaning |
| --- | --- |
| `policy_output.type` | `pose` or `torque` |
| `policy_output.scale` | For `pose`, the residual scale in radians. For `torque`, as for `torque` actions above |
| `policy_output.reference` | For `pose`, the pose the residual is added to: `motion` or `rest` |
| `policy_output.stable_pd` | For `pose`, the StablePD controller: `mjcf_path` (the model whose actuator gains it uses), `kp_scale`, `kv_scale` |

`muscle_nn` configures the MuscleNN coordinator:

| Key | Meaning |
| --- | --- |
| `hidden_dims` | Hidden layer sizes |
| `output_activation` | Output function: `tanh_relu` for pose and `sine` for torque by default. A checkpoint only loads with the setting it was trained with |
| `input_scale`, `target_scale` | Scales applied to the inputs and the torque target |
| `optimizer`, `learning_rate`, `batch_size`, `epochs`, `grad_clip` | How MuscleNN is trained |
| `target_loss_weight`, `regularization_weight` | Weights of the torque-matching loss and the activation regularization |
| `buffer_capacity` | Number of recent samples MuscleNN trains on |
| `substep_sampling_mode` | Train on `all` physics substeps or a `random` one per step |
| `frozen` | Keep MuscleNN fixed, for example when starting from a trained checkpoint |

## Muscle model

| Key | Meaning |
| --- | --- |
| `force_scale` | Multiplier on all muscle forces |
| `length_range` | Range of normalized muscle length used for the force-length curves and observations |
| `active_force` | Active force-length curve: `type: gaussian` (with `gamma`, `lmin`, `lmax`) or `type: mujoco` |
| `passive_force` | Passive force-length curve: `type: exponential` (with `k_pe`, `e_mo`, `lmax`, `fpmax`) or `type: mujoco`. `env: true` applies it in the simulation. `actor: true` adds it to the MUSUBI actor's torques |
| `force_velocity` | Force-velocity relation: `enabled`, `vmax`, `fvmax`, and `implicit` to integrate its damping implicitly |
| `metadata_path` | Optional file with extra muscle metadata |

Muscles act instantly, without activation dynamics, and follow paths of
waypoints attached to bodies, optionally wrapping around spheres and cylinders.
See [Muscle simulation and control](../../guides/muscle-control.md#simulation-details).
To print a task's full muscle settings:

```bash
uv run train --config-name snu_humanoid/imitation/walk_musubi --cfg job --resolve
```
