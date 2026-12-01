# Muscle simulation and control

Muscle-driven characters, MUSUBI, and the baselines from the MUSUBI paper.

## Models and motions

| Family | Models | Motions |
| --- | --- | --- |
| SNU humanoid | Full-body musculoskeletal humanoid, with hand and self-collision variants | Walk, run and backflip clips captured by our group |
| FreeMusco | Ostrich and Chimanoid, with variants that split each muscle into two or four actuators | Reference motion arrays from FreeMusco |

## MUSUBI

MUSUBI ([paper](https://doi.org/10.1145/3829340.3842169),
[project page](https://scripter36.github.io/projects/musubi/)) adds PPO's
exploration noise to joint torques instead of muscle activations.

<div class="im-musubi">
--8<-- "docs/assets/musubi/activation-space-exploration.svg"
</div>

*The usual setup (Activation-Driven in the paper). Noise goes on every
activation. With many muscles, the noise on opposing muscles cancels out and
the joints barely move.*

<div class="im-musubi">
--8<-- "docs/assets/musubi/torque-space-exploration.svg"
</div>

*MUSUBI. The muscle dynamics, $\tau_\mu = J^c(q, \dot q)\,A + F^p(q)$, run
inside the policy as a differentiable layer. Noise goes on the resulting
torque, and the gradient reaches the activations through $J^c$.*

Without noise, the torque is exactly what the muscles produce from the
activations, so a trained policy moves the character with its muscles alone.

One training step:

1. The actor outputs one value per muscle. `env.action.activation.function`
   turns it into an activation (`clamp` clips it to $[0, 1]$).
2. The muscle layer computes the joint torque of these activations, including
   passive forces if `env.muscle.passive_force.actor` is set. Divided by the
   action scale, this is the action mean.
3. PPO samples around the mean. The sample minus the mean is the exploration
   torque.
4. The first physics substep applies the sampled torque. Later substeps
   recompute the muscle torque in the new pose and add the same exploration
   torque. With `env.action.bounds.env_clip`, every substep recomputes the
   torque and clips it to what the muscles can produce in that pose.

Playback uses the mean action (`play.action.mode: mean`), so there is no noise.

### Train and play

```bash
uv run train --config-name snu_humanoid/imitation/walk_musubi
uv run play --config-name snu_humanoid/imitation/walk_musubi \
  +play.checkpoint='logs/ppo/snu_humanoid/imitation/walk_musubi/YOUR_RUN/checkpoints/best_agent.pt'
```

| Task | Configs |
| --- | --- |
| SNU humanoid motion imitation | `snu_humanoid/imitation/{walk,run,backflip}_musubi` |
| SNU humanoid running (no reference motion) | `snu_humanoid/run/musubi` |
| FreeMusco running | `freemusco/run/{ostrich,chimanoid}/musubi` |
| FreeMusco motion imitation | `freemusco/imitation/{ostrich,chimanoid}/single/musubi`, and multi-clip ostrich `freemusco/imitation/ostrich/multi/{numbered,floor_loop,floor_balanced_ratio441}/musubi` |
| More muscles per model (each muscle split into two or four) | `freemusco/experiments/split_geometry/run/{ostrich,chimanoid}/musubi_split{2,4}`, `freemusco/experiments/split_geometry/imitation/ostrich/single/musubi_split{2,4}` |

Checkpoints save the adapted action scale, so playback and resume pick it up.

### Settings

Allowed values are in the
[configuration reference](../reference/configuration/actions-and-muscles.md#musubi).

| Key | Meaning |
| --- | --- |
| `env.action.type` | `musubi` |
| `env.action.scale` | Torque per unit of policy action, per joint coordinate. `auto` derives the starting scale from the torque range the muscles can produce in the rest pose |
| `env.action.adaptive_scale.enabled` | Update the scale during training from the torque ranges of recent states |
| `env.action.adaptive_scale.percentile`, `margin` | The new target scale of each coordinate is `margin` times this percentile of its half torque range over the sampled states |
| `env.action.adaptive_scale.ema_alpha` | Weight of the new target in an exponential moving average of the log scale |
| `env.action.adaptive_scale.update_ratio` | `[min, max]` factor by which the scale may change in one update |
| `env.action.adaptive_scale.sample_count`, `batch_size` | Rollout states sampled per update, and how many are evaluated at once |
| `env.action.adaptive_scale.warmup_updates`, `update_interval` | PPO updates to wait before the first scale update, and updates between scale updates |
| `env.action.adaptive_scale.min_scale` | Lower limit of the scale |
| `env.action.bounds.env_clip` | Clip the applied torque to the range the muscles can produce in the current pose |
| `env.action.bounds.actor_clip` | Clip the sampled action to the range the muscles can produce in the pose the actor sees. With `state_dependent_scale` the range only normalizes the mean and the sample is not clipped |
| `env.action.bounds.chunk_size` | Joint coordinates processed together when computing torque ranges. Affects memory and speed only |
| `env.action.activation.function` | Maps the actor output to activations: `clamp` to $[0, 1]$, `sigmoid`, or `identity` |
| `env.action.activation.clamp_in_env` | Clamp the activations the environment applies, and those the actor projects into its torque mean, to $[0, 1]$. Only changes the result with `identity` |
| `env.muscle.passive_force.actor` | Include passive muscle forces in the actor's torques |
| `env.muscle.passive_force.env` | Let the environment apply passive muscle forces separately. MUSUBI configs set it to `false`, because the actor's torques already include them |
| `agent.activation_bounds` | Boundary loss on actor outputs outside $[0, 1]$, before `activation.function`: `weight` and `tolerance_bounds` |
| `agent.activation_regularization` | Penalty `weight * mean((a - target)^2)` on the activations $a$ |

Most configs use `clamp`, the boundary loss and adaptive scaling, without
torque clipping. `snu_humanoid/run/musubi` has no boundary loss. The Chimanoid
single-clip imitation, the ostrich multi-clip and latent configs, and the
ostrich `e2e` configs keep a fixed scale. The policy's standard deviation is in
units of the action scale, so `models.actor.distribution.initial_log_std` is
relative to it.

## Latent policies and downstream tasks

A MUSUBI policy can also be trained as a latent (VAE) policy and reused for
point-goal and velocity commands. As with the
[AMASS latent policies](../data/amass-retargeting.md), an encoder and a prior
train together with the actor (the decoder) under `agent.latent_prior`.

| Step | SNU humanoid | FreeMusco ostrich |
| --- | --- | --- |
| Train the latent policy | `snu_humanoid/lafan/lafan_full_musubi_vae` | `freemusco/imitation/ostrich/multi/{numbered,floor_loop,floor_balanced_ratio441}/musubi_vae` |
| Point-goal command | `snu_humanoid/command/goal` | `freemusco/command/ostrich/goal/frozen_latent`, `freemusco/command/ostrich/goal/e2e` |
| Velocity command | `snu_humanoid/command/velocity` | `freemusco/command/ostrich/velocity/frozen_latent`, `freemusco/command/ostrich/velocity/e2e` |

The SNU latent policy needs LAFAN1 clips in
`data/snu_humanoid/motions/lafan/*.bvh`, which you prepare yourself
([LAFAN configs](#lafan-configs)). The ostrich uses the bundled FreeMusco
motions.

```bash
uv run train --config-name snu_humanoid/lafan/lafan_full_musubi_vae
```

`goal` walks to a target point; `velocity` follows a commanded speed and
heading. The frozen configs (SNU `command/*`, ostrich `frozen_latent`) keep the
latent policy fixed and train a new policy that picks its latent. Pass the
latent policy's checkpoint as `env.low_level_checkpoint`:

```bash
uv run train --config-name snu_humanoid/command/goal \
  env.low_level_checkpoint=/absolute/path/to/run/checkpoints/best_agent.pt
uv run train --config-name freemusco/command/ostrich/velocity/frozen_latent \
  env.low_level_checkpoint=/absolute/path/to/run/checkpoints/best_agent.pt
```

Keep the checkpoint next to its `run_bundle/`: the task reads the latent
policy's config from there. The new policy's action, scaled by
`env.low_level_residual_scale`, is added to the prior mean. The frozen decoder
turns the latent into activations (`function: identity`, `clamp_in_env: true`,
with passive forces), so exploration happens only in latent space.

The ostrich `e2e` configs fine-tune the whole policy instead: a new latent
command is added to the prior, and the prior and decoder train with it. They
start from the latent policy (`trainer.initialization.type: policy_init`):

```bash
uv run train --config-name freemusco/command/ostrich/goal/e2e \
  trainer.initialization.checkpoint=/absolute/path/to/run/checkpoints/best_agent.pt
```

Only the ostrich has `e2e` configs.

## Paper experiments

Configs for each experiment, under the method names used in the paper's
figures. The code has changed since the paper, so your numbers won't match it
exactly.

### Motion tracking

Sections 5.2 and 5.6, Figs. 3 and 4. Configs are under
`snu_humanoid/imitation/`.

| Method | Walk | Run | Backflip |
| --- | --- | --- | --- |
| Ours (MUSUBI) | `walk_musubi` | `run_musubi` | `backflip_musubi` |
| Activation-Driven (One-Level) | `walk_activation` | `run_activation` | `backflip_activation` |
| Activation-Driven (Two-Level) | `mass/walk_mass_torque` | `mass/run_mass_torque` | `mass/backflip_mass_torque` |
| Torque-Driven (Unconstrained) | `torque/walk_unconstrained_torque` | `torque/run_unconstrained_torque` | `torque/backflip_unconstrained_torque` |
| Torque-Driven (Clipped) | `torque/walk_clipped_torque` | `torque/run_clipped_torque` | `torque/backflip_clipped_torque` |

The baselines are described under [MASS baseline](#mass-baseline) and
[Direct-control baselines](#direct-control-baselines).

### Other characters

Section 5.3, Fig. 6.

| Task | Config |
| --- | --- |
| Ostrich run | `freemusco/run/ostrich/musubi` |
| Ostrich motion tracking | `freemusco/imitation/ostrich/single/musubi` |
| Chimanoid run | `freemusco/run/chimanoid/musubi` |

### Reusable policy and downstream tasks

Section 5.4, Fig. 7. See [Latent policies and downstream tasks](#latent-policies-and-downstream-tasks).

### Number of muscles

Section 5.6, Fig. 5. The 2× and 4× models split each muscle into two or four
with the same total strength (120, 240 and 480 muscles for the ostrich).
Configs are under `freemusco/`.

| Task | Ours | Activation-Driven |
| --- | --- | --- |
| Ostrich run | `run/ostrich/musubi` | `run/ostrich/activation` |
| Ostrich motion tracking | `imitation/ostrich/single/musubi` | `imitation/ostrich/single/activation` |
| Chimanoid run | `run/chimanoid/musubi` | `run/chimanoid/activation` |

For 2× and 4×, put the path under `experiments/split_geometry/` and add
`_split2` or `_split4`, e.g.
`freemusco/experiments/split_geometry/run/ostrich/musubi_split4`.

### Ablation: action-clipping method

Section 5.7, Fig. 9, backflip. Configs are under `snu_humanoid/imitation/`.

| Method | Activation function | Boundary loss | Config | Iterations |
| --- | --- | --- | --- | --- |
| Ours | `clamp` | yes | `backflip_musubi` | 2,000 |
| Clamp w/o Bound Loss | `clamp` | no | `ablation/backflip_musubi_nobound` | 4,000 |
| Sigmoid | `sigmoid` | no | `ablation/backflip_musubi_sigmoid` | 4,000 |
| Activation-Driven (One-Level) | | | `backflip_activation` | 6,000 |

To run all three MUSUBI variants for 4,000 iterations:

```bash
uv run train --config-name snu_humanoid/imitation/backflip_musubi trainer.max_iterations=4000
uv run train --config-name snu_humanoid/imitation/ablation/backflip_musubi_nobound
uv run train --config-name snu_humanoid/imitation/ablation/backflip_musubi_sigmoid
```

### Ablation: adaptive torque scale

Section 5.7, Fig. 8, Chimanoid run.

| Method | Config |
| --- | --- |
| Ours (adaptive torque scale) | `freemusco/run/chimanoid/musubi` |
| w/o Adaptive Torque Scale (keeps the starting scale) | `freemusco/experiments/ablation/run/chimanoid/musubi_no_adaptive_scale` |
| Activation-Driven | `freemusco/run/chimanoid/activation` |

## MASS baseline

MASS ([Lee et al. 2019, *Scalable Muscle-actuated Human Simulation and Control*](https://doi.org/10.1145/3306346.3322972))
splits control between a policy and a muscle coordinator network, MuscleNN. The
policy produces a joint-torque target; MuscleNN converts it into muscle
activations, and the resulting muscle forces drive the body. PPO trains the
policy. MuscleNN is trained in the same loop to make the torque produced by its
activations match the target, with a regularization term on the activations.

| Configs | Policy output | MuscleNN target |
| --- | --- | --- |
| `snu_humanoid/imitation/mass/{walk,run,backflip}_mass` | Residual added to the reference pose | StablePD torque toward that pose, with gains from `humanoid_pd.xml` |
| `snu_humanoid/imitation/mass/{walk,run,backflip}_mass_torque` | Joint torque | The policy's torque |
| `freemusco/imitation/ostrich/single/mass` | Joint torque | The policy's torque |

```bash
uv run train --config-name snu_humanoid/imitation/mass/walk_mass
uv run train --config-name snu_humanoid/imitation/mass/walk_mass_torque
```

The SNU configs use `data/snu_humanoid/mjcf/humanoid.xml` with its body and
muscle includes and the bundled `walk.bvh`, `run.bvh` and `backflip.bvh`
motions. MuscleNN's network size, optimizer, batch size, epochs and loss weights
are set under `env.action.muscle_nn`.

### Monitor and replay

Training logs `Loss / MuscleNN target loss` and
`Loss / MuscleNN regularization loss` alongside the policy reward and
tracking metrics. Checkpoints store MuscleNN with the policy, so playback and
resume restore both:

```bash
uv run play --config-name snu_humanoid/imitation/mass/walk_mass \
  +play.checkpoint='logs/YOUR_RUN/checkpoints/best_agent.pt' \
  play.video.enabled=false play.steps=300
```

See [simulation details](#simulation-details) for how the muscle forces are
applied.

## Direct-control baselines

The paper's baselines are ordinary configs. The first column gives the names
used in the paper's figures.

| Baseline | SNU humanoid | FreeMusco |
| --- | --- | --- |
| Activation-Driven (One-Level) | `snu_humanoid/imitation/{walk,run,backflip}_activation` | `freemusco/run/{ostrich,chimanoid}/activation`, `freemusco/imitation/{ostrich,chimanoid}/single/activation`, split-geometry `activation_split{2,4}` |
| Torque-Driven (Unconstrained) | `snu_humanoid/imitation/torque/{walk,run,backflip}_unconstrained_torque` | |
| Torque-Driven (Clipped) | `snu_humanoid/imitation/torque/{walk,run,backflip}_clipped_torque` | |
| Activation-Driven (Two-Level), MASS with torque targets | `snu_humanoid/imitation/mass/{walk,run,backflip}_mass_torque` | `freemusco/imitation/ostrich/single/mass` |

```bash
uv run train --config-name snu_humanoid/imitation/walk_activation
uv run train --config-name freemusco/run/ostrich/activation
uv run train --config-name snu_humanoid/imitation/torque/walk_clipped_torque
```

- **Activation-Driven (One-Level)** (`env.action.type=activation`): the policy outputs one
  excitation per muscle, clamped to $[0, 1]$, and the muscles apply the
  resulting active and passive forces. `agent.activation_regularization` adds
  `weight * mean((mu - target)^2)` on the policy mean `mu` to the PPO loss
  (logged as `Loss / Policy auxiliary loss`); the activation presets use weight
  0.1 and target 0.
- **Torque-Driven (Unconstrained)**: the policy outputs joint torques directly, without
  muscle limits or passive muscle forces. The muscles are used only to scale the
  action range at startup.
- **Torque-Driven (Clipped)**: joint torques are clipped to the range the muscles
  can produce in the current pose, and passive muscle forces are added.

These configs run on the released code. The paper's results came from an
earlier version whose rewards, termination and network details differ in
places, so expect the same setup rather than identical numbers.

## Simulation details

Each muscle follows a path of waypoints attached to bodies, optionally wrapping
around fixed spheres and cylinders (the Ostrich model uses these). Forces,
muscle observations and rendered tendons all use the path at the current pose.
FreeMusco configs can also use MuJoCo's native actuators for comparison.

MASS pose control turns off MuJoCo's own actuators and applies its StablePD
torque as an external force; joint damping is still integrated implicitly (see
[differences from stock MuJoCo Warp](../reference/simulation.md#differences-from-stock-mujoco-warp)).
With `muscle.force_velocity.implicit=true`, the muscles' force-velocity damping
is integrated implicitly as well, within the sparsity of the mass matrix; the
number of terms that do not fit is printed at startup.

## LAFAN configs

The SNU configs under `snu_humanoid/lafan/` use LAFAN1 clips retargeted to the
SNU humanoid. LAFAN1 is not redistributed here, so these configs need locally
prepared files; `data/runtime-assets.json` lists the expected paths. The latent
policy `lafan_full_musubi_vae` reads every `.bvh` file in
`data/snu_humanoid/motions/lafan/`, which `data/runtime-assets.json` declares as
`data/snu_humanoid/motions/lafan/*.bvh`. LAFAN1 is distributed by Ubisoft La
Forge under CC BY-NC-ND 4.0. This repository does not include a retargeting
tool for the SNU skeleton. Obtain LAFAN1 under its terms, retarget the clips to
the SNU humanoid skeleton yourself and place the BVH files in that directory.
