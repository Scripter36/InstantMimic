<div align="center">

<h1>InstantMimic</h1>

<p><strong>A High Performance System for Learning Physics-based Skills in Seconds</strong></p>

<p><a href="https://scripter36.github.io/">Ikjun Choi</a> ·
<a href="https://daebangstn.github.io/">Geonho Leem</a> ·
<a href="https://sites.google.com/view/jungdam">Jungdam Won</a><br>
<a href="https://imo.snu.ac.kr/">Intelligent Motion Lab</a>, Seoul National University</p>

<p>SIGGRAPH Asia 2026</p>

[![Project page](https://img.shields.io/badge/Project-Page-blue)](https://scripter36.github.io/projects/instantmimic/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.09821-b31b1b)](https://arxiv.org/abs/2609.09821)
[![Docs](https://img.shields.io/readthedocs/instantmimic?label=docs)](https://instantmimic.readthedocs.io/)
[![Checks](https://img.shields.io/github/actions/workflow/status/Scripter36/InstantMimic/checks.yml?branch=main&label=checks)](https://github.com/Scripter36/InstantMimic/actions/workflows/checks.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

</div>

[![Walk, run, spinkick, backflip and cartwheel policies](docs/assets/motion-preview.gif)](https://scripter36.github.io/projects/instantmimic/#motion-demo)

InstantMimic is an AI-native framework for learning physics-based character
skills. A humanoid learns to walk, run or backflip in about one to two seconds
of training on a single GPU, which is fast enough for a coding agent to run the
experiments itself, and the repository ships the agent skills to do so: set up
the environment, train, evaluate, profile, tune hyperparameters and port
environments from other frameworks. Simulation
([MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)), rollout
collection and PPO updates all stay on the GPU and run as CUDA graphs. The
[motion demonstrations](https://instantmimic.readthedocs.io/en/latest/reference/motion-demo/) page lists the configs
and timings behind the clips above.

> [!NOTE]
> Here for MUSUBI? The code (with PPO) and the configs for the paper's
> experiments are in this repository. See
> [Muscle simulation and control](https://instantmimic.readthedocs.io/en/latest/guides/muscle-control/)
> and the [project page](https://scripter36.github.io/projects/musubi/).

## What's included

| Task | Example config | Guide |
| --- | --- | --- |
| Motion imitation with a PD humanoid: walk, run, spinkick, backflip and cartwheel | `humanoid/imitation/walk_pd` | [First run](https://instantmimic.readthedocs.io/en/latest/getting-started/first-run/) |
| MUSUBI muscle control for the SNU humanoid, FreeMusco ostrich and Chimanoid, with its baselines, latent policies and point-goal and velocity commands | `snu_humanoid/imitation/walk_musubi` | [Muscle control](https://instantmimic.readthedocs.io/en/latest/guides/muscle-control/) |
| Latent policies trained on AMASS, and point-goal navigation on top of them | `humanoid/amass/imitation/phc_train_pd_vae` | [AMASS](https://instantmimic.readthedocs.io/en/latest/data/amass-retargeting/) |
| Hyperparameter searches planned by an LLM agent | `config/hpo/` | [HPO](https://instantmimic.readthedocs.io/en/latest/guides/hpo/) |
| Example port from another framework: BeyondMimic's Unitree G1 motion tracking | `unitree_g1/beyondmimic/side_kick` | [BeyondMimic](https://instantmimic.readthedocs.io/en/latest/guides/beyondmimic/) |

## Getting started

InstantMimic needs an NVIDIA GPU with driver 595.71.05 or newer (R595 or newer
on Windows), and [uv](https://docs.astral.sh/uv/getting-started/installation/),
which also installs Python 3.12 if it is missing. The default training path uses
Triton, whose official support starts at NVIDIA Ampere (compute capability 8.0).

If you use a coding agent, the quickest start is the
[InstantMimic skill](https://instantmimic.readthedocs.io/en/latest/guides/assistant-workflows/#start-without-a-checkout):
add it to your agent and tell it what to train. The agent sets up the
repository and runs the training for you.

To set it up yourself:

```bash
git clone https://github.com/Scripter36/InstantMimic.git
cd InstantMimic
uv sync --locked
```

Train the humanoid walk, then watch its best checkpoint in the viewer:

```bash
uv run train --config-name humanoid/imitation/walk_pd
uv run play --config-name humanoid/imitation/walk_pd \
  +play.checkpoint='logs/ppo/humanoid/imitation/walk_pd/YOUR_RUN/checkpoints/best_agent.pt'
```

On a machine without a display, [record a video](https://instantmimic.readthedocs.io/en/latest/guides/rendering/)
instead. The first run compiles its kernels before training starts, and later runs
reuse them. Any setting can be overridden on the command line, for example
`trainer.max_iterations=300`. The
[configuration reference](https://instantmimic.readthedocs.io/en/latest/reference/configuration/) describes them.

When you work in the checkout with Codex or Claude Code, install the
`instantmimic-workflows` plugin to get the [skills below](#coding-agent-skills);
[assistant workflows](https://instantmimic.readthedocs.io/en/latest/guides/assistant-workflows/#install-for-codex)
shows how.

## Coding agent skills

Making a task train fast usually takes a lot of code work, debugging and
measurement. InstantMimic includes skills that let a coding agent such as Codex
or Claude Code take on much of that work. They are in the
`instantmimic-workflows` plugin under `plugins/`. The main skills:

| Skill | What the agent does |
| --- | --- |
| `instantmimic` | Starts from a goal in your own project: clones and installs InstantMimic, then trains, evaluates or renders. |
| `migrate-external-env` | Ports an environment from Isaac Lab, mjlab or another framework: freezes the behavior to match, implements it, checks parity with the source, then moves the task onto the fused GPU path. |
| `review-external-env-migration` | Reviews a finished port from its evidence alone, in a fresh context. |
| `optimize-runtime` | Speeds up a workload by repeatedly profiling, changing and validating it. |
| `tune-hyperparameters` | Plans and runs a hyperparameter search over training settings. |
| `train`, `smoke-run`, `play-best`, `experiment-report` | Builds training commands, checks wiring, evaluates checkpoints and compares runs fairly. |

[Assistant workflows](https://instantmimic.readthedocs.io/en/latest/guides/assistant-workflows/)
lists every skill and how to install them.

### Example: porting BeyondMimic

A coding agent ported the Unitree G1 motion-tracking task of
[BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) from
[mjlab](https://github.com/mujocolab/mjlab) under our review, and we turned that
workflow into the `migrate-external-env` skill. The port tracks nearly as
well as mjlab and trains about 2.2× faster. A `tune-hyperparameters` search
then found settings
([`side_kick_hpo`](https://instantmimic.readthedocs.io/en/latest/guides/beyondmimic/#tune-the-training-settings-with-hpo))
that cut the training time by another 2.2×. The tuned port reaches mjlab's
final tracking error 4.8× sooner than mjlab:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/beyondmimic-time-to-mjlab-dark.svg">
  <img src="docs/assets/beyondmimic-time-to-mjlab-light.svg" width="680" alt="MPKPE against active training time: mjlab reaches its final tracking error, 107 mm, after 37 min 33 s; the InstantMimic port with mjlab's PPO settings after 17 min 18 s; the port with HPO-tuned settings after 7 min 48 s.">
</picture>

Mean of two seeds. After full training (6,000 iterations, three seeds), the
tuned settings also raise success from 0.968 to 0.984. The
[BeyondMimic guide](https://instantmimic.readthedocs.io/en/latest/guides/beyondmimic/#how-this-port-was-made)
has the full measurements.

## Documentation

The [documentation](https://instantmimic.readthedocs.io/) covers
installation, experiment logging, training and playback, video rendering, the
configuration reference and the simulation runtime. To browse it locally:

```bash
uv run --group docs mkdocs serve
```

## Citation

If you use InstantMimic in your research, please cite:

```bibtex
@inproceedings{10.1145/3829340.3842170,
  author = {Choi, Ikjun and Leem, Geonho and Won, Jungdam},
  title = {InstantMimic: A High Performance System for Learning Physics-based Skills in Seconds},
  year = {2026},
  isbn = {9798400728426},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3829340.3842170},
  doi = {10.1145/3829340.3842170},
  booktitle = {Proceedings of the SIGGRAPH Asia 2026 Conference Papers},
  numpages = {9},
  location = {Kuala Lumpur, Malaysia},
  series = {SA Conference Papers '26}
}
```

If you use MUSUBI or the muscle-actuated control, please also cite:

```bibtex
@inproceedings{10.1145/3829340.3842169,
  author = {Choi, Ikjun and Park, Jungnam and Won, Jungdam},
  title = {MUSUBI: Musculoskeletal Control Using Torque-Space Exploration with Built-In Muscle Dynamics},
  year = {2026},
  isbn = {9798400728426},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3829340.3842169},
  doi = {10.1145/3829340.3842169},
  booktitle = {Proceedings of the SIGGRAPH Asia 2026 Conference Papers},
  articleno = {51},
  numpages = {10},
  location = {Kuala Lumpur, Malaysia},
  series = {SA Conference Papers '26}
}
```

## License

Code is licensed under [Apache-2.0](LICENSE). Models and motions keep their own
terms, listed in the [data inventory](data/README.md) and
[third-party notices](THIRD_PARTY_NOTICES.md).

## Acknowledgments

InstantMimic builds on [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
and adapts parts of the [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
direct-workflow environment. The humanoid clips come from
[MimicKit](https://github.com/xbpeng/MimicKit), the ostrich and Chimanoid models
from [FreeMusco](https://github.com/palkan21/FreeMusco), and the G1 tracking task
follows [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) and
its [mjlab](https://github.com/mujocolab/mjlab) implementation.
