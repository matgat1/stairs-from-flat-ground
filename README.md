# From Flat-Ground Recordings to Stair Climbing

Code of the paper **From Flat-Ground Recordings to Stair Climbing: Fast Humanoid Training through a World Model**
(Mathias Gatineau\*, Constant Roux\*, Philippe Souères, Nicolas Mansard, Olivier Stasse; LAAS-CNRS, ANITI).

[Project page](https://gepetto.github.io/robot-motion/stairs-from-flat-ground/) ·
Paper (arXiv, coming soon)

<p align="center">
  <img src="docs/media/sim_r1.gif" width="49%" alt="The Unitree R1 climbing up and down four 15 cm steps in simulation">
  <img src="docs/media/real_r1.gif" width="49%" alt="The real Unitree R1 climbing up and down four 15 cm steps">
</p>

<p align="center"><sub>Left: simulation, policy trained with Unitree's public R1 model (this repository). Right: real
robot, policy trained with our own actuator model of the R1 (see <a href="#robot-model">Robot model</a>).</sub></p>

A Unitree R1 learns to climb stairs from velocity commands and a height scan. Its motions on stairs are generated from
flat-ground human recordings: a terrain is drawn under the footsteps and the clip is retargeted to the robot on this
terrain. The policy is trained by backpropagation through a learned world model (SuperMimic): a tracking encoder and a
decoder learn to track the motions, and a velocity encoder learns to use this decoder on the terrains. The training
takes about 30 minutes on one consumer GPU.

This repository holds the **training of the policy** (world model, tracking and velocity tasks, terrain curriculum,
height scan), its evaluation on stairs and its export to ONNX. The generation of the motions on terrain (Section III of
the paper) will be released soon with [DDR](https://arxiv.org/abs/2605.23762), and the reference motions are not
distributed (see [Data](#data)).

## Method

- **Motions on terrain.** Each flat-ground clip of AMASS gives several robot motions: on flat ground, on stairs, on a
  step or a block drawn under its footsteps, retargeted with
  [Direct Dynamic Retargeting (DDR)](https://arxiv.org/abs/2605.23762) in a simulator that contains the terrain. The
  paper uses 132 clips, 14 minutes of motion.
- **Training through a world model.** Half of the simulated worlds track the clips (each clip on its own terrain), the
  other half follow random velocity commands on a grid of terrains. A world model, conditioned on an exact height scan,
  is fitted to the simulator; the policy and the critics are trained on its imagined rollouts. The decoder is trained by
  the tracking task only; the velocity encoder reads the command, the proprioceptive history and a noisy height scan,
  and is aligned with the tracking latent of the clips.
- **Terrain curriculum.** Stairs up and down, open and narrow, 2 to 22 cm, and obstacles (crate, random blocks, bar,
  gap), in 10 levels: a world moves up a level when it crosses its terrain and down when it falls.

## Installation

Linux, an NVIDIA GPU (the paper's runs: one RTX 4090, 24 GB) and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/matgat1/stairs-from-flat-ground.git
cd stairs-from-flat-ground
uv sync
uv run pytest tests        # ~1 min, synthetic clips, no data needed
```

The versions are pinned in `pyproject.toml` (torch 2.9.0 cu128, mjlab 1.6.0, MuJoCo / MuJoCo Warp 3.11.0, Warp
1.16.0).

## Data

The reference motions of the paper (132 robot clips, on flat ground and on terrain) are generated from
[AMASS](https://amass.is.tue.mpg.de) recordings, whose license (non-commercial research only) does not allow us to
distribute them. [`data/README.md`](data/README.md) gives the layout and the CSV / JSON format the training reads, so
you can train on your own motions (flat-ground clips alone work, but the policy then does not climb high steps: in the
paper, the success on 16 cm steps falls from 99 % to 1 % without the motions on terrain).

We will release our own reference motions soon, and the code that generates the motions on terrain from flat-ground
recordings with [DDR](https://arxiv.org/abs/2605.23762) (Roux et al., 2026).

## Usage

```bash
# Train the paper's method (7000 iterations, ~30 min on an RTX 4090); runs go to logs/<date>_<name>/
uv run python scripts/train.py stairs --seed 0
uv run python scripts/train.py stairs --help                 # every option, with its default and meaning
uv run python scripts/train.py --base-config logs/<run>/config.yaml --name <name> [--field value ...]

# Success on closed stairs of 16 to 22 cm at 0.5 m/s (the paper's measure)
uv run python scripts/evaluate_stairs.py --run-dir logs/<run> --repeats 128 --command 0.5 0 0 \
    --terrain.stair-styles closed --terrain.step-height-range 0.16 0.22 --terrain.num-levels 4

# Videos
uv run python scripts/render_stairs.py --run-dir logs/<run> --out stairs.mp4
uv run python scripts/evaluate.py --run-dir logs/<run> --checkpoint logs/<run>/ckpt_007000.pt --record traj.npz
uv run python scripts/render_mosaic.py traj.npz tracking.mp4  # the tracking of the clips, reference as a ghost

# Export the velocity policy: policy.onnx + env.yaml (observation terms, height scan, joints, gains)
uv run --with onnxruntime python scripts/export_policy.py logs/<run>/ckpt_007000.pt --out logs/<run>/deploy
```

`scripts/evaluate_stairs.py` prints, for each terrain type (flat, up, down) and step height, the share of the worlds
that crossed the staircase, fell, the distance walked and the foot strikes on the risers.

On the real robot, the height scan is computed from the pose of the robot (motion capture) and a height map of the
scene, with the same grid as in training (described in the exported `env.yaml`).

## Robot model

The simulation uses **Unitree's public R1 model** ([`assets/unitree_r1`](assets/unitree_r1/README.md), from
unitree_rl_mjlab): its masses, inertias, joint ranges and collision geometry, and its actuator gains, effort limits and
armature. The two wrist joints are welded (22 DoF), as in the motions.

**The results of the paper, in simulation and on the real robot (including the real-robot video above), were obtained
with other robot parameters**: the same kinematics, masses and inertias, but our own actuator model of the R1 (PD
gains, armature, joint friction) and collision geometry. These parameters are not distributed in this repository;
(available on request).
The simulation video above and the table below come from one training of the `stairs` preset with this code and the
public model (seed 0, 7000 iterations, 28 min on an RTX 4090), evaluated on closed stairs at 0.5 m/s (128 worlds per
cell, `scripts/evaluate_stairs.py`):

| Step height | 16 cm | 18 cm | 20 cm | 22 cm |
|---|---|---|---|---|
| Stairs up, success | 100 % | 98 % | 35 % | 1 % |
| Stairs down, success | 100 % | 99 % | 100 % | 98 % |

With the paper's actuator model, the same recipe climbs higher steps (20 cm: 84 to 91 % over five seeds).

## Code layout

| Package | Contents |
|---|---|
| `core/` | robot state, rotations, differentiable forward kinematics, sim context (domain randomization), height map |
| `robots/` | the R1 configuration (joints, actuators, collisions, randomization ranges, clip loader) |
| `motion/` | motion library (clips resampled to 50 Hz, reference bodies, reset bins), terrain of a clip |
| `tasks/` | tracking and velocity tasks (observation, reward, termination, critic input), height scan |
| `sim/` | simulator (mjlab / MuJoCo Warp), domain randomization, terrains and their curriculum, environments |
| `models/` | world model, policy (tracking and velocity encoders, shared decoder), critic |
| `algo/` | replay buffer, world-model and policy trainers, imagination, mirror augmentation, reset curriculum, evaluation probe, training loop |
| `eval/`, `export/` | tracking and stair evaluation, rendering helpers, ONNX export |
| `config.py` | run configuration and presets (`stairs`: the paper's method; `flat`: velocity on flat ground) |

## Acknowledgments and licenses

The training code is derived from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Fuyi Chen), a fast
implementation of SuperMimic (Liao et al., CoRL 2026), itself built on InstantTrack and supermimic_vibed. The
simulation runs on [mjlab](https://github.com/mujocolab/mjlab), [MuJoCo](https://mujoco.org) and
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

The reference motions are derived from AMASS (Mahmood et al., ICCV 2019), non-commercial research use only. The code
is released under the MIT License ([`LICENSE`](LICENSE)). The R1 model in `assets/unitree_r1` is Unitree's,
under the Apache License 2.0. Upstream notices: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{gatineau2026stairs,
  author  = {Gatineau, Mathias and Roux, Constant and Sou{\`e}res, Philippe and Mansard, Nicolas and Stasse, Olivier},
  title   = {From Flat-Ground Recordings to Stair Climbing: Fast Humanoid Training through a World Model},
  journal = {arXiv preprint},
  year    = {2026}
}
```
