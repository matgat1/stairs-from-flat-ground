# Reference motions

The paper's reference motions are generated from [AMASS](https://amass.is.tue.mpg.de) recordings, whose license
(non-commercial research only) does not allow us to distribute them. This directory shows where motions go and the
format the code reads. We will release our own reference motions soon, and the code that generates them with
[DDR](https://arxiv.org/abs/2605.23762).

## Layout

The `stairs` preset reads `data/r1_motions/` (or `$STAIRS_DATA/r1_motions/`):

| Directory | Clips in the paper | Content |
|---|---|---|
| `flat/` | 59 | robot motions on flat ground (walks forward, backward, sideways, turns, more dynamic motions) |
| `stairs/` | 37 | the same kind of motions on a generated staircase, up and down |
| `obstacles/` | 25 | on a single step or a block |
| `stairs_back_side/` | 11 | stairs walked backwards or sideways |

Other directories can be given with `--motion-dir` and `--extra-motion-dirs`.

## Clip format

One CSV file per clip, no header, one row per frame at **30 fps**:

```
base_x, base_y, base_z, quat_x, quat_y, quat_z, quat_w, q_0, ..., q_21
```

- base position [m] and orientation (quaternion **xyzw**) of the pelvis in the clip frame (z up, ground at z = 0);
- the 22 joint angles [rad] in the order of `R1_JOINT_NAMES` (`src/stairs_from_flat_ground/robots/r1/r1_cfg.py`):
  left leg (hip pitch, roll, yaw, knee, ankle pitch, roll), right leg, waist (roll, yaw), left arm (shoulder pitch,
  roll, yaw, elbow), right arm. The wrists are welded.

Clips on flat ground are raised at load so that their feet touch the ground.

## Terrain of a clip

A clip `<dir>/<clip>.csv` is on terrain when `<dir>/terrain/<clip>.json` exists. It lists the boxes of its scene in the
clip frame:

```json
{
  "ground_z": 0.0,
  "boxes": [
    {"name": "step_1", "center": [0.74, 0.0, 0.037], "half_size": [0.20, 0.51, 0.037],
     "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "top": 0.073}
  ]
}
```

`quat_wxyz` is a rotation about z; `top` is the height of the top face. The clip is used as is (no ground correction):
its feet must stand on the boxes. During training, the clips on terrain are tracked on their own scene, laid out on the
border of the terrain grid.
