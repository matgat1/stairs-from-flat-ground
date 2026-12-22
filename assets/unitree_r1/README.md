# Unitree R1 model

From Unitree's [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) (commit `9a8e131`,
`src/assets/robots/unitree_r1/xmls/`), Apache License 2.0 (`LICENSE` in this directory).

- `r1.xml`, `assets/*.stl`: Unitree's files, unchanged.
- `r1_22dof.xml`: `r1.xml` with the two `*_wrist_roll_joint` removed (the wrist_roll_link bodies are welded to the
  elbows, as in the reference motions). Nothing else is changed.

The actuator gains, effort limits and armature used in simulation are those of Unitree's `r1_constants.py`; see
`src/stairs_from_flat_ground/robots/r1/r1_cfg.py`.
