"""Batched MuJoCo-Warp simulation of the robot (mjlab), without any notion of task or episode.

Every write is a fixed-size masked update of all worlds (no host-side world ids, no host synchronization), so the
whole simulation step can be captured in a CUDA graph (``Simulator.graph_capture``).
"""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass

import mujoco
import mujoco_warp
import torch
import warp
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.sim.sim_data import TorchArray
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from stairs_from_flat_ground.core.rotations import mat_to_quat, matvec3, quat_to_mat
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.motion.library import CONTROL_DT
from stairs_from_flat_ground.robots.base import RobotCfg

FOOT_CONTACT_SENSOR = "feet_terrain_contact"
PHYSICS_SUBSTEPS = 4
"""Physics steps per control step."""
PHYSICS_DT = CONTROL_DT / PHYSICS_SUBSTEPS
"""Physics time step [s] (5 ms)."""


def simulation_cfg(robot: RobotCfg) -> SimulationCfg:
    return SimulationCfg(
        njmax=robot.max_constraints,
        nconmax=robot.max_contacts,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="pyramidal",
            solver="newton",
            iterations=100,
            ls_iterations=50,
            tolerance=1e-6,
            ccd_iterations=35,
        ),
    )


@contextlib.contextmanager
def _convex_contact_capacity(max_convex_contacts: int | None):
    """While mjlab builds the simulation: mujoco_warp.put_data with nccdmax (mjlab only passes nconmax / njmax)."""
    if max_convex_contacts is None:
        yield
        return
    put_data = mujoco_warp.put_data
    mujoco_warp.put_data = functools.partial(put_data, nccdmax=max_convex_contacts)
    try:
        yield
    finally:
        mujoco_warp.put_data = put_data


@dataclass(frozen=True)
class ExtraBox:
    """A static box of the terrain, world frame."""

    center: tuple[float, float, float]
    half_size: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]


def _add_terrain_boxes(spec: mujoco.MjSpec, boxes: tuple[ExtraBox, ...]):
    """Add ``boxes`` to mjlab's terrain body, with the contact settings of its first geom."""
    body = spec.body("terrain")
    template = body.geoms[0]
    for index, box in enumerate(boxes):
        body.add_geom(
            name=f"clip_terrain_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=box.half_size,
            pos=box.center,
            quat=box.quat_wxyz,
            friction=template.friction,
            contype=template.contype,
            conaffinity=template.conaffinity,
            condim=template.condim,
            priority=template.priority,
            solref=template.solref,
            solimp=template.solimp,
            margin=template.margin,
            rgba=(0.55, 0.45, 0.35, 1.0),
        )


class Simulator:
    def __init__(
        self,
        robot: RobotCfg,
        num_envs: int,
        device: str,
        terrain: TerrainEntityCfg | None = None,
        stumble_ratio: float | None = None,
        extra_terrain_boxes: tuple[ExtraBox, ...] = (),
    ):
        """``terrain``: None = an infinite ground plane with every world at the origin (``env_origins`` 0).
        ``extra_terrain_boxes``: static boxes added to the terrain body (the scenes of the clips on terrain), with the
        contact settings of the terrain's first geom.
        ``stumble_ratio``: measure the foot stumbles (``foot_stumble``) with a foot / terrain contact sensor; None:
        off."""
        self.num_envs = num_envs
        self.device = device
        sensors = ()
        if stumble_ratio is not None:
            feet = "^(" + "|".join(robot.feet) + ")$"
            sensors = (
                ContactSensorCfg(
                    name=FOOT_CONTACT_SENSOR,
                    primary=ContactMatch(mode="subtree", pattern=feet, entity="robot"),
                    secondary=ContactMatch(mode="body", pattern="terrain"),
                    fields=("found", "force"),
                    reduce="netforce",
                    num_slots=1,
                ),
            )
        scene_cfg = SceneCfg(
            num_envs=num_envs,
            env_spacing=0.0,
            terrain=terrain if terrain is not None else TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": robot.entity_cfg()},
            sensors=sensors,
            spec_fn=functools.partial(_add_terrain_boxes, boxes=extra_terrain_boxes) if extra_terrain_boxes else None,
        )
        self.scene = Scene(scene_cfg, device=device)
        with _convex_contact_capacity(robot.max_convex_contacts):
            self.sim = Simulation(
                num_envs=num_envs, cfg=simulation_cfg(robot), model=self.scene.compile(), device=device
            )
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.robot = self.scene["robot"]
        assert tuple(self.robot.joint_names) == robot.joint_names, self.robot.joint_names

        indexing = self.robot.indexing
        self.base_qpos_address = indexing.free_joint_q_adr
        """qpos entries of the free joint: position (3), quaternion wxyz (4)."""
        self.base_qvel_address = indexing.free_joint_v_adr
        """qvel entries of the free joint: world linear velocity (3), angular velocity in the base frame (3)."""
        self.joint_qpos_address = indexing.joint_q_adr
        self.joint_dof_address = indexing.joint_v_adr
        self.actuator_of_joint = torch.zeros(robot.num_joints, dtype=torch.long, device=device)
        """(num_joints,) global actuator (ctrl) index of each joint, in the robot's joint order."""
        for actuator in self.robot.actuators:
            for joint, ctrl in zip(actuator.target_ids.tolist(), actuator.global_ctrl_ids.tolist(), strict=True):
                self.actuator_of_joint[joint] = ctrl
        self.default_joint_pos = self.robot.data.default_joint_pos[0].clone()
        """(num_joints,) nominal pose [rad]."""
        self.stumble_ratio = stumble_ratio
        self.foot_stumble = None
        """(num_envs, num_feet) largest stumble force of each foot over the last control step, in robot weights:
        relu(|F_xy| - stumble_ratio |F_z|) / (m g) of the foot's net contact force with the terrain. A horizontal force
        above stumble_ratio x the vertical one (> the friction coefficient) needs a contact on a vertical face: a foot
        running into a riser. None without ``stumble_ratio``."""
        if stumble_ratio is not None:
            self.foot_contact_sensor = self.scene[FOOT_CONTACT_SENSOR]
            self.foot_stumble = torch.zeros(num_envs, len(robot.feet), device=device)
            model = self.sim.mj_model
            robot_bodies = [i for i in range(model.nbody) if model.body(i).name.startswith("robot/")]
            self.robot_weight = float(model.body_mass[robot_bodies].sum()) * 9.81

    # ------------------------------------------------------------------ model fields
    def expand_model_fields(self, fields: set[str]):
        """Give every world its own copy of these MuJoCo model fields (for randomization). Call once."""
        self.sim.expand_model_fields(tuple(sorted(fields)))

    # ------------------------------------------------------------------ state
    def read_state(self) -> State:
        """Current state of every world (qpos / qvel are current after a step)."""
        base_qpos = self.sim.data.qpos[:, self.base_qpos_address]
        base_qvel = self.sim.data.qvel[:, self.base_qvel_address]
        base_rot = quat_to_mat(base_qpos[:, 3:7])
        return State(
            base_pos=base_qpos[:, :3] - self.scene.env_origins,
            base_rot=base_rot,
            base_lin_vel=base_qvel[:, :3].clone(),
            # The free joint stores the angular velocity in the base frame: rotate it to the world frame
            base_ang_vel=matvec3(base_rot, base_qvel[:, 3:6]),
            joint_pos=self.robot.data.joint_pos.clone(),
            joint_vel=self.robot.data.joint_vel.clone(),
        )

    def reset_worlds(self, mask: torch.Tensor, state: State):
        """Reset the worlds where ``mask`` (num_envs,) is true to ``state`` (rows of the other worlds are ignored), with
        their joint position targets at the reset pose. The other worlds are left bitwise unchanged."""
        sim, data = self.sim, self.robot.data
        mask_column = mask.unsqueeze(-1)
        # Solver warm start, controls, ... of the masked worlds (mjlab's Simulation.reset, without host sync)
        sim._reset_mask.copy_(mask)
        with warp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                warp.capture_launch(sim.reset_graph)
            else:
                mujoco_warp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        # Actuator targets of the masked worlds (mjlab's Scene.reset: no actuator delays, no sensors)
        for target in (
            data.joint_pos_target,
            data.joint_vel_target,
            data.joint_effort_target,
            data.tendon_len_target,
            data.tendon_vel_target,
            data.tendon_effort_target,
            data.site_effort_target,
        ):
            target.masked_fill_(mask.view(-1, *([1] * (target.dim() - 1))), 0.0)
        base_pose = torch.cat((state.base_pos + self.scene.env_origins, mat_to_quat(state.base_rot)), -1)
        # The free joint wants the angular velocity in the base frame
        base_velocity = torch.cat((state.base_lin_vel, quat_apply_inverse(base_pose[:, 3:7], state.base_ang_vel)), -1)
        qpos, qvel = sim.data.qpos, sim.data.qvel
        qpos[:, self.base_qpos_address] = torch.where(mask_column, base_pose, qpos[:, self.base_qpos_address])
        qvel[:, self.base_qvel_address] = torch.where(mask_column, base_velocity, qvel[:, self.base_qvel_address])
        qpos[:, self.joint_qpos_address] = torch.where(mask_column, state.joint_pos, qpos[:, self.joint_qpos_address])
        qvel[:, self.joint_dof_address] = torch.where(mask_column, state.joint_vel, qvel[:, self.joint_dof_address])
        data.joint_pos_target.copy_(torch.where(mask_column, state.joint_pos, data.joint_pos_target))

    def forward(self):
        """Recompute the derived quantities (body poses, ...) so they match the state after a reset."""
        self.sim.forward()

    # ------------------------------------------------------------------ stepping
    def step(self, joint_target: torch.Tensor, previous_joint_target: torch.Tensor, delay: torch.Tensor | None):
        """One control step: PHYSICS_SUBSTEPS physics steps tracking ``joint_target`` (num_envs, num_joints).
        ``delay`` (num_envs,) substeps of command delay: the actuators still track ``previous_joint_target`` during the
        first ``delay`` substeps of the step. None: no delay."""
        self.robot.set_joint_position_target(joint_target)
        for substep in range(PHYSICS_SUBSTEPS):
            if delay is not None:
                delayed = (substep < delay).unsqueeze(-1)
                self.robot.set_joint_position_target(torch.where(delayed, previous_joint_target, joint_target))
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(PHYSICS_DT)
            if self.foot_stumble is not None:
                force = self.foot_contact_sensor.data.force  # (num_envs, num_feet, 3) world frame
                stumble = torch.relu(force[..., :2].norm(dim=-1) - self.stumble_ratio * force[..., 2].abs())
                stumble = stumble / self.robot_weight
                if substep == 0:
                    self.foot_stumble.copy_(stumble)
                else:
                    torch.maximum(self.foot_stumble, stumble, out=self.foot_stumble)

    def add_base_velocity(self, mask: torch.Tensor, lin_vel: torch.Tensor, ang_vel: torch.Tensor):
        """Add a world-frame linear (num_envs, 3) and angular (num_envs, 3) velocity to the base where ``mask``."""
        qvel = self.sim.data.qvel
        base_quat = self.sim.data.qpos[:, self.base_qpos_address][:, 3:7]
        # The free joint wants the angular velocity in the base frame
        kick = torch.cat((lin_vel, quat_apply_inverse(base_quat, ang_vel)), -1)
        base_qvel = qvel[:, self.base_qvel_address]
        qvel[:, self.base_qvel_address] = torch.where(mask.unsqueeze(-1), base_qvel + kick, base_qvel)

    # ------------------------------------------------------------------ CUDA graphs
    @contextlib.contextmanager
    def graph_capture(self, graph: torch.cuda.CUDAGraph):
        """Capture into ``graph`` the torch and Warp work of the body (the simulation's own Warp graphs are switched off
        meanwhile: a capture cannot launch another graph). Keep the returned Warp graph alive with ``graph``."""
        set_item, self.sim.use_cuda_graph = TorchArray.__setitem__, False
        # Plain tensor writes: mjlab's TorchArray.__setitem__ is not capturable
        TorchArray.__setitem__ = lambda array, index, value: array._tensor.__setitem__(index, value)
        captured = {}
        try:
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                stream = warp.stream_from_torch(torch.cuda.current_stream())
                with warp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                    warp.capture_begin(stream=stream, external=True)
                    try:
                        yield captured
                    finally:
                        captured["warp_graph"] = warp.capture_end(stream=stream)
        finally:
            TorchArray.__setitem__, self.sim.use_cuda_graph = set_item, True
