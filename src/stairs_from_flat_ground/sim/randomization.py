"""Draws the sim context xi of each world and writes it into the per-world MuJoCo model fields; root velocity pushes.

Layout and ranges: ``stairs_from_flat_ground.core.sim_context``. Once per world at startup: ground / robot friction,
torso CoM offset and added mass. Per episode (``reset``): encoder offsets, PD gain scales, joint friction and damping,
command delay. Every per-episode write is a fixed-size masked update (CUDA-graph capturable).

Disabled (evaluation): every term at its nominal value (friction 1, no offset, nominal model) and no push.
"""

from __future__ import annotations

import math

import torch
from mjlab.managers.event_manager import RecomputeLevel

from stairs_from_flat_ground.core.sim_context import DomainRandomizationCfg, SimContextLayout
from stairs_from_flat_ground.motion.library import CONTROL_DT
from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.sim.simulator import Simulator


class DomainRandomizer:
    def __init__(
        self,
        cfg: DomainRandomizationCfg,
        robot: RobotCfg,
        simulator: Simulator,
        layout: SimContextLayout,
        enabled: bool,
    ):
        self.cfg = cfg
        self.simulator = simulator
        self.layout = layout
        self.enabled = enabled
        self.num_joints = robot.num_joints
        device = simulator.device
        entity = simulator.robot
        self.torso_body = entity.indexing.body_ids[entity.find_bodies(robot.torso_body)[0][0]]
        self.robot_geoms = entity.indexing.geom_ids
        if cfg.randomize_ground_friction:
            # Every geom that is not the robot's: ground plane and terrain boxes (mjlab body "terrain")
            is_ground = torch.ones(simulator.sim.mj_model.ngeom, dtype=torch.bool, device=device)
            is_ground[torch.as_tensor(self.robot_geoms, device=device)] = False
        else:
            # Legacy selection: body 0 holds no geom in mjlab scenes, the ground keeps friction 1
            is_ground = torch.as_tensor(simulator.sim.mj_model.geom_bodyid == 0, device=device)
        self.ground_geoms = torch.nonzero(is_ground).flatten()

        # Pushes: timer of each world until its next kick [s], half-ranges of the kick
        self.push_enabled = cfg.push is not None and enabled
        self.push_timer = torch.zeros(simulator.num_envs, device=device)
        if self.push_enabled:
            self.push_timer.uniform_(*cfg.push.interval_s)
        # Made once: a host-to-device copy inside a CUDA-graph capture is not allowed
        self.push_half_range = torch.tensor(cfg.push.velocity if cfg.push is not None else (0.0,) * 6, device=device)

    @property
    def model_fields(self) -> set[str]:
        """MuJoCo model fields that differ between worlds."""
        fields = {"geom_friction"}
        if self.enabled:
            fields.add("body_ipos")
            if self.cfg.torso_mass_add is not None:
                fields.update(("body_mass", "body_inertia"))
            if self.cfg.pd_gain_scale_range is not None:
                fields.update(("actuator_gainprm", "actuator_biasprm"))
            if self.cfg.joint_friction_scale_range is not None or self.cfg.joint_friction_add_range is not None:
                fields.add("dof_frictionloss")
            if self.cfg.joint_damping_add_range is not None:
                fields.add("dof_damping")
        return fields

    # ------------------------------------------------------------------ once per world
    def startup(self, xi: torch.Tensor):
        """Draw the once-per-world terms into ``xi`` (num_envs, dim) and write them into the model; the per-episode
        terms start at their nominal values."""
        cfg, sim, layout = self.cfg, self.simulator.sim, self.layout
        num_envs, device = xi.shape[0], xi.device
        friction = layout.slices["friction"]
        if self.enabled:
            xi[:, friction] = torch.empty(num_envs, 1, device=device).uniform_(*cfg.friction_range)
        else:
            xi[:, friction] = 1.0
        # Ground: bottom of the range (MuJoCo takes the largest friction of a contact pair, so the robot's value wins)
        sim.model.geom_friction[:, self.ground_geoms, 0] = cfg.friction_range[0] if self.enabled else 1.0
        sim.model.geom_friction[:, self.robot_geoms, 0] = xi[:, friction]
        if self.enabled:
            com_offset = torch.stack(
                [torch.empty(num_envs, device=device).uniform_(low, high) for low, high in cfg.torso_com_range], -1
            )
            xi[:, layout.slices["com"]] = com_offset
            sim.model.body_ipos[:, self.torso_body] = sim.get_default_field("body_ipos")[self.torso_body] + com_offset
        if cfg.torso_mass_add is not None:
            if self.enabled:
                added_mass = torch.empty(num_envs, 1, device=device).uniform_(*cfg.torso_mass_add)
            else:
                added_mass = torch.zeros(num_envs, 1, device=device)
            xi[:, layout.slices["com_mass_add"]] = added_mass
            if self.enabled:
                nominal_mass = sim.get_default_field("body_mass")[self.torso_body]
                sim.model.body_mass[:, self.torso_body] = nominal_mass + added_mass.squeeze(-1)
                # Inertia scaled by the mass ratio
                sim.model.body_inertia[:, self.torso_body] = sim.get_default_field("body_inertia")[self.torso_body] * (
                    (nominal_mass + added_mass) / nominal_mass
                )
                # Derived constants (subtree masses, inverse weights), which also covers the CoM offset
                sim.recompute_constants(RecomputeLevel.set_const)
        nominal_values = {"kp": 1.0, "kd": 1.0, "frictionloss": 1.0, "frictionloss_add": 0.0, "damping_add": 0.0}
        for name, nominal in (*nominal_values.items(), ("delay", 0.0)):
            if name in layout.slices:
                xi[:, layout.slices[name]] = nominal

    # ------------------------------------------------------------------ per episode
    def reset(self, xi: torch.Tensor, mask: torch.Tensor):
        """Draw the per-episode terms of the worlds where ``mask`` (num_envs,) is true and write the model fields."""
        if not self.enabled:
            return
        cfg, layout = self.cfg, self.layout
        num_envs, device = xi.shape[0], xi.device
        mask_column = mask.unsqueeze(-1)

        def draw(name: str, value: torch.Tensor):
            xi[:, layout.slices[name]] = torch.where(mask_column, value, xi[:, layout.slices[name]])

        def uniform(low: float, high: float, size: int) -> torch.Tensor:
            return torch.rand(num_envs, size, device=device) * (high - low) + low

        draw("joint_offset", (2 * torch.rand(num_envs, self.num_joints, device=device) - 1) * cfg.joint_offset)
        if cfg.pd_gain_scale_range is not None:
            # Log-uniform, kp and kd drawn independently per joint
            low, high = math.log(cfg.pd_gain_scale_range[0]), math.log(cfg.pd_gain_scale_range[1])
            draw("kp", torch.exp(uniform(low, high, self.num_joints)))
            draw("kd", torch.exp(uniform(low, high, self.num_joints)))
        if cfg.joint_friction_scale_range is not None:
            draw("frictionloss", uniform(*cfg.joint_friction_scale_range, self.num_joints))
        if cfg.joint_friction_add_range is not None:
            draw("frictionloss_add", uniform(*cfg.joint_friction_add_range, self.num_joints))
        if cfg.joint_damping_add_range is not None:
            draw("damping_add", uniform(*cfg.joint_damping_add_range, self.num_joints))
        if cfg.action_delay_substeps is not None:
            low, high = cfg.action_delay_substeps
            draw("delay", torch.randint(low, high + 1, (num_envs, 1), device=device).float())
        self._write_episode_terms(xi)

    def _write_episode_terms(self, xi: torch.Tensor):
        """Model fields of all worlds from xi (unchanged where xi is unchanged)."""
        cfg, layout, sim = self.cfg, self.layout, self.simulator.sim
        actuators, dofs = self.simulator.actuator_of_joint, self.simulator.joint_dof_address
        if cfg.pd_gain_scale_range is not None:
            # MuJoCo position actuator: force = kp (ctrl - q) - kd qd = gainprm[0] ctrl + biasprm[1] q + biasprm[2] qd
            kp_scale, kd_scale = layout.get(xi, "kp"), layout.get(xi, "kd")
            sim.model.actuator_gainprm[:, actuators, 0] = (
                sim.get_default_field("actuator_gainprm")[actuators, 0] * kp_scale
            )
            sim.model.actuator_biasprm[:, actuators, 1] = (
                sim.get_default_field("actuator_biasprm")[actuators, 1] * kp_scale
            )
            sim.model.actuator_biasprm[:, actuators, 2] = (
                sim.get_default_field("actuator_biasprm")[actuators, 2] * kd_scale
            )
        if cfg.joint_friction_scale_range is not None:
            nominal = sim.get_default_field("dof_frictionloss")[dofs]
            sim.model.dof_frictionloss[:, dofs] = nominal * layout.get(xi, "frictionloss")
        if cfg.joint_friction_add_range is not None:
            friction = sim.get_default_field("dof_frictionloss")[dofs] + layout.get(xi, "frictionloss_add")
            sim.model.dof_frictionloss[:, dofs] = friction.clamp(min=0.0)
        if cfg.joint_damping_add_range is not None:
            damping = sim.get_default_field("dof_damping")[dofs] + layout.get(xi, "damping_add")
            sim.model.dof_damping[:, dofs] = damping.clamp(min=0.0)

    def delay(self, xi: torch.Tensor) -> torch.Tensor | None:
        """(num_envs,) command delay of each world in physics substeps, or None without delay randomization."""
        if self.cfg.action_delay_substeps is None:
            return None
        return self.layout.get(xi, "delay").squeeze(-1).round().long()

    # ------------------------------------------------------------------ pushes
    def push(self, done: torch.Tensor) -> torch.Tensor:
        """Kick the base of the worlds whose push timer ran out (and whose episode goes on); returns them (num_envs,)
        bool. Call once per control step, after the transition is recorded."""
        self.push_timer -= CONTROL_DT
        due = (self.push_timer <= 0) & ~done
        # (x, y, z) world linear and (roll, pitch, yaw) world angular velocity
        kick = (2 * torch.rand(due.shape[0], 6, device=due.device) - 1) * self.push_half_range
        self.simulator.add_base_velocity(due, kick[:, :3], kick[:, 3:])
        low, high = self.cfg.push.interval_s
        next_interval = torch.rand(due.shape[0], device=due.device) * (high - low) + low
        self.push_timer.copy_(torch.where(due, next_interval, self.push_timer))
        return due
