"""World-model fitting: multi-step rollouts on replay windows, error in normalized frame-local increments.

On a terrain, each step of a window gets the exact height scan of the recorded state (not of the predicted one: the
open-loop prediction drifts by a few cm over a window, and the recorded scan mirrors exactly).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stairs_from_flat_ground.algo.mirror import Mirror
from stairs_from_flat_ground.algo.optim import MuonAdam
from stairs_from_flat_ground.algo.replay_buffer import ReplayBuffer
from stairs_from_flat_ground.core.sim_context import SimContextLayout
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.models.world_model import WorldModel, state_difference
from stairs_from_flat_ground.tasks.terrain_sensing import TerrainSensing

UNEVEN_SCAN = 0.01
"""A window starts on uneven terrain if its first scan spans more than this [m] (logs: ``wm_err8_uneven``)."""


def error_floor(num_joints: int, device: str) -> torch.Tensor:
    """Per-component floor of the error normalization: base position, rotation, linear and angular velocity, joint
    position and velocity increments (a component that barely moves would otherwise dominate the loss)."""
    return torch.cat(
        (
            torch.full((3,), 3e-3),
            torch.full((3,), 5e-3),
            torch.full((3,), 2e-2),
            torch.full((3,), 5e-2),
            torch.full((num_joints,), 3e-3),
            torch.full((num_joints,), 5e-2),
        )
    ).to(device)


class WorldModelTrainer:
    def __init__(
        self,
        world_model: WorldModel,
        optimizer: MuonAdam,
        buffer: ReplayBuffer,
        layout: SimContextLayout,
        batch_size: int,
        window: int,
        mirror: Mirror | None = None,
        mirror_fraction: float = 0.0,
        terrain: TerrainSensing | None = None,
    ):
        """``mirror_fraction``: share of the windows replaced by their left-right mirror image; ``terrain``: the
        model sees the height scan."""
        self.world_model = world_model
        self.optimizer = optimizer
        self.buffer = buffer
        self.layout = layout
        self.batch_size = batch_size
        self.window = window
        self.mirror = mirror
        self.terrain = terrain
        self.num_mirrored = int(batch_size * mirror_fraction) if mirror is not None else 0
        self.error_floor = error_floor(world_model.num_joints, buffer.device)
        self.always = torch.ones((), dtype=torch.bool, device=buffer.device)
        """The world-model step is never skipped (its loss is a plain regression)."""
        self._rollout = torch.compile(self._rollout_eager)
        self._error = torch.compile(self._error_eager)
        self.normalizer_targets = torch.compile(self._normalizer_targets_eager)

    # ------------------------------------------------------------------ normalizer statistics (collection)
    def _normalizer_targets_eager(
        self,
        state: State,
        next_state: State,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        xi: torch.Tensor,
        terrain_origin: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model = self.world_model
        scan = self.terrain.scan(state, terrain_origin) if self.terrain is not None else None
        inputs = model.inputs(state, action, previous_action, self.layout.normalize(xi), scan)
        return inputs, model.targets(state, next_state), state_difference(state, next_state)

    @torch.no_grad()
    def update_normalizers(
        self,
        state: State,
        next_state: State,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        xi: torch.Tensor,
        terrain_origin: torch.Tensor | None = None,
    ):
        """Add one collected transition per world to the world model's input / output / increment statistics."""
        inputs, targets, increments = self.normalizer_targets(
            state, next_state, action, previous_action, xi, terrain_origin
        )
        self.world_model.input_normalizer.update(inputs)
        self.world_model.output_normalizer.update(targets)
        self.world_model.increment_normalizer.update(increments)

    # ------------------------------------------------------------------ update
    def _rollout_eager(
        self,
        first_state: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        xi: torch.Tensor,
        scan: torch.Tensor | None,
    ) -> State:
        """Open-loop prediction of the window from its first state: (batch, window) predicted next states. ``scan``
        (batch, window, scan_dim): the scans of the recorded states (with a terrain)."""
        state = State.from_flat(first_state)
        predictions = []
        for step in range(self.window):
            state = self.world_model.step(
                state,
                action[:, step],
                previous_action[:, step],
                self.layout.normalize(xi[:, step]),
                scan[:, step] if scan is not None else None,
            )
            predictions.append(state)
        return State.stack(predictions, dim=1)

    def _error_eager(
        self, predicted: State, next_state: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Loss (sum over the window of the mean squared normalized error, per window) and the error of the last step
        (batch,)."""
        scale = torch.maximum(self.world_model.increment_normalizer.std(), self.error_floor)
        error = ((state_difference(State.from_flat(next_state), predicted) / scale) ** 2).mean(-1)  # (batch, window)
        return (error * valid).sum() / next_state.shape[0], error[:, -1]

    def update(self) -> dict[str, torch.Tensor]:
        """One gradient step. Logs: ``wm_loss`` the loss per window step, ``wm_err8`` the mean error of the last step
        of the valid windows."""
        windows = self.buffer.sample_windows(self.batch_size, self.window)
        state, next_state = windows.state, windows.next_state
        action, previous_action, xi = windows.action, windows.previous_action, windows.xi
        scan = None
        if self.terrain is not None:
            scan = self.terrain.scan(State.from_flat(state), windows.terrain_origin)  # (batch, window, scan_dim)
        if self.num_mirrored > 0:
            mirror, count = self.mirror, self.num_mirrored
            state = torch.cat((mirror.flat_state(state[:count]), state[count:]))
            next_state = torch.cat((mirror.flat_state(next_state[:count]), next_state[count:]))
            action = torch.cat((mirror.joints(action[:count]), action[count:]))
            previous_action = torch.cat((mirror.joints(previous_action[:count]), previous_action[count:]))
            xi = torch.cat((mirror.xi(xi[:count]), xi[count:]))
            if scan is not None:
                scan = torch.cat((self.terrain.mirror(scan[:count]), scan[count:]))
        predicted = self._rollout(state[:, 0], action, previous_action, xi, scan)
        loss, last_error = self._error(predicted, next_state, windows.valid)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.world_model.parameters(), 1.0)
        self.optimizer.step(ok=self.always)
        last_valid = windows.valid[:, -1]
        logs = {
            "wm_loss": loss.detach() / self.window,
            "wm_err8": (last_error.detach() * last_valid).sum() / last_valid.sum().clamp(min=1),
        }
        if scan is not None:  # the same error over the windows that start on uneven terrain
            first_scan = scan[:, 0]
            uneven = (first_scan.amax(-1) - first_scan.amin(-1) > UNEVEN_SCAN).float() * last_valid
            logs["wm_err8_uneven"] = (last_error.detach() * uneven).sum() / uneven.sum().clamp(min=1)
            logs["wm_uneven_frac"] = uneven.sum() / last_valid.sum().clamp(min=1)
        return logs
