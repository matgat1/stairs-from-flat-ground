"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, world).

The write head and the fill level are device tensors: adding a transition and sampling from the buffer never read them
on the host, so both run inside captured CUDA graphs. A host copy of the fill level is kept for the training loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.sim.environment import Transition


@dataclass
class WorldModelWindows:
    """``window`` consecutive transitions of random worlds (batch, window, ...)."""

    state: torch.Tensor
    """Flat states (State.flatten)."""
    next_state: torch.Tensor
    action: torch.Tensor
    previous_action: torch.Tensor
    xi: torch.Tensor
    valid: torch.Tensor
    """(batch, window) 1 while the world stayed continuous (no episode end, no push) since the window start."""
    terrain_origin: torch.Tensor | None = None
    """With a terrain: (batch, window, 3) world position the states are relative to."""


@dataclass
class ImaginationStarts:
    """Start points of imagined rollouts (batch, ...) and the transitions of their observation history."""

    state: torch.Tensor
    """Flat start states."""
    previous_action: torch.Tensor
    xi: torch.Tensor
    frame: torch.Tensor
    command: torch.Tensor | None
    command_from_reference: torch.Tensor | None
    history_state: torch.Tensor
    """(batch, history_length, flat state dim), oldest first; repeats the episode's first state near its start."""
    history_previous_action: torch.Tensor
    history_xi: torch.Tensor
    history_frame: torch.Tensor
    terrain_origin: torch.Tensor | None = None
    """With a terrain: (batch, 3) world position the start state is relative to (constant along an episode)."""


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        num_joints: int,
        sim_context_dim: int,
        velocity: bool,
        device: str,
        terrain: bool = False,
    ):
        """``capacity``: control steps kept per world; ``velocity``: also store the commands; ``terrain``: also store
        the terrain origin of each transition (its height scans are recomputed from the height map when sampled)."""
        self.capacity = capacity
        self.num_envs = num_envs
        self.device = device
        state_dim = State.flat_dim(num_joints)
        shapes = {
            "state": ((state_dim,), torch.float32),
            "next_state": ((state_dim,), torch.float32),
            "action": ((num_joints,), torch.float32),
            "previous_action": ((num_joints,), torch.float32),
            # 40 % of the buffer in fp32; fp16 rounds it by < 0.05 %, far less than its randomization ranges
            "xi": ((sim_context_dim,), torch.float16),
            "reward": ((), torch.float32),
            "frame": ((), torch.long),
            "episode_step": ((), torch.int32),
            "done": ((), torch.bool),
            "cut": ((), torch.bool),
        }
        if velocity:
            shapes["command"] = ((3,), torch.float32)
            shapes["command_from_reference"] = ((), torch.bool)
        if terrain:
            shapes["terrain_origin"] = ((3,), torch.float32)
        self.data = {
            name: torch.zeros((capacity, num_envs) + shape, dtype=dtype, device=device)
            for name, (shape, dtype) in shapes.items()
        }
        self.write_row = torch.zeros((), dtype=torch.long, device=device)
        """Storage row the next transition goes to."""
        self.size = torch.zeros((), dtype=torch.long, device=device)
        """Number of filled rows."""
        self.host_size = 0

    # ------------------------------------------------------------------ writing
    def add(self, transition: Transition):
        """Store one transition of every world at the write head (capturable: call ``advance_host`` once per call)."""
        values = {
            "state": transition.state.flatten(),
            "next_state": transition.next_state.flatten(),
            "action": transition.action,
            "previous_action": transition.previous_action,
            "xi": transition.xi,
            "reward": transition.reward,
            "frame": transition.frame,
            "episode_step": transition.episode_step,
            "done": transition.done,
            "cut": transition.cut,
            "command": transition.command,
            "command_from_reference": transition.command_from_reference,
            "terrain_origin": transition.terrain_origin,
        }
        row = self.write_row.view(1)
        for name, storage in self.data.items():
            storage.index_copy_(0, row, values[name].unsqueeze(0).to(storage.dtype))
        self.write_row.copy_((self.write_row + 1) % self.capacity)
        self.size.copy_(torch.clamp(self.size + 1, max=self.capacity))

    def advance_host(self):
        """Host copy of the fill level, after each ``add`` (also when ``add`` ran inside a graph replay)."""
        self.host_size = min(self.host_size + 1, self.capacity)

    @property
    def is_full(self) -> bool:
        return self.host_size == self.capacity

    # ------------------------------------------------------------------ sampling
    def _uniform_integers(self, upper: torch.Tensor, num: int) -> torch.Tensor:
        """(num,) uniform integers in [0, upper) for a device bound (no host read)."""
        return torch.minimum((torch.rand(num, device=self.device) * upper).long(), upper - 1)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Storage row of the transitions of age ``age`` (0 = oldest stored)."""
        return (self.write_row - self.size + age) % self.capacity

    def sample_windows(self, batch: int, window: int) -> WorldModelWindows:
        first_age = self._uniform_integers(self.size - window + 1, batch)
        world = torch.randint(0, self.num_envs, (batch,), device=self.device)
        rows = self._row(first_age.unsqueeze(-1) + torch.arange(window, device=self.device))  # (batch, window)
        worlds = world.unsqueeze(-1).expand_as(rows)
        data = {name: self.data[name][rows, worlds] for name in ("state", "next_state", "action", "previous_action")}
        data["xi"] = self.data["xi"][rows, worlds].float()
        cut = self.data["cut"][rows, worlds].float()
        # Transition j is valid if no cut happened after transitions 0 .. j - 1
        valid = torch.cumprod(torch.cat((torch.ones(batch, 1, device=self.device), 1 - cut[:, :-1]), -1), -1)
        if "terrain_origin" in self.data:
            data["terrain_origin"] = self.data["terrain_origin"][rows, worlds]
        return WorldModelWindows(valid=valid, **data)

    def sample_starts(self, batch: int, history_length: int, first_world: int, end_world: int) -> ImaginationStarts:
        """Random start points among the worlds [first_world, end_world) and their observation histories."""
        age = self._uniform_integers(self.size, batch)
        world = torch.randint(first_world, end_world, (batch,), device=self.device)
        row = self._row(age)
        episode_step = self.data["episode_step"][row, world].long()
        steps_back = torch.arange(history_length - 1, -1, -1, device=self.device)  # history_length - 1 ... 0
        steps_back = torch.minimum(steps_back.unsqueeze(0), episode_step.unsqueeze(-1))  # stay inside the episode
        steps_back = torch.minimum(steps_back, age.unsqueeze(-1))  # stay inside the buffer
        history_rows = self._row(age.unsqueeze(-1) - steps_back)
        history_worlds = world.unsqueeze(-1).expand_as(history_rows)
        has_commands = "command" in self.data
        return ImaginationStarts(
            state=self.data["state"][row, world],
            previous_action=self.data["previous_action"][row, world],
            xi=self.data["xi"][row, world].float(),
            frame=self.data["frame"][row, world],
            command=self.data["command"][row, world] if has_commands else None,
            command_from_reference=self.data["command_from_reference"][row, world] if has_commands else None,
            history_state=self.data["state"][history_rows, history_worlds],
            history_previous_action=self.data["previous_action"][history_rows, history_worlds],
            history_xi=self.data["xi"][history_rows, history_worlds].float(),
            history_frame=self.data["frame"][history_rows, history_worlds],
            terrain_origin=self.data["terrain_origin"][row, world] if "terrain_origin" in self.data else None,
        )
