"""Policy: goal encoders and a shared decoder (SuperMimic paper Appendix B, Table A.4).

Each goal interface maps its goal to a latent z in [-1, 1]^32 (tanh); the decoder turns z and the history of the last
observations into the action:
    tracking: z = tanh(goal_encoder(the next reference frames))
    velocity: z = tanh(velocity_encoder(command / command_scale, normalized observation history[, normalized scan]))
(the height scan with ``scan_dim`` > 0: stair terrains, the scan the robot computes at deployment). With
``decoder_scan``, the decoder also reads the normalized scan, for both interfaces.

With ``reference_skip``, the decoder only learns a correction to the action that makes the PD controller track the
next reference joint positions: a = (q_ref(f + 1) - q_default) / action_scale + decoder(...) (tracking only: a
velocity command has no reference pose).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from stairs_from_flat_ground.models.layers import RunningNormalizer, mlp, run_mlp, run_mlp_frozen

GOAL_JOINT_POS_OFFSET = 15
"""Index of the joint positions of the first future frame in the goal vector (after base position 3, orientation 6,
linear velocity 3, angular velocity 3)."""


@dataclass(frozen=True)
class ReferenceSkip:
    default_joint_pos: tuple[float, ...]
    action_scale: tuple[float, ...]


class Policy(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        goal_dim: int,
        action_dim: int,
        history_length: int = 10,
        latent_dim: int = 32,
        encoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256),
        decoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256),
        reference_skip: ReferenceSkip | None = None,
        velocity_encoder_hidden: tuple[int, ...] | None = None,
        command_scale: tuple[float, float, float] | None = None,
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        scan_dim: int = 0,
        decoder_scan: bool = False,
    ):
        """``velocity_encoder_hidden``: add the velocity encoder (velocity task); ``command_scale``: its command
        normalization; ``scan_dim``: size of its height scan input (0: none); ``decoder_scan``: the scan is also an
        input of the decoder."""
        super().__init__()
        self.history_length = history_length
        self.autocast_dtype = autocast_dtype
        self.use_reference_skip = reference_skip is not None
        if reference_skip is not None:
            self.register_buffer("skip_default_joint_pos", torch.tensor(reference_skip.default_joint_pos))
            self.register_buffer("skip_action_scale", torch.tensor(reference_skip.action_scale))
        self.goal_encoder = mlp(goal_dim, encoder_hidden, latent_dim)
        assert scan_dim > 0 or not decoder_scan, "decoder_scan: needs a height scan (use_terrain)"
        self.decoder_scan = decoder_scan
        decoder_input_dim = latent_dim + observation_dim * history_length + (scan_dim if decoder_scan else 0)
        self.decoder = mlp(decoder_input_dim, decoder_hidden, action_dim)
        with torch.no_grad():  # small initial actions
            self.decoder[-1].weight.mul_(0.01)
            self.decoder[-1].bias.zero_()
        self.observation_normalizer = RunningNormalizer(observation_dim)
        self.goal_normalizer = RunningNormalizer(goal_dim)
        self.velocity_encoder = None
        self.scan_dim = scan_dim
        if velocity_encoder_hidden is not None:
            assert reference_skip is None, "the velocity encoder excludes the reference skip (no reference pose)"
            # Input: the normalized command and the normalized observation history (the command alone does not tell
            # where the robot is in its gait)
            encoder_input_dim = 3 + observation_dim * history_length + scan_dim
            self.velocity_encoder = mlp(encoder_input_dim, velocity_encoder_hidden, latent_dim)
            self.register_buffer("command_scale", torch.tensor(command_scale, dtype=torch.float32))
            if scan_dim > 0:
                self.scan_normalizer = RunningNormalizer(scan_dim)
        assert scan_dim == 0 or velocity_encoder_hidden is not None, "the scan goes to the velocity encoder"

    def _flat_history(self, observation_history: torch.Tensor) -> torch.Tensor:
        """(batch, history_length, observation_dim) -> normalized (batch, history_length x observation_dim)."""
        return self.observation_normalizer(observation_history).flatten(-2)

    def _decoder_input(
        self, latent: torch.Tensor, observation_history: torch.Tensor, scan: torch.Tensor | None
    ) -> torch.Tensor:
        """(batch, decoder input dim): latent, normalized observation history and, with ``decoder_scan``, the normalized
        scan (``scan`` is ignored otherwise)."""
        parts = [latent, self._flat_history(observation_history)]
        if self.decoder_scan:
            assert scan is not None, "the decoder has a scan input"
            parts.append(self.scan_normalizer(scan))
        return torch.cat(parts, -1)

    # ------------------------------------------------------------------ tracking
    def encode_goal(self, goal: torch.Tensor) -> torch.Tensor:
        """Tracking latent (batch, latent_dim) from the goal features (reference only, not the robot state)."""
        return torch.tanh(run_mlp(self.goal_encoder, self.goal_normalizer(goal), self.autocast_dtype))

    def forward(
        self, observation_history: torch.Tensor, goal: torch.Tensor, scan: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Tracking action (batch, action_dim). observation_history (batch, history_length, observation_dim), noisy
        observations, newest last; goal (batch, goal_dim); scan (batch, scan_dim), needed with ``decoder_scan``."""
        latent = self.encode_goal(goal)
        action = run_mlp(self.decoder, self._decoder_input(latent, observation_history, scan), self.autocast_dtype)
        if self.use_reference_skip:
            next_reference_joint_pos = goal[..., GOAL_JOINT_POS_OFFSET : GOAL_JOINT_POS_OFFSET + action.shape[-1]]
            action = action + (next_reference_joint_pos - self.skip_default_joint_pos) / self.skip_action_scale
        return action

    # ------------------------------------------------------------------ velocity
    def encode_command(
        self, observation_history: torch.Tensor, command: torch.Tensor, scan: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Velocity latent (batch, latent_dim) from the command (batch, 3) = (vx, vy, wz), the observations and, with
        a scan input, the height scan (batch, scan_dim)."""
        assert (scan is not None) == (self.scan_dim > 0), "the scan is given exactly when the encoder has a scan input"
        parts = [command / self.command_scale, self._flat_history(observation_history)]
        if scan is not None:
            parts.append(self.scan_normalizer(scan))
        return torch.tanh(run_mlp(self.velocity_encoder, torch.cat(parts, -1), self.autocast_dtype))

    def forward_velocity(
        self,
        observation_history: torch.Tensor,
        command: torch.Tensor,
        frozen_decoder: bool = False,
        scan: torch.Tensor | None = None,
        decoder: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocity action (batch, action_dim) and latent (batch, latent_dim). ``frozen_decoder``: stop-gradient on the
        decoder weights (the velocity reward trains the velocity encoder only). ``decoder``: used in place of the
        policy's one (``tied_copy``: same weights, gradients of its own)."""
        latent = self.encode_command(observation_history, command, scan)
        decoder_input = self._decoder_input(latent, observation_history, scan)
        if frozen_decoder:
            return run_mlp_frozen(self.decoder, decoder_input, self.autocast_dtype), latent
        decoder = self.decoder if decoder is None else decoder
        return run_mlp(decoder, decoder_input, self.autocast_dtype), latent

    def forward_mixed(
        self,
        observation_history: torch.Tensor,
        goal: torch.Tensor,
        command: torch.Tensor,
        is_velocity: torch.Tensor,
        scan: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Both interfaces in one batch (simulator collection): rows where ``is_velocity`` (batch,) use the velocity
        encoder, the others the goal encoder."""
        latent = torch.where(
            is_velocity.unsqueeze(-1), self.encode_command(observation_history, command, scan), self.encode_goal(goal)
        )
        decoder_input = self._decoder_input(latent, observation_history, scan)
        return run_mlp(self.decoder, decoder_input, self.autocast_dtype)
