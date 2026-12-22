"""The training loop: collect -> fit the world model -> update the policy and critics through imagination.

Logs: ``train_log.csv`` (the columns of BlinkMimic's), TensorBoard events, a progress
bar on stderr. Checkpoints: ``ckpt_<iteration>.pt`` (averaged policy, written in the background) every
``checkpoint_every`` iterations, ``last.pt`` (the whole training state, for ``resume``) at the end.
"""

from __future__ import annotations

import dataclasses
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from tqdm import tqdm

from stairs_from_flat_ground.algo.collector import Collector
from stairs_from_flat_ground.algo.cuda_graph import GraphedUpdate
from stairs_from_flat_ground.algo.evaluation_probe import EvaluationProbe
from stairs_from_flat_ground.algo.mirror import Mirror
from stairs_from_flat_ground.algo.optim import LearningRateSchedule, MuonAdam, capturable_adam, set_learning_rate
from stairs_from_flat_ground.algo.policy_trainer import PolicyAverage, PolicyTrainer
from stairs_from_flat_ground.algo.replay_buffer import ReplayBuffer
from stairs_from_flat_ground.algo.reset_curriculum import ResetCurriculum
from stairs_from_flat_ground.algo.world_model_trainer import WorldModelTrainer
from stairs_from_flat_ground.components import build_components, build_critics, build_world_model
from stairs_from_flat_ground.config import TrainCfg
from stairs_from_flat_ground.sim.environment import MimicEnvironment
from stairs_from_flat_ground.sim.terrain import OBSTACLES, TERRAIN_TYPES

LOG_COLUMNS = [
    "iteration", "wall_h", "sim_steps", "wm_loss", "wm_err8", "pi_loss", "v_loss", "imag_rew", "pi_gradnorm",
    "imag_survival", "sim_rew", "ep_len", "ep_ret_norm", "term_frac", "it_per_s", "lr", "pi_lr", "pi_mult", "nonfinite",
]  # fmt: skip
VELOCITY_LOG_COLUMNS = [
    "vel_imag_rew", "vel_imag_survival", "vel_align", "vel_pi_gradnorm", "vel_v_loss", "vel_sim_rew", "vel_err_lin",
    "vel_err_yaw", "vel_ep_len", "vel_ep_ret_norm", "vel_term_frac",
]  # fmt: skip
TERRAIN_LOG_COLUMNS = [
    "wm_err8_uneven", "wm_uneven_frac", "level_flat", "level_stairs_up", "level_stairs_down", "stairs_refused",
    *(f"level_{name}" for name in OBSTACLES),
]  # fmt: skip

TENSORBOARD_TAGS = {
    "wm_loss": "world_model/loss", "wm_err8": "world_model/err_step8", "pi_loss": "policy/loss",
    "imag_rew": "policy/imagined_reward", "imag_survival": "policy/imagined_survival",
    "pi_gradnorm": "policy/grad_norm", "v_loss": "critic/value_loss", "sim_rew": "sim/reward",
    "ep_len": "sim/episode_length", "ep_ret_norm": "sim/episode_return_norm", "term_frac": "sim/termination_fraction",
    "it_per_s": "perf/it_per_s", "wall_h": "perf/wall_hours", "sim_steps": "perf/sim_steps", "lr": "perf/lr",
    "pi_lr": "perf/policy_lr", "nonfinite": "perf/nonfinite_policy_updates",
}  # fmt: skip
"""TensorBoard tags of the columns; the others: ``terrain/<column>`` and ``velocity/<column without vel_>``."""


def log(message: str):
    """A log line on stdout (kept in stdout.log), above the progress bar."""
    tqdm.write(message, file=sys.stdout)
    sys.stdout.flush()


class Trainer:
    def __init__(self, cfg: TrainCfg, run_dir: str):
        self.cfg = cfg
        self.run_dir = run_dir
        device = cfg.device
        components = build_components(cfg)
        components.tracking.compile()
        if components.velocity is not None:
            components.velocity.compile()
        self.components = components
        robot, motion = components.robot, components.motion
        num_tracking_envs = cfg.num_envs - cfg.num_velocity_envs
        log(f"robot {robot.name} | {motion.num_clips} clips, {motion.num_frames} frames, {motion.num_bins} bins")

        # Simulation
        self.curriculum = ResetCurriculum(motion, cfg.policy_training.gamma, cfg.reset_curriculum, device)
        self.environment = MimicEnvironment(
            robot,
            cfg.num_envs,
            components.tracking,
            components.observation,
            components.layout,
            device,
            curriculum=self.curriculum,
            velocity=components.velocity,
            num_velocity_envs=cfg.num_velocity_envs,
            max_episode_steps=cfg.max_episode_steps,
            gamma=cfg.policy_training.gamma,
            terrain=cfg.terrain if cfg.use_terrain else None,
        )
        terrain_sensing = self.environment.terrain_sensing
        self.buffer = ReplayBuffer(
            cfg.buffer_steps,
            cfg.num_envs,
            robot.num_joints,
            components.layout.dim,
            cfg.num_velocity_envs > 0,
            device,
            terrain=terrain_sensing is not None,
        )

        # Networks and optimizers
        self.policy = components.policy
        self.world_model = build_world_model(components)
        self.critic, self.velocity_critic = build_critics(components)
        learning_rate = cfg.learning_rate.base
        world_model_optimizer = MuonAdam(self.world_model, [self.world_model.network], learning_rate, (0.9, 0.999))
        policy_networks = [self.policy.goal_encoder, self.policy.decoder]
        if self.policy.velocity_encoder is not None:
            policy_networks.append(self.policy.velocity_encoder)
        policy_optimizer = MuonAdam(self.policy, policy_networks, learning_rate, (cfg.policy.adam_beta1, 0.95))
        critic_optimizer = capturable_adam(self.critic.parameters(), learning_rate, (0.9, 0.999))
        velocity_critic_optimizer = None
        if self.velocity_critic is not None:
            velocity_critic_optimizer = capturable_adam(self.velocity_critic.parameters(), learning_rate, (0.9, 0.999))
        self.optimizers = {
            "world_model": world_model_optimizer,
            "policy": policy_optimizer,
            "critic": critic_optimizer,
            "velocity_critic": velocity_critic_optimizer,
        }
        self.schedule = LearningRateSchedule(
            base=learning_rate,
            decay_iterations=cfg.learning_rate.decay_iterations,
            policy_multiplier=cfg.learning_rate.policy_multiplier,
            trigger_return=cfg.learning_rate.trigger_return,
            trigger_deadline=cfg.learning_rate.trigger_deadline,
            ramp_iterations=cfg.learning_rate.ramp_iterations,
        )
        self.policy_average = PolicyAverage(self.policy, cfg.policy_training.ema_decay)

        # Updates
        mirror = Mirror(robot, components.layout, device) if cfg.world_model.mirror_fraction > 0 else None
        self.world_model_trainer = WorldModelTrainer(
            self.world_model,
            world_model_optimizer,
            self.buffer,
            components.layout,
            cfg.world_model.batch_size,
            cfg.world_model.window,
            mirror,
            cfg.world_model.mirror_fraction,
            terrain_sensing,
        )
        policy_training = cfg.policy_training
        if cfg.velocity.batch_size is not None:
            policy_training = dataclasses.replace(policy_training, velocity_batch_size=cfg.velocity.batch_size)
        else:
            policy_training = dataclasses.replace(policy_training, velocity_batch_size=policy_training.batch_size)
        self.policy_trainer = PolicyTrainer(
            policy_training,
            self.policy,
            self.policy_average,
            policy_optimizer,
            self.world_model,
            self.critic,
            critic_optimizer,
            self.buffer,
            components.tracking,
            components.layout,
            num_tracking_envs,
            components.velocity,
            self.velocity_critic,
            velocity_critic_optimizer,
            terrain_sensing,
        )
        self.world_model_update = GraphedUpdate(self.world_model_trainer.update, ready=lambda: True, log=log)
        self.policy_update = GraphedUpdate(
            self.policy_trainer.update, ready=lambda: self.policy_average.initialized, log=log
        )
        self.collector = Collector(
            self.environment, self.policy, self.buffer, self.world_model_trainer, cfg.policy.action_noise, log=log
        )
        self.probe = None
        if cfg.evaluation_probe.share > 0:
            self.probe = EvaluationProbe(
                cfg.evaluation_probe,
                robot,
                components.tracking,
                components.observation,
                components.layout,
                self.policy_average.module,
                self.curriculum,
                device,
                log=log,
                terrain=components.tracking_terrain(),
            )
        self.log_columns = LOG_COLUMNS + (VELOCITY_LOG_COLUMNS if cfg.num_velocity_envs > 0 else [])
        self.log_columns += TERRAIN_LOG_COLUMNS if cfg.use_terrain else []
        self.log_columns += ["vel_decoder_gradnorm"] if self.policy_trainer.velocity_decoder is not None else []
        """Columns of train_log.csv."""

        self.start_iteration, self.wall_offset, self.sim_steps = 0, 0.0, 0
        if cfg.resume:
            self._load_training_state(cfg.resume)
        self.checkpoint_pool = ThreadPoolExecutor(max_workers=1)
        self.pending_checkpoints = []

    # ------------------------------------------------------------------ loop
    def run(self):
        cfg = self.cfg
        statistics: list[dict[str, torch.Tensor]] = []
        update_logs: list[dict[str, torch.Tensor]] = []
        self._collect(cfg.warmup_steps, statistics)  # the replay buffer is not checkpointed: a resumed run refills it
        csv_file = self._open_csv()
        tensorboard = self._open_tensorboard()
        start_time, log_time = time.time() - self.wall_offset, time.time()
        collection_credit = 0.0
        progress = tqdm(
            total=cfg.iterations, initial=self.start_iteration, desc="train", unit="it", dynamic_ncols=True,
            smoothing=0.05, mininterval=0.5, disable=None, file=sys.stderr,
        )  # fmt: skip
        for iteration in range(self.start_iteration, cfg.iterations):
            self._set_learning_rates(iteration)
            self._set_forward_limit(iteration)
            # update_to_data_ratio 0.4: 2.5 collection steps per iteration on average
            collection_credit += 1.0 / cfg.update_to_data_ratio
            num_steps = int(collection_credit)
            collection_credit -= num_steps
            if self.probe is not None and self.probe.is_due(iteration):
                self.probe.sweep(iteration)
            self._collect(num_steps, statistics)
            for _ in range(cfg.world_model.updates_per_iteration):
                world_model_logs = self.world_model_update()  # the last update's logs are kept
            update_logs.append(world_model_logs | self.policy_update())
            progress.update(1)
            if (iteration + 1) % cfg.log_every == 0:
                wall_hours = (time.time() - start_time) / 3600
                iterations_per_second = cfg.log_every / (time.time() - log_time)
                log_time = time.time()
                self._log(
                    iteration + 1, wall_hours, iterations_per_second, statistics, update_logs, csv_file, tensorboard
                )
                statistics, update_logs = [], []
            out_of_time = cfg.max_hours is not None and time.time() - start_time >= cfg.max_hours * 3600
            if (iteration + 1) % cfg.checkpoint_every == 0 or iteration + 1 == cfg.iterations or out_of_time:
                self._save_policy_checkpoint(iteration + 1, time.time() - start_time)
            if out_of_time:
                log(f"time budget of {cfg.max_hours} h reached at iteration {iteration + 1}")
                break
        progress.close()
        self._save_training_state(iteration + 1, time.time() - start_time)
        for pending in self.pending_checkpoints:  # a failed write raises here
            pending.result()
        self.checkpoint_pool.shutdown()
        if tensorboard is not None:
            tensorboard.close()
        # Tells an evaluation watcher that every checkpoint is written
        with open(os.path.join(self.run_dir, "train_done"), "w") as file:
            file.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))

    def _set_learning_rates(self, iteration: int):
        base = self.schedule.base_rate(iteration)
        for name, optimizer in self.optimizers.items():
            if optimizer is not None:
                multiplier = self.schedule.policy_multiplier_at(iteration) if name == "policy" else 1.0
                set_learning_rate(optimizer, base * multiplier)

    @property
    def _has_forward_ramp(self) -> bool:
        return self.cfg.velocity.forward_ramp is not None and self.components.velocity is not None

    def _set_forward_limit(self, iteration: int):
        """VelocityCfg.forward_ramp: forward limit of the random velocity commands, linear in the iteration."""
        ramp, velocity = self.cfg.velocity.forward_ramp, self.components.velocity
        if ramp is None or velocity is None:
            return
        start, ramp_iterations = ramp
        end = velocity.cfg.command_range[0][1]
        velocity.set_forward_limit(start + (end - start) * min(1.0, iteration / max(ramp_iterations, 1)))

    def _collect(self, num_steps: int, statistics: list[dict[str, torch.Tensor]]):
        for _ in range(num_steps):
            statistics.append(self.collector.step())
            self.sim_steps += self.cfg.num_envs

    # ------------------------------------------------------------------ logging
    def _open_csv(self):
        path = os.path.join(self.run_dir, "train_log.csv")
        is_new = not os.path.exists(path)
        csv_file = open(path, "a")
        if is_new:
            csv_file.write(",".join(self.log_columns) + "\n")
            csv_file.flush()
        return csv_file

    def _open_tensorboard(self):
        if not self.cfg.tensorboard:
            return None
        from torch.utils.tensorboard import SummaryWriter

        purge_step = self.start_iteration if self.start_iteration > 0 else None
        return SummaryWriter(self.run_dir, purge_step=purge_step)

    def _log(self, iteration, wall_hours, iterations_per_second, statistics, update_logs, csv_file, tensorboard):
        """``statistics``: those of the collection steps since the last log (``Collector.step``); ``update_logs``: those
        of the updates."""
        steps = {name: torch.stack([step[name] for step in statistics]).tolist() for name in statistics[0]}
        updates = {name: torch.stack([logs[name] for logs in update_logs]).tolist() for name in update_logs[0]}
        learning_rate = self.schedule.base_rate(iteration - 1)
        multiplier = self.schedule.policy_multiplier_at(iteration - 1)
        values = {
            "iteration": iteration,
            "wall_h": wall_hours,
            "sim_steps": self.sim_steps,
            "it_per_s": iterations_per_second,
            "lr": learning_rate,
            "pi_lr": learning_rate * multiplier,
            "pi_mult": multiplier,
            "nonfinite": int(self.policy_trainer.skipped_updates),
            **{name: _mean(per_update) for name, per_update in updates.items()},
            **{name: _mean(per_step) for name, per_step in steps.items()},  # the sums over the episodes: not columns
        }
        for task, prefix in (("tracking", ""), ("velocity", "vel_")):
            if f"{task}_ended" in steps:  # means over the episodes that ended since the last log
                num_ended = max(sum(steps[f"{task}_ended"]), 1)
                values[prefix + "ep_len"] = sum(steps[f"{task}_length"]) / num_ended
                values[prefix + "ep_ret_norm"] = sum(steps[f"{task}_return"]) / num_ended
                values[prefix + "term_frac"] = sum(steps[f"{task}_terminated"]) / num_ended
        if self.cfg.use_terrain:
            values["stairs_refused"] = sum(steps["stairs_refused"]) / num_ended
            curriculum, types = self.environment.terrain_curriculum, self.cfg.terrain.stairs.type_names
            for name in TERRAIN_TYPES + OBSTACLES:
                values[f"level_{name}"] = float(curriculum.mean_level(name)) if name in types else 0.0
        row = {name: values[name] for name in self.log_columns}
        csv_file.write(",".join(f"{value:.6g}" if isinstance(value, float) else str(value) for value in row.values()))
        csv_file.write("\n")
        csv_file.flush()
        reason = self.schedule.maybe_trigger(iteration, row["ep_ret_norm"])
        if reason is not None:
            log(f"learning rate: {reason} at iteration {iteration}: policy multiplier ramps to 1")
        log(
            f"it {iteration} | {wall_hours:.3f} h | wm {row['wm_loss']:.4f} e8 {row['wm_err8']:.4f} | "
            f"pi {row['pi_loss']:.3f} v {row['v_loss']:.4f} imag_r {row['imag_rew']:.3f} "
            f"surv {row['imag_survival']:.3f} "
            f"| sim_r {row['sim_rew']:.3f} ep_len {row['ep_len']:.1f} ep_ret {row['ep_ret_norm']:.3f} "
            f"term {row['term_frac']:.2f} | {iterations_per_second:.2f} it/s"
        )
        if self.cfg.num_velocity_envs > 0:
            log(
                f"   vel | imag_r {row['vel_imag_rew']:.3f} surv {row['vel_imag_survival']:.3f} "
                f"align {row['vel_align']:.4f} v {row['vel_v_loss']:.4f} | sim_r {row['vel_sim_rew']:.3f} "
                f"err {row['vel_err_lin']:.3f} m/s {row['vel_err_yaw']:.3f} rad/s ep_len {row['vel_ep_len']:.1f} "
                f"ep_ret {row['vel_ep_ret_norm']:.3f} fall {row['vel_term_frac']:.2f}"
                + (f" | vx_max {float(self.components.velocity.command_high[0]):.2f}" if self._has_forward_ramp else "")
            )
        if self.cfg.use_terrain:
            log(
                f"   terrain | level flat {row['level_flat']:.2f} up {row['level_stairs_up']:.2f} "
                f"down {row['level_stairs_down']:.2f} "
                + "".join(f"{name} {row[f'level_{name}']:.2f} " for name in self.cfg.terrain.stairs.obstacles)
                + f"refused {row['stairs_refused']:.3f} | "
                f"wm e8 uneven {row['wm_err8_uneven']:.4f} ({row['wm_uneven_frac']:.2f} of the windows)"
            )
        if tensorboard is not None:
            scalars = {tag: row[name] for name, tag in TENSORBOARD_TAGS.items()}
            scalars |= {f"velocity/{name[4:]}": value for name, value in row.items() if name.startswith("vel_")}
            scalars |= {f"terrain/{name}": row[name] for name in TERRAIN_LOG_COLUMNS if name in row}
            if self._has_forward_ramp:
                scalars["velocity/vx_max"] = float(self.components.velocity.command_high[0])
            for tag, value in scalars.items():
                if not (isinstance(value, float) and math.isnan(value)):
                    tensorboard.add_scalar(tag, value, iteration)
            tensorboard.flush()

    # ------------------------------------------------------------------ checkpoints
    def _save_policy_checkpoint(self, iteration: int, wall_time: float):
        """ckpt_<iteration>.pt: the averaged policy (written by a background thread)."""
        checkpoint = {
            "policy": {k: v.detach().to("cpu", copy=True) for k, v in self.policy_average.module.state_dict().items()},
            "iteration": iteration,
            "wall_time": wall_time,
            "sim_steps": self.sim_steps,
            "config": dataclasses.asdict(self.cfg),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        while len(self.pending_checkpoints) > 2 or (self.pending_checkpoints and self.pending_checkpoints[0].done()):
            self.pending_checkpoints.pop(0).result()
        path = os.path.join(self.run_dir, f"ckpt_{iteration:06d}.pt")
        self.pending_checkpoints.append(self.checkpoint_pool.submit(_save_atomic, checkpoint, path))

    def _save_training_state(self, iteration: int, wall_time: float):
        """last.pt: everything ``resume`` needs (not the replay buffer nor the simulator state)."""
        state = {
            "iteration": iteration,
            "wall_time": wall_time,
            "sim_steps": self.sim_steps,
            "config": dataclasses.asdict(self.cfg),
            "policy": self.policy.state_dict(),
            "policy_average": self.policy_average.module.state_dict(),
            "world_model": self.world_model.state_dict(),
            "critic": self.critic.state_dict(),
            "velocity_critic": self.velocity_critic.state_dict() if self.velocity_critic is not None else None,
            "optimizers": {name: opt.state_dict() for name, opt in self.optimizers.items() if opt is not None},
            "learning_rate_triggered_at": self.schedule.triggered_at,
            "curriculum": self.curriculum.state_dict(),
            "probe": self.probe.state_dict() if self.probe is not None else None,
            "skipped_updates": self.policy_trainer.skipped_updates,
        }
        _save_atomic(state, os.path.join(self.run_dir, "last.pt"))

    def _load_training_state(self, path: str):
        state = torch.load(path, map_location=self.cfg.device, weights_only=False)
        self.policy.load_state_dict(state["policy"])
        self.policy_average.module.load_state_dict(state["policy_average"])
        self.policy_average.initialized = True
        self.world_model.load_state_dict(state["world_model"])
        self.critic.load_state_dict(state["critic"])
        if self.velocity_critic is not None:
            self.velocity_critic.load_state_dict(state["velocity_critic"])
        for name, optimizer_state in state["optimizers"].items():
            optimizer = self.optimizers[name]
            learning_rates = [group["lr"] for group in optimizer.param_groups]
            optimizer.load_state_dict(optimizer_state)
            for group, learning_rate in zip(optimizer.param_groups, learning_rates, strict=True):
                if group["lr"] is not learning_rate:  # keep the device learning-rate tensors
                    learning_rate.fill_(float(group["lr"]))
                    group["lr"] = learning_rate
        self.schedule.triggered_at = state["learning_rate_triggered_at"]
        self.curriculum.load_state_dict(state["curriculum"])
        if self.probe is not None and state["probe"] is not None:
            self.probe.load_state_dict(state["probe"])
        self.policy_trainer.skipped_updates.copy_(state["skipped_updates"])
        self.start_iteration, self.wall_offset, self.sim_steps = (
            state["iteration"],
            state["wall_time"],
            state["sim_steps"],
        )
        log(f"resumed from {path} at iteration {self.start_iteration} (replay buffer and simulator start afresh)")


def _mean(values: list[float]) -> float:
    """Mean without the NaN (0 if there is nothing else)."""
    values = [value for value in values if value == value]
    return sum(values) / max(len(values), 1)


def _save_atomic(obj, path: str):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)
