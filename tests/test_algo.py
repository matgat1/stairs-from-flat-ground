"""Training algorithm pieces: imagination objectives, reset curriculum, replay buffer, mirror, optimizer, schedule."""

import contextlib
import dataclasses

import pytest
import torch
from conftest import DEVICE, random_state

from stairs_from_flat_ground.algo.cuda_graph import WARMUP_CALLS, GraphedStep
from stairs_from_flat_ground.algo.imagination import actor_objective, clip_end_masks, gae_targets
from stairs_from_flat_ground.algo.mirror import Mirror
from stairs_from_flat_ground.algo.optim import LearningRateSchedule, MuonAdam
from stairs_from_flat_ground.algo.replay_buffer import ReplayBuffer
from stairs_from_flat_ground.algo.reset_curriculum import ResetCurriculum, ResetCurriculumCfg
from stairs_from_flat_ground.core.rotations import matvec3
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.sim.environment import Transition


# ---------------------------------------------------------------------------------------------------- imagination
def test_actor_objective():
    """J = sum_t gamma^t c_t r_t + gamma^H c_H V, c_t = prod_{k<t} (1 - d_k), against a plain loop."""
    horizon, batch, gamma = 6, 5, 0.9
    reward, termination, value = torch.rand(horizon, batch), torch.rand(horizon, batch) * 0.3, torch.rand(batch)
    objective, alive_before, survival = actor_objective(reward, termination, value, gamma)
    expected, alive = torch.zeros(batch), torch.ones(batch)
    for step in range(horizon):
        torch.testing.assert_close(alive_before[step], alive)
        expected = expected + gamma**step * alive * reward[step]
        alive = alive * (1 - termination[step])
    expected = expected + gamma**horizon * alive * value
    torch.testing.assert_close(objective, expected)
    torch.testing.assert_close(survival, alive)
    # A certain termination at step 2: no reward after it, no bootstrap
    termination = torch.zeros(horizon, batch)
    termination[2] = 1
    objective, _, survival = actor_objective(torch.ones(horizon, batch), termination, torch.full((batch,), 100.0), 1.0)
    torch.testing.assert_close(objective, torch.full((batch,), 3.0))
    assert torch.equal(survival, torch.zeros(batch))


def test_gae_targets():
    horizon, batch, gamma = 5, 4, 0.9
    value, reward = torch.rand(horizon + 1, batch), torch.rand(horizon, batch)
    termination = torch.zeros(horizon, batch)
    # lambda 1: discounted returns bootstrapped with the last value
    returns, target = [], value[-1]
    for step in range(horizon - 1, -1, -1):
        target = reward[step] + gamma * target
        returns.append(target)
    torch.testing.assert_close(gae_targets(value, reward, termination, gamma, 1.0), torch.stack(returns[::-1]))
    # lambda 0: one-step TD targets
    torch.testing.assert_close(gae_targets(value, reward, termination, gamma, 0.0), reward + gamma * value[1:])
    # A termination cuts the bootstrap
    termination[-1] = 1
    torch.testing.assert_close(gae_targets(value, reward, termination, gamma, 0.0)[-1], reward[-1])


def test_clip_end_masks():
    """Rollouts of 4 steps starting 2 frames before their clip end, at it, and far from it."""
    first_frame, clip_end = torch.tensor([8, 10, 0]), torch.tensor([10, 10, 100])
    clip_ended, padding = clip_end_masks(first_frame, clip_end, 4)
    assert clip_ended[:, 0].tolist() == [0, 1, 1, 1] and padding[:, 0].tolist() == [0, 0, 1, 1]
    assert clip_ended[:, 1].tolist() == [1, 1, 1, 1] and padding[:, 1].tolist() == [1, 1, 1, 1]
    assert clip_ended[:, 2].tolist() == [0, 0, 0, 0] and padding[:, 2].tolist() == [0, 0, 0, 0]


# ---------------------------------------------------------------------------------------------------- reset curriculum
def _curriculum(r1, **cfg) -> ResetCurriculum:
    return ResetCurriculum(r1.motion, 0.99, ResetCurriculumCfg(**cfg), DEVICE)


def test_curriculum_shares(r1):
    curriculum = _curriculum(r1)
    advance = torch.tensor(True, device=DEVICE)
    probabilities = curriculum.bin_probabilities(advance)
    torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0, device=DEVICE))
    assert torch.allclose(probabilities, probabilities[0])  # nothing learned yet: uniform
    with pytest.raises(AssertionError):
        ResetCurriculumCfg(uniform_share=0.6)


def test_curriculum_favors_low_returns(r1):
    curriculum = _curriculum(r1, failure_share=0.0)
    hard = r1.motion.num_bins // 2
    curriculum.bin_return.fill_(0.9 * curriculum.max_return)
    curriculum.bin_return[hard] = 0.1 * curriculum.max_return
    probabilities = curriculum.bin_probabilities(torch.tensor(True, device=DEVICE))
    assert probabilities.argmax() == hard
    num_bins = r1.motion.num_bins
    assert probabilities[hard] > 0.5 / num_bins + 0.39  # uniform share + almost all of the return share


def test_curriculum_failures_move_one_bin_earlier(r1):
    """An episode that failed in a bin sends the failure share to the bin before it (in the same clip)."""
    motion, curriculum = r1.motion, _curriculum(r1)
    failing_bin = int((motion.bin_clip[1:] == motion.bin_clip[:-1]).nonzero()[0]) + 1  # a bin with a predecessor
    num_envs = 4
    ended = torch.ones(num_envs, dtype=torch.bool, device=DEVICE)
    last_frame = torch.full((num_envs,), int(motion.bin_start[failing_bin]), device=DEVICE)
    zeros = torch.zeros(num_envs, device=DEVICE)
    curriculum.update(
        ended, torch.zeros(num_envs, dtype=torch.long, device=DEVICE), last_frame, ended, zeros, zeros,
        torch.ones(num_envs, device=DEVICE),
    )  # fmt: skip
    assert curriculum.bin_failure[failing_bin] > 0
    probabilities = curriculum.bin_probabilities(torch.tensor(False, device=DEVICE))
    assert probabilities.argmax() == failing_bin - 1
    assert probabilities[failing_bin - 1] > 0.3


def test_curriculum_sampled_frames(r1):
    motion, curriculum = r1.motion, _curriculum(r1)
    frames, bins = curriculum.sample_frames(4096, torch.tensor(True, device=DEVICE))
    assert (frames >= motion.bin_start[bins]).all() and (frames < motion.bin_start[bins] + 50).all()
    assert (frames < motion.clip_end[motion.bin_clip[bins]]).all()  # at least one step before the clip end
    curriculum.set_focus(torch.nn.functional.one_hot(torch.tensor(3, device=DEVICE), motion.num_bins).float(), 1.0)
    _, bins = curriculum.sample_frames(256, torch.tensor(True, device=DEVICE))
    assert (bins == 3).all()


# ---------------------------------------------------------------------------------------------------- replay buffer
NUM_JOINTS, NUM_WORLDS, CAPACITY, EPISODE = 3, 4, 16, 7


def _state(step: int) -> State:
    """State of every world at ``step``: base x = step, base y = world index."""
    state = random_state(NUM_WORLDS, NUM_JOINTS)
    state.base_pos = torch.stack(
        (torch.full((NUM_WORLDS,), float(step), device=DEVICE), torch.arange(NUM_WORLDS, device=DEVICE).float(),
         torch.zeros(NUM_WORLDS, device=DEVICE)), -1,
    )  # fmt: skip
    return state


def _filled_buffer(num_steps: int) -> ReplayBuffer:
    """Episodes of EPISODE steps (the last one cut); world 0 is also cut at step 3 (a push)."""
    buffer = ReplayBuffer(CAPACITY, NUM_WORLDS, NUM_JOINTS, 2, False, DEVICE)
    for step in range(num_steps):
        done = torch.full((NUM_WORLDS,), step % EPISODE == EPISODE - 1, device=DEVICE)
        cut = done.clone()
        cut[0] |= step == 3
        buffer.add(Transition(
            state=_state(step), action=torch.zeros(NUM_WORLDS, NUM_JOINTS, device=DEVICE),
            previous_action=torch.zeros(NUM_WORLDS, NUM_JOINTS, device=DEVICE),
            frame=torch.full((NUM_WORLDS,), step, device=DEVICE), next_state=_state(step + 1),
            reward=torch.zeros(NUM_WORLDS, device=DEVICE), terminated=done, done=done,
            episode_step=torch.full((NUM_WORLDS,), step % EPISODE, dtype=torch.int32, device=DEVICE),
            xi=torch.zeros(NUM_WORLDS, 2, device=DEVICE), cut=cut,
        ))  # fmt: skip
        buffer.advance_host()
    return buffer


def test_replay_sim_context_precision():
    """xi is stored in fp16 and sampled in fp32, within 0.05 %."""
    buffer = _filled_buffer(CAPACITY)
    xi = torch.rand(NUM_WORLDS, 2, device=DEVICE) + 0.5
    buffer.data["xi"].copy_(xi)
    sampled = buffer.sample_starts(64, 3, 0, 1)
    assert sampled.xi.dtype == torch.float32
    torch.testing.assert_close(sampled.xi, xi[:1].expand(64, -1), rtol=5e-4, atol=0)


@pytest.mark.skipif(DEVICE == "cpu", reason="CUDA graphs")
def test_graphed_step_outputs():
    """Each call returns its own values, also when the graph has been replayed since (not the graph's tensors,
    overwritten by every replay)."""

    class FakeSimulator:
        @contextlib.contextmanager
        def graph_capture(self, graph):
            with torch.cuda.graph(graph):
                yield {}

    counter = torch.zeros((), device=DEVICE)
    step = GraphedStep(FakeSimulator(), lambda: {"count": counter.add_(1) * 1.0}, "test", log=lambda message: None)
    outputs = [step()["count"] for _ in range(WARMUP_CALLS + 4)]
    assert [output.item() for output in outputs] == list(range(1, WARMUP_CALLS + 5))


def test_replay_windows():
    """Windows are consecutive steps of one world among the stored ones; a step is valid until a cut."""
    buffer = _filled_buffer(24)  # 8 .. 23 stored
    assert buffer.is_full
    windows = buffer.sample_windows(512, 5)
    step = windows.state[..., 0]  # base x = step
    assert (step >= 8).all() and (step <= 23).all()
    assert torch.equal(step - step[:, :1], torch.arange(5, device=DEVICE).float().expand_as(step))
    assert torch.equal(windows.next_state[..., 0], step + 1)
    world = windows.state[:, 0, 1].long()
    assert (windows.state[..., 1] == world.unsqueeze(-1)).all()
    is_cut = (step.long() % EPISODE == EPISODE - 1) | ((world.unsqueeze(-1) == 0) & (step == 3))
    expected_valid = torch.cumprod(torch.cat((torch.ones(512, 1, device=DEVICE), 1 - is_cut[:, :-1].float()), -1), -1)
    assert torch.equal(windows.valid, expected_valid)


def test_replay_starts_and_histories():
    """Start histories stay inside the episode (and the buffer): the first state is repeated before it."""
    buffer = _filled_buffer(24)
    starts = buffer.sample_starts(512, 4, 1, 3)
    start_step = starts.state[:, 0]
    assert ((starts.state[:, 1] >= 1) & (starts.state[:, 1] < 3)).all()
    history_step = starts.history_state[..., 0]
    episode_start = torch.maximum(start_step - start_step.long() % EPISODE, torch.tensor(8.0, device=DEVICE))
    expected = torch.maximum(
        start_step.unsqueeze(-1) - torch.arange(3, -1, -1, device=DEVICE), episode_start.unsqueeze(-1)
    )
    assert torch.equal(history_step, expected)
    assert torch.equal(starts.frame.float(), start_step)


# ---------------------------------------------------------------------------------------------------- mirror
@pytest.mark.parametrize("name", ["r1"])
def test_mirror(name):
    """Involution on states, joints and xi; the mirrored robot's bodies are the reflected bodies of the other side."""
    from conftest import build_setup

    setup = build_setup(name)
    mirror = Mirror(setup.robot, setup.layout, DEVICE)
    state = random_state(64, setup.robot.num_joints)
    state.joint_pos = 0.3 * state.joint_pos
    torch.testing.assert_close(mirror.state(mirror.state(state)).flatten(), state.flatten())
    xi = torch.randn(64, setup.layout.dim, device=DEVICE)
    assert torch.equal(mirror.xi(mirror.xi(xi)), xi)
    bodies, mirrored = setup.kinematics.forward(state), setup.kinematics.forward(mirror.state(state))
    names = list(setup.robot.tracked_bodies)
    partner = [names.index(setup.robot.mirror_partner(n)) for n in names]
    reflection = torch.tensor([1.0, -1.0, 1.0], device=DEVICE)
    torch.testing.assert_close(mirrored.pos, bodies.pos[:, partner] * reflection, atol=5e-3, rtol=0)


# ---------------------------------------------------------------------------------------------------- optimizer
def _regression_model():
    model = torch.nn.Module()
    model.network = torch.nn.Sequential(
        torch.nn.Linear(4, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
    ).to(DEVICE)
    return model


def test_muon_adam_learns_and_skips():
    model = _regression_model()
    optimizer = MuonAdam(model, [model.network], 3e-3, (0.9, 0.999))
    assert len(optimizer.muon.param_groups[0]["params"]) == 1  # the hidden 32 x 32 weight only
    x = torch.randn(256, 4, device=DEVICE)
    y = matvec3(torch.eye(3, device=DEVICE).expand(256, 3, 3), x[:, :3]).sum(-1, keepdim=True)

    def loss():
        return ((model.network(x) - y) ** 2).mean()

    ok, initial = torch.tensor(True, device=DEVICE), float(loss())
    for _ in range(100):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step(ok=ok)
    assert float(loss()) < 0.2 * initial
    before = [p.detach().clone() for p in model.parameters()]
    optimizer.zero_grad()
    loss().backward()
    optimizer.step(ok=torch.tensor(False, device=DEVICE))
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before, strict=True))


def test_learning_rate_schedule():
    schedule = LearningRateSchedule(base=1.0, decay_iterations=100, policy_multiplier=4.0, trigger_return=0.75,
                                    trigger_deadline=50, ramp_iterations=10)  # fmt: skip
    assert schedule.base_rate(0) == pytest.approx(1.0) and schedule.base_rate(100) == pytest.approx(0.03)
    assert schedule.base_rate(50) == pytest.approx(0.03 + 0.97 * 0.5)
    assert schedule.policy_multiplier_at(20) == 4.0
    assert schedule.maybe_trigger(20, 0.5) is None
    assert schedule.maybe_trigger(30, 0.8) is not None  # the training return reached the trigger
    assert schedule.policy_multiplier_at(35) == pytest.approx(2.5) and schedule.policy_multiplier_at(40) == 1.0
    late = dataclasses.replace(schedule, triggered_at=None)
    assert late.maybe_trigger(50, 0.1) is not None  # the deadline came


def test_bounded_value():
    from stairs_from_flat_ground.algo.policy_trainer import _bounded

    value = torch.tensor([-1.0, 5.0, 100.0])
    assert _bounded(value, None) is value
    assert torch.equal(_bounded(value, 10.0), torch.tensor([-1.0, 5.0, 10.0]))
