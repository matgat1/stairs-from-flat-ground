"""Networks: world-model integration, policy interfaces, normalizers, critic."""

import torch
from conftest import DEVICE, random_state

from stairs_from_flat_ground.core.rotations import matmul3, so3_exp
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.models.critic import Critic
from stairs_from_flat_ground.models.layers import NEVER_FREEZE, RunningNormalizer, tied_copy
from stairs_from_flat_ground.models.policy import GOAL_JOINT_POS_OFFSET, Policy, ReferenceSkip
from stairs_from_flat_ground.models.world_model import WorldModel, state_difference

NUM_JOINTS = 6


def _world_model(**kwargs) -> WorldModel:
    return WorldModel(NUM_JOINTS, 4, use_previous_action=True, hidden=(64, 64), autocast_dtype=None, **kwargs).to(
        DEVICE
    )


def _next_state(state: State) -> State:
    """A plausible next state: small changes of every component."""
    change = random_state(state.joint_pos.shape[0], NUM_JOINTS)
    return State(
        base_pos=state.base_pos + 0.01 * change.base_pos,
        base_rot=matmul3(state.base_rot, so3_exp(0.01 * change.base_ang_vel)),
        base_lin_vel=state.base_lin_vel + 0.1 * change.base_lin_vel,
        base_ang_vel=state.base_ang_vel + 0.1 * change.base_ang_vel,
        joint_pos=state.joint_pos + 0.01 * change.joint_pos,
        joint_vel=state.joint_vel + 0.1 * change.joint_vel,
    )


def test_world_model_integrates_its_targets():
    """integrate(state, targets(state, next state)) = next state: the targets are what the network must predict."""
    model = _world_model()
    state = random_state(32, NUM_JOINTS)
    next_state = _next_state(state)
    rebuilt = model.integrate(state, model.targets(state, next_state))
    torch.testing.assert_close(rebuilt.flatten(), next_state.flatten(), atol=1e-4, rtol=0)
    torch.testing.assert_close(
        state_difference(next_state, rebuilt), torch.zeros(32, model.output_dim, device=DEVICE), atol=1e-4, rtol=0
    )


def test_untrained_world_model_drifts():
    """Zero output at initialization: velocities unchanged, positions follow them for one control step."""
    model = _world_model()
    state = random_state(32, NUM_JOINTS)
    action, xi = torch.randn(32, NUM_JOINTS, device=DEVICE), torch.randn(32, 4, device=DEVICE)
    predicted = model.step(state, action, action, xi)
    torch.testing.assert_close(predicted.base_lin_vel, state.base_lin_vel)
    torch.testing.assert_close(predicted.joint_vel, state.joint_vel)
    torch.testing.assert_close(predicted.joint_pos, state.joint_pos + model.control_dt * state.joint_vel)
    torch.testing.assert_close(predicted.base_pos, state.base_pos + model.control_dt * state.base_lin_vel)
    assert model.inputs(state, action, action, xi).shape[-1] == model.input_dim


def _policy(**kwargs) -> Policy:
    return Policy(30, 40, NUM_JOINTS, history_length=3, encoder_hidden=(32,), decoder_hidden=(32,),
                  autocast_dtype=None, **kwargs).to(DEVICE)  # fmt: skip


def test_reference_skip():
    """With the decoder at zero, the action makes the PD controller track the next reference joint positions."""
    skip = ReferenceSkip(tuple(range(NUM_JOINTS)), tuple(0.5 for _ in range(NUM_JOINTS)))
    policy = _policy(reference_skip=skip)
    with torch.no_grad():
        policy.decoder[-1].weight.zero_()
    goal = torch.randn(8, 40, device=DEVICE)
    action = policy(torch.randn(8, 3, 30, device=DEVICE), goal)
    reference = goal[:, GOAL_JOINT_POS_OFFSET : GOAL_JOINT_POS_OFFSET + NUM_JOINTS]
    torch.testing.assert_close(action, (reference - torch.arange(NUM_JOINTS, device=DEVICE)) / 0.5)


def test_velocity_interface():
    """Frozen decoder: the gradient reaches the velocity encoder, not the decoder weights; mixed batches pick the
    encoder per row."""
    policy = _policy(velocity_encoder_hidden=(16,), command_scale=(1.0, 0.5, 1.5))
    history, command, goal = (
        torch.randn(8, 3, 30, device=DEVICE),
        torch.randn(8, 3, device=DEVICE),
        torch.randn(8, 40, device=DEVICE),
    )
    action, latent = policy.forward_velocity(history, command, frozen_decoder=True)
    assert latent.abs().max() <= 1
    action.sum().backward()
    assert all(p.grad is None for p in policy.decoder.parameters())
    assert all(p.grad is not None for p in policy.velocity_encoder.parameters())
    is_velocity = torch.arange(8, device=DEVICE) < 4
    mixed = policy.forward_mixed(history, goal, command, is_velocity)
    torch.testing.assert_close(mixed[:4], policy.forward_velocity(history, command)[0][:4])
    torch.testing.assert_close(mixed[4:], policy(history, goal)[4:])


def test_tied_decoder():
    """The tied copy gives the policy's actions, also after an in-place update, and keeps its gradients to itself."""
    policy = _policy(velocity_encoder_hidden=(16,), command_scale=(1.0, 0.5, 1.5))
    decoder = tied_copy(policy.decoder)
    history, command = torch.randn(8, 3, 30, device=DEVICE), torch.randn(8, 3, device=DEVICE)
    with torch.no_grad():
        for parameter in policy.decoder.parameters():
            parameter.add_(0.1)
    expected, _ = policy.forward_velocity(history, command)
    action, _ = policy.forward_velocity(history, command, decoder=decoder)
    torch.testing.assert_close(action, expected)
    action.square().sum().backward()
    tied_gradients = [p.grad for p in decoder.parameters()]
    assert all(p.grad is None for p in policy.decoder.parameters())
    assert all(p.grad is not None for p in policy.velocity_encoder.parameters())
    expected.square().sum().backward()
    for parameter, tied_gradient in zip(policy.decoder.parameters(), tied_gradients, strict=True):
        torch.testing.assert_close(tied_gradient, parameter.grad)


def test_running_normalizer():
    normalizer = RunningNormalizer(3, max_count=1000).to(DEVICE)
    batches = [torch.randn(300, 3, device=DEVICE) * 2 + 1 for _ in range(3)]
    for batch in batches:
        normalizer.update(batch)
    data = torch.cat(batches)
    torch.testing.assert_close(normalizer.mean, data.mean(0), atol=1e-5, rtol=0)
    torch.testing.assert_close(normalizer.var, data.var(0, unbiased=False), atol=1e-4, rtol=0)
    normalizer.update(torch.randn(300, 3, device=DEVICE) + 10)  # 1200 > max_count: frozen after this one
    frozen_mean = normalizer.mean.clone()
    normalizer.update(torch.randn(300, 3, device=DEVICE) + 100)
    assert torch.equal(normalizer.mean, frozen_mean)
    assert RunningNormalizer(3, max_count=NEVER_FREEZE).max_count == float("inf")


def test_critic():
    critic = Critic(10, autocast_dtype=None).to(DEVICE)
    values = critic(torch.randn(5, 7, 10, device=DEVICE))
    assert values.shape == (5, 7)
