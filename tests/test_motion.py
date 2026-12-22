"""Reference motion library: clip layout, reference states and bodies, reset bins, future frames."""

import torch
from conftest import DEVICE

from stairs_from_flat_ground.motion.library import BIN_FRAMES, CONTROL_DT


def test_clip_layout(r1):
    motion = r1.motion
    assert motion.num_clips == len(motion.clip_names) > 1
    assert motion.clip_start[0] == 0 and motion.num_frames == int(motion.clip_length.sum())
    assert torch.equal(motion.clip_end, motion.clip_start + motion.clip_length - 1)
    assert torch.equal(motion.clip_start[1:], motion.clip_end[:-1] + 1)  # clips are contiguous
    frames = torch.arange(motion.num_frames, device=DEVICE)
    clip = motion.clip_of_frame
    assert torch.equal(motion.clip_end_of(frames), motion.clip_end[clip])
    assert ((frames >= motion.clip_start[clip]) & (frames <= motion.clip_end[clip])).all()


def test_reference_bodies_follow_the_reference_states(r1):
    """The body tables are the forward kinematics of the reference states."""
    motion = r1.motion
    frames = torch.arange(0, motion.num_frames, 17, device=DEVICE)
    bodies = r1.kinematics.forward(motion.reference_state(frames))
    torch.testing.assert_close(motion.body_pos[frames], bodies.pos, atol=1e-5, rtol=0)
    torch.testing.assert_close(motion.body_rot[frames], bodies.rot, atol=1e-5, rtol=0)
    torch.testing.assert_close(motion.body_lin_vel[frames], bodies.lin_vel, atol=1e-4, rtol=0)


def test_reference_velocities_are_the_motion_derivatives(r1):
    """Base and joint velocities match finite differences of the positions inside the clips (50 Hz)."""
    motion = r1.motion
    frames = torch.arange(motion.num_frames - 2, device=DEVICE) + 1
    inside = (frames > motion.clip_start[motion.clip_of_frame[frames]]) & (frames < motion.clip_end_of(frames))
    frames = frames[inside]
    base_speed = (motion.base_pos[frames + 1] - motion.base_pos[frames - 1]) / (2 * CONTROL_DT)
    assert (base_speed - motion.base_lin_vel[frames]).abs().median() < 1e-3
    joint_speed = (motion.joint_pos[frames + 1] - motion.joint_pos[frames - 1]) / (2 * CONTROL_DT)
    within_limit = joint_speed.abs() < 0.9 * motion.joint_vel.abs().max(0).values  # the bounded speeds are clipped
    assert ((joint_speed - motion.joint_vel[frames]).abs()[within_limit]).median() < 1e-3


def test_reset_bins(r1):
    """Bins of at most 1 s, inside one clip, covering every frame; frame_bin is their inverse."""
    motion = r1.motion
    for bin_index in range(motion.num_bins):
        clip = motion.bin_clip[bin_index]
        start = motion.bin_start[bin_index]
        assert motion.clip_start[clip] <= start <= motion.clip_end[clip]
        frames = (motion.frame_bin == bin_index).nonzero().flatten()
        assert frames.numel() <= BIN_FRAMES + 1 and frames[0] == start
        assert (motion.clip_of_frame[frames] == clip).all()
    assert torch.equal(motion.frame_bin.unique(), torch.arange(motion.num_bins, device=DEVICE))


def test_future_frames(r1):
    motion = r1.motion
    frames = torch.arange(0, motion.num_frames, 7, device=DEVICE)
    clip_end = motion.clip_end_of(frames).unsqueeze(-1)
    step = torch.arange(10, device=DEVICE)
    assert torch.equal(motion.future_frames(frames, 10), torch.minimum(frames[:, None] + 1 + step, clip_end))
    assert torch.equal(motion.future_frames(frames, 10, 5), torch.minimum(frames[:, None] + 1 + 5 * step, clip_end))


def test_reference_foot_contact(r1):
    """Contact labels are 0 / 1, and every clip has stance frames."""
    contact = r1.motion.reference_foot_contact
    assert set(contact.unique().tolist()) <= {0.0, 1.0}
    for clip in range(r1.motion.num_clips):
        assert contact[r1.motion.clip_of_frame == clip].max() == 1
