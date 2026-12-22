"""Batched rotation utilities.

Conventions: quaternions are wxyz (MuJoCo); rotation matrices act on column vectors, so ``rot @ vector`` maps a
vector from the body frame to the world frame. Every function broadcasts over leading dimensions.

The 3x3 products are written elementwise (multiply + sum) instead of with the ``@`` operator: torch.compile fuses them
into its Triton kernels instead of launching one cuBLAS batched GEMV per product, and they stay exact in fp32 when TF32
matmuls are enabled.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def matmul3(matrix_a: torch.Tensor, matrix_b: torch.Tensor) -> torch.Tensor:
    """``matrix_a @ matrix_b`` for (..., 3, 3) matrices."""
    return (matrix_a.unsqueeze(-1) * matrix_b.unsqueeze(-3)).sum(-2)


def matvec3(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """``matrix @ vector`` for (..., 3, 3) matrices and (..., 3) vectors."""
    return (matrix * vector.unsqueeze(-2)).sum(-1)


def quat_to_mat(quat: torch.Tensor) -> torch.Tensor:
    """Quaternion (..., 4) wxyz, normalized here -> rotation matrix (..., 3, 3)."""
    quat = F.normalize(quat, dim=-1)
    w, x, y, z = quat.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(quat.shape[:-1] + (3, 3))  # fmt: skip


def mat_to_quat(rot: torch.Tensor) -> torch.Tensor:
    """Rotation matrix (..., 3, 3) -> unit quaternion (..., 4) wxyz with w >= 0.

    Robust everywhere: the four candidate formulas are computed and the one with the largest diagonal term is kept.
    """
    m00, m01, m02 = rot[..., 0, 0], rot[..., 0, 1], rot[..., 0, 2]
    m10, m11, m12 = rot[..., 1, 0], rot[..., 1, 1], rot[..., 1, 2]
    m20, m21, m22 = rot[..., 2, 0], rot[..., 2, 1], rot[..., 2, 2]
    qw = torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=1e-10)) / 2
    qx = torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=1e-10)) / 2
    qy = torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=1e-10)) / 2
    qz = torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=1e-10)) / 2
    candidates = torch.stack(
        (
            torch.stack((qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)), -1),
            torch.stack(((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)), -1),
            torch.stack(((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)), -1),
            torch.stack(((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1),
        ),
        dim=-2,
    )
    best = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    quat = torch.gather(candidates, -2, best[..., None, None].expand(best.shape + (1, 4))).squeeze(-2)
    quat = F.normalize(quat, dim=-1)
    return quat * torch.where(quat[..., :1] < 0, -1.0, 1.0)


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula for unit axes (..., 3) and angles (...) -> rotation matrices (..., 3, 3)."""
    x, y, z = axis.unbind(-1)
    cos, sin = torch.cos(angle), torch.sin(angle)
    one_minus_cos = 1 - cos
    return torch.stack(
        (
            cos + x * x * one_minus_cos, x * y * one_minus_cos - z * sin, x * z * one_minus_cos + y * sin,
            y * x * one_minus_cos + z * sin, cos + y * y * one_minus_cos, y * z * one_minus_cos - x * sin,
            z * x * one_minus_cos - y * sin, z * y * one_minus_cos + x * sin, cos + z * z * one_minus_cos,
        ),
        dim=-1,
    ).reshape(angle.shape + (3, 3))  # fmt: skip


def skew(vector: torch.Tensor) -> torch.Tensor:
    """Cross-product matrix (..., 3, 3) of (..., 3) vectors: ``skew(a) @ b = a x b``."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(vector.shape[:-1] + (3, 3))


def so3_exp(rotvec: torch.Tensor) -> torch.Tensor:
    """Rotation vector (..., 3) -> rotation matrix (..., 3, 3), smooth at zero (Taylor expansion below 1e-4 rad)."""
    angle_sq = (rotvec * rotvec).sum(-1, keepdim=True)
    angle = torch.sqrt(angle_sq + 1e-12)
    small = angle_sq < 1e-8
    sin_term = torch.where(small, 1 - angle_sq / 6, torch.sin(angle) / angle)
    cos_term = torch.where(small, 0.5 - angle_sq / 24, (1 - torch.cos(angle)) / (angle_sq + 1e-12))
    cross = skew(rotvec)
    identity = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand(cross.shape)
    return identity + sin_term[..., None] * cross + cos_term[..., None] * matmul3(cross, cross)


def quat_to_rotvec(quat: torch.Tensor) -> torch.Tensor:
    """Unit quaternion (..., 4) wxyz -> rotation vector (..., 3) with angle in [0, pi]."""
    quat = quat * torch.where(quat[..., :1] < 0, -1.0, 1.0)
    vector_part = quat[..., 1:]
    sin_half = torch.linalg.norm(vector_part, dim=-1, keepdim=True)
    half_angle = torch.atan2(sin_half, quat[..., :1])
    scale = torch.where(
        sin_half < 1e-6, 2.0 / torch.clamp(quat[..., :1], min=1e-6), 2 * half_angle / (sin_half + 1e-12)
    )
    return vector_part * scale


def so3_log(rot: torch.Tensor) -> torch.Tensor:
    """Rotation matrix (..., 3, 3) -> rotation vector (..., 3), through the quaternion (stable near 0 and pi)."""
    return quat_to_rotvec(mat_to_quat(rot))


def rot_angle_sq(rot_a: torch.Tensor, rot_b: torch.Tensor) -> torch.Tensor:
    """Squared geodesic angle (...) between rotations (..., 3, 3), differentiable (acos of the clamped trace)."""
    trace = (rot_a * rot_b).sum((-1, -2))  # trace(rot_a^T rot_b)
    cos = torch.clamp((trace - 1) / 2, -1 + 1e-6, 1 - 1e-6)
    return torch.acos(cos) ** 2


def heading_angle(rot: torch.Tensor) -> torch.Tensor:
    """(...) heading of ``rot`` (..., 3, 3) [rad]: the angle of ``yaw_mat``."""
    return torch.atan2(rot[..., 1, 0] - rot[..., 0, 1], rot[..., 0, 0] + rot[..., 1, 1])


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """``angle`` wrapped to (-pi, pi] [rad]."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def yaw_mat(rot: torch.Tensor) -> torch.Tensor:
    """Heading rotation (..., 3, 3) of ``rot``: its twist about the world z axis (swing-twist decomposition).

    yaw = atan2(R10 - R01, R00 + R11). For an upright body this is the heading of the projected x axis, but it stays
    defined when the x axis is vertical (crawling, lying: ~10 % of the R1 frames). It degenerates only for a half turn
    about a horizontal axis.
    """
    cos_unnormalized = rot[..., 0, 0] + rot[..., 1, 1]
    sin_unnormalized = rot[..., 1, 0] - rot[..., 0, 1]
    norm = torch.sqrt(cos_unnormalized * cos_unnormalized + sin_unnormalized * sin_unnormalized + 1e-9)
    cos, sin = cos_unnormalized / norm, sin_unnormalized / norm
    zero, one = torch.zeros_like(cos), torch.ones_like(cos)
    return torch.stack((cos, -sin, zero, sin, cos, zero, zero, zero, one), -1).reshape(rot.shape[:-2] + (3, 3))


def mat_to_6d(rot: torch.Tensor) -> torch.Tensor:
    """Continuous 6D representation (..., 6): the first two columns of the matrix, row-major flattened."""
    return rot[..., :, :2].reshape(rot.shape[:-2] + (6,))


def quat_slerp(quat_0: torch.Tensor, quat_1: torch.Tensor, fraction: torch.Tensor) -> torch.Tensor:
    """Spherical interpolation between unit quaternions (..., 4) at ``fraction`` (...) in [0, 1], shortest arc."""
    dot = (quat_0 * quat_1).sum(-1, keepdim=True)
    quat_1 = torch.where(dot < 0, -quat_1, quat_1)
    dot = dot.abs().clamp(max=1.0)
    angle = torch.acos(dot)
    sin = torch.sin(angle)
    fraction = fraction[..., None]
    weight_0 = torch.where(sin < 1e-6, 1 - fraction, torch.sin((1 - fraction) * angle) / (sin + 1e-12))
    weight_1 = torch.where(sin < 1e-6, fraction, torch.sin(fraction * angle) / (sin + 1e-12))
    return F.normalize(weight_0 * quat_0 + weight_1 * quat_1, dim=-1)
