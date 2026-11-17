"""V1 recent-load ascent confirmation, adapted to the final stair landing.

This qualifies terrain curriculum only. Task completion and evaluation retain
their independent three-second stop and stability contract.
"""
import torch
from .settings import METHOD


def curriculum_qualification(traversed, success, failure):
    return (traversed | success) & ~failure


def traversal_state(ages, hold, reached, root, feet, forces, gravity, yaw,
                    arm_error, failure, top_height, last_riser, stairs, dt):
    c = METHOD['curriculum']['traversal']
    inside = ((feet[..., 0] >= last_riser[:, None] + c['top_margin'])
        & (feet[..., 0] <= stairs.length - stairs.spawn_x - c['top_margin'])
        & (feet[..., 1].abs() <= stairs.width / 2 - c['top_margin']))
    bottom = feet[..., 2] - c['foot_radius']
    support = (inside & ((bottom - top_height[:, None]).abs() <= c['foot_height_tolerance'])
        & (forces[..., 2] >= c['support_force']))
    ages = torch.where(support, torch.zeros_like(ages), ages + dt)
    above = bottom >= top_height[:, None] - c['foot_height_tolerance']
    stance = ((feet[..., 0].amax(-1) - feet[..., 0].amin(-1) >= c['minimum_stance_length'])
        & (feet[..., 1].amax(-1) - feet[..., 1].amin(-1) >= c['minimum_stance_width']))
    geometry = ((inside & above & (ages <= c['top_contact_memory'])).all(-1)
        & (root[:, 0] >= last_riser + stairs.landing_margin - .15) & stance)
    heading = torch.atan2(yaw.sin(), yaw.cos()).abs()
    geometry &= ((heading <= c['traversal_heading_tolerance'])
        & (root[:, 1].abs() <= c['traversal_lateral_tolerance']))
    hold = torch.where(geometry & ~failure, hold + dt, torch.zeros_like(hold))
    tilt = torch.acos((-gravity[:, 2]).clamp(-1., 1.))
    qualified = ((hold >= c['traversal_seconds']) & (support.sum(-1) >= 2)
        & (tilt < c['traversal_max_tilt']) & (arm_error < c['traversal_arm_error']) & ~failure)
    return ages, hold, reached | qualified
