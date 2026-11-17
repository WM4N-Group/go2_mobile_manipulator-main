"""Pinned Go2 Field rewards, with an explicit GO2-PIPER data adapter."""
from types import SimpleNamespace
import torch
from . import upstream_rewards
from .field_core import FIELD

WEIGHTS=FIELD['reward_scales']
ASCENDING_FACTORS={}
PROGRESS_WEIGHT=SUCCESS_BONUS=FAILURE_PENALTY=0.


def compute_terms(env):
    data=env._robot.data
    view=SimpleNamespace(
        cfg=SimpleNamespace(rewards=SimpleNamespace(tracking_sigma=FIELD['tracking_sigma'],
            soft_torque_limit=FIELD['soft_torque_limit']),
            commands=SimpleNamespace(lin_cmd_cutoff=FIELD['lin_cmd_cutoff'],ang_cmd_cutoff=FIELD['ang_cmd_cutoff'])),
        commands=env.motion.commands[:,:3],base_lin_vel=data.root_lin_vel_b,
        root_states=data.root_state_w,base_ang_vel=data.root_ang_vel_b,
        torques=data.applied_torque[:,env.leg_ids],dof_pos=data.joint_pos[:,env.leg_ids],
        default_dof_pos=env.default_leg[None,:].expand(env.num_envs,-1),dof_error_named_indices=list(range(4)),
        contact_forces=env._contact.data.net_forces_w,
        penalised_contact_indices=env.field_contact_ids,
        substep_torques=env.substep_torques,substep_dof_vel=env.substep_dof_vel,
        substep_exceed_dof_pos_limits=env.substep_exceed_dof_pos_limits,
        torque_limits=data.joint_effort_limits[:,env.leg_ids].unsqueeze(1),
    )
    terms={name:getattr(upstream_rewards,'_reward_'+name)(view)*weight
        for name,weight in WEIGHTS.items() if name!='penetrate_depth'}
    penetration,passed_depth=env.edge_penetration()
    # Upstream divides weighted episode sums by its dt-scaled reward scale,
    # leaving sum(raw_penetration), NOT its time integral.
    env.penetration_step_sum+=penetration
    env.passed_obstacle_depth=passed_depth
    terms['penetrate_depth']=penetration*WEIGHTS['penetrate_depth']
    return terms
