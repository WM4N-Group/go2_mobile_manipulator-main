"""Extreme rewards + zyh flat stability + source-WBC stop rewards; all explicit."""
from types import SimpleNamespace
import torch
from .settings import METHOD
from . import upstream_rewards
from .task_rules import terrain_height,flat_gate,flat_costs,foot_edge_mask,body_plane_gate,v1_motion_costs
from .core import RECOVER

WEIGHTS={**METHOD['reward_scales'],**METHOD['zyh_scales'],
    'stop_velocity':METHOD['stop_rewards']['velocity'],'stop_yaw_rate':METHOD['stop_rewards']['yaw_rate'],
    'stop_height':METHOD['stop_rewards']['height']}
ASCENDING_FACTORS={}
PROGRESS_WEIGHT=0.
SUCCESS_BONUS=METHOD['terminal_rewards']['success']
FAILURE_PENALTY=METHOD['terminal_rewards']['failure']


def moving_alignment(alignment, forward, command):
    """V1 geometry.forward_tracking_rewards: no heading income while stalled."""
    return alignment*(forward/command.clamp_min(1.e-6)).clamp(0.,1.)*(command>.05)


def terminal_terms(success, failure):
    # These are one-shot episode outcomes, NOT rates multiplied by control dt.
    return {'terminal_success':SUCCESS_BONUS*(success & ~failure).float(),
            'terminal_failure':FAILURE_PENALTY*failure.float()}


def supported_stop_mask(command, phase, landed, gate, terrain, top_height):
    """Task adaptation: zero command alone never authorizes landing rewards."""
    return ((command<=.05)&(phase>=RECOVER)&landed&(gate>0)
        & ((terrain-top_height[:,None]).abs().amax(-1)<1.e-5))


def compute_terms(env):
    data=env._robot.data;root,feet=env._local()
    forces=env._contact.data.net_forces_w[:,env.feet_sensor_ids]
    terrain=terrain_height(feet[:,:,:2],env._step_height(),env._step_counts(),env.stairs,env.is_stair)
    gate=flat_gate(feet,forces,terrain)
    delta=torch.stack((env._goal_x()-root[:,0],-root[:,1]),-1)
    _,_,yaw=env._angles();target_yaw=torch.atan2(delta[:,1],delta[:,0])
    # Wrapped target angle keeps the source yaw error in its intended local range.
    heading=torch.atan2((target_yaw-yaw).sin(),(target_yaw-yaw).cos())
    moving=env.motion.commands[:,0]>.05
    stopping=supported_stop_mask(env.motion.commands[:,0],env.route_phase,env.landing_step>=0,
        gate,terrain,env._top_height())
    view=SimpleNamespace(target_pos_rel=delta,root_states=data.root_state_w,commands=env.motion.commands[:,:3],
        target_yaw=yaw+heading,yaw=yaw,base_lin_vel=data.root_lin_vel_b,base_ang_vel=data.root_ang_vel_b,
        env_class=torch.where(gate>0,17,0),projected_gravity=data.projected_gravity_b,
        last_dof_vel=env.reward_previous_dof_vel,dof_vel=data.joint_vel[:,env.leg_ids],dt=env.step_dt,
        contact_forces=env._contact.data.net_forces_w,penalised_contact_indices=env.penalized_contact_ids,
        feet_indices=env.feet_sensor_ids,
        last_actions=env.previous_actions,actions=env.actions,torques=data.applied_torque[:,env.leg_ids],
        last_torques=env.reward_previous_torques,dof_pos=data.joint_pos[:,env.leg_ids],
        default_dof_pos=env.default_leg[None].expand(env.num_envs,-1),hip_indices=list(range(4)))
    terms={k:getattr(upstream_rewards,'_reward_'+k)(view) for k in METHOD['reward_scales'] if k!='feet_edge'}
    # Walking goals use positive command. At the stop transition the original
    # division by command cannot be used; the WBC's zero-command rewards take over.
    terms['tracking_goal_vel']=torch.where(moving,terms['tracking_goal_vel'],0.)
    direction=delta/delta.norm(dim=-1,keepdim=True).clamp_min(1.e-6)
    forward=(data.root_lin_vel_w[:,:2]*direction).sum(-1)
    terms['tracking_yaw']=moving_alignment(terms['tracking_yaw'],forward,env.motion.commands[:,0])
    terms['feet_edge']=((env.level>3)[:,None]*env.contact_filt*foot_edge_mask(
        feet,env._step_height(),env._step_counts(),env.stairs,env.is_stair)).sum(-1).float()
    terms.update(flat_costs(data.projected_gravity_b,data.root_ang_vel_b,
        data.body_lin_vel_w[:,env.feet_ids],feet,forces,terrain,gate,data.root_lin_vel_w[:,:2].norm(dim=-1)))
    # V1's overspeed gate depends on the body footprint, so flight or a dragged
    # rear foot cannot disable its cost. Posture/slip still require real support.
    body_gate=body_plane_gate(root,env._step_height(),env._step_counts(),env.stairs,env.is_stair)
    terms['flat_overspeed']=body_gate*(data.root_lin_vel_w[:,:2].norm(dim=-1)/METHOD['flat']['flat_speed_limit']-1).clamp_min(0).square()
    terms.update(v1_motion_costs(root,yaw,feet,forces,terrain,data.body_lin_vel_w[:,env.feet_ids],
        env.leg_target,env.previous_leg_target,env.previous_previous_leg_target))
    terms['arm_error']=data.joint_pos[:,env.arm_ids].square().sum(-1)
    q=data.joint_pos[:,env.leg_ids];limits=data.soft_joint_pos_limits[:,env.leg_ids]
    terms['joint_limits']=((limits[:,:,0]-q).clamp_min(0)+(q-limits[:,:,1]).clamp_min(0)).sum(-1)
    c=METHOD['stop_rewards']
    terms['stop_velocity']=torch.exp(-data.root_lin_vel_b[:,:2].square().sum(-1)/c['velocity_sigma'])*stopping
    terms['stop_yaw_rate']=torch.exp(-data.root_ang_vel_b[:,2].square()/c['yaw_sigma'])*stopping
    terms['stop_height']=torch.exp(-(root[:,2]-env._top_height()-.3).square()/c['height_sigma'])*stopping
    env.flat_surface_gate=gate
    return {k:v*WEIGHTS[k] for k,v in terms.items()}
