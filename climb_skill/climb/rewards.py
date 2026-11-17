"""Task adaptation of Parkour goal, stumble and edge rewards; not upstream coefficients."""
import torch
from .core import goal_velocity_reward, support_edge_penalty, ASCEND, RECOVER

# Continuous rates are multiplied by control dt. Terminal bonuses are not.
WEIGHTS={
    'goal_velocity':1.5,'heading':.5,'lazy_stop':-1.,
    'vertical_velocity':-2.,'roll':-5.,'pitch':-10.,'height':1.5,
    'angular_velocity':-1.,'torque':-2.5e-6,'acceleration':-2.5e-7,
    'energy':-1.e-4,'action_rate':-.03,'action_smoothness':-.003,
    'collision':-1.,'stumble':-1.,'support_edge':-.2,'slip':-1.,
    'joint_limits':-2.,'torque_limits':-.1,'posture':-.5,'zero_arm':-.5,
    'settle_quality':2.,'stable_support':1.,
}
ASCENDING_FACTORS={'vertical_velocity':.1,'roll':.4,'pitch':.05,'height':1./15.,
    'angular_velocity':.25,'action_rate':1./3.,'action_smoothness':1./3.,
    'slip':.1,'posture':.04}
PROGRESS_WEIGHT=5.
SUCCESS_BONUS=20.
FAILURE_PENALTY=5.


def compute_terms(env):
    root,feet=env._local()
    data=env._robot.data
    ascending=env.route_phase==ASCEND
    recovering=env.route_phase>=RECOVER
    force=env._contact.data.net_forces_w[:,env.feet_sensor_ids]
    contact=force[:,:,2]>1.
    target=torch.zeros_like(root[:,:2]);target[:,0]=env._goal_x()-root[:,0];target[:,1]=-root[:,1]
    _,_,yaw=env._angles()
    desired_yaw=torch.atan2(target[:,1],target[:,0].clamp_min(.1))
    yaw_error=torch.atan2((desired_yaw-yaw).sin(),(desired_yaw-yaw).cos())
    metrics=env.metrics()
    # Once all feet reach the platform, recover world-horizontal posture and
    # standing clearance rather than following a stair edge in a local scan.
    pitch_error=torch.where(ascending,metrics['pitch_error'],metrics['pitch'].abs())
    height_error=torch.where(recovering,
        root[:,2]-env._top_height()-env.cfg.desired_base_height,metrics['height_error'])
    s=env.stability
    settling_cost=(metrics['roll']/s.roll_limit).square()+(metrics['pitch']/s.pitch_limit).square()
    settling_cost+=(height_error/s.height_error_limit).square()
    settling_cost+=(data.root_lin_vel_b.norm(dim=-1)/s.linear_speed_limit).square()
    settling_cost+=(data.root_ang_vel_b.norm(dim=-1)/s.angular_speed_limit).square()
    joints=data.joint_pos[:,env.leg_ids]
    limits=data.soft_joint_pos_limits[:,env.leg_ids]
    torque=data.applied_torque[:,env.leg_ids]
    effort=data.joint_effort_limits[:,env.leg_ids]
    terms={
        'goal_velocity':goal_velocity_reward(data.root_lin_vel_w[:,:2],target,env.motion.commands[:,0]),
        'heading':torch.exp(-yaw_error.abs()),
        'lazy_stop':((env.motion.commands[:,0]>.05)&(data.root_lin_vel_w[:,0]<.03)&(env.episode_length_buf*env.step_dt>1.)).float(),
        'vertical_velocity':data.root_lin_vel_b[:,2].square(),
        'roll':metrics['roll'].square(),
        'pitch':pitch_error.square(),
        'height':torch.exp(-height_error.square()/.01),
        'angular_velocity':data.root_ang_vel_b[:,:2].square().sum(-1),
        'torque':torque.square().sum(-1),
        'acceleration':data.joint_acc[:,env.leg_ids].square().sum(-1),
        'energy':(torque*data.joint_vel[:,env.leg_ids]).abs().sum(-1),
        'action_rate':(env.actions-env.previous_actions).square().sum(-1),
        'action_smoothness':(env.actions-2*env.previous_actions+env.older_actions).square().sum(-1),
        'collision':(env._contact.data.net_forces_w_history[:,:,env.body_sensor_ids].norm(dim=-1).amax(1)>1.).float().sum(-1),
        'stumble':(force[:,:,:2].norm(dim=-1)>4*force[:,:,2].abs().clamp_min(1.)).any(-1).float(),
        'support_edge':support_edge_penalty(feet,contact,env._step_height(),env._step_counts(),
            env.is_stair & (env.level>=2),env.stairs),
        'slip':(data.body_lin_vel_w[:,env.feet_ids,:2].square().sum(-1)*contact).sum(-1),
        'joint_limits':((limits[:,:,0]-joints).clamp_min(0)+(joints-limits[:,:,1]).clamp_min(0)).sum(-1),
        'torque_limits':((torque.abs()-.9*effort).clamp_min(0)/effort.clamp_min(1.)).sum(-1),
        'posture':(joints-env.default_leg).square().sum(-1),
        'zero_arm':data.joint_pos[:,env.arm_ids].square().sum(-1),
        'settle_quality':torch.exp(-settling_cost)*recovering,
        'stable_support':env.stable_now.float(),
    }
    return {key:value*WEIGHTS[key]*torch.where(ascending,ASCENDING_FACTORS.get(key,1.),1.)
        for key,value in terms.items()}
