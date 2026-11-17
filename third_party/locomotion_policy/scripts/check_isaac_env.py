"""Isaac physics smoke: asset/ABI/reset/observation purity, before spending PPO time."""
import argparse
import json
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--task',choices=['Go2-Piper-Standard-Flat-v0','Go2-Piper-Standard-Rough-v0'],required=True)
p.add_argument('--num-envs',type=int,default=8)
p.add_argument('--steps',type=int,default=200)
p.add_argument('--report',type=Path,default=Path('reports/isaac_smoke.json'))
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
app=AppLauncher(args)
try:
    import gymnasium as gym
    import torch
    import math
    from pxr import PhysxSchema, UsdPhysics
    import policy_contract as spec
    import locomanipulation_teleop_isaaclab.tasks
    from isaaclab_tasks.utils import parse_env_cfg
    cfg=parse_env_cfg(args.task,device=args.device,num_envs=args.num_envs)
    env=gym.make(args.task,cfg=cfg)
    obs,_=env.reset()
    raw=env.unwrapped
    initial_episode_ages=raw.episode_length_buf.clone()
    assert torch.all((initial_episode_ages>=0)&(initial_episode_ages<raw.max_episode_length))
    if args.num_envs>1:
        assert torch.unique(initial_episode_ages).numel()>1, 'Whole-batch reset must spread episode ages'
    assert obs['policy'].shape==(args.num_envs,300)
    assert obs['critic'].shape==(args.num_envs,333)
    torch.testing.assert_close(obs['critic'][:,:300],obs['policy'])
    # The privileged tail must reflect the live simulator, in the old ABI order.
    torch.testing.assert_close(obs['critic'][:,324:327],raw._robot.data.root_lin_vel_b)
    torch.testing.assert_close(obs['critic'][:,328],raw.terrain_pitch())
    assert set(raw._robot.actuators)=={'hip','thigh','calf','arm'}
    assert raw._robot.actuators['calf'].cfg.velocity_limit==15.7
    before={name:getattr(raw.motion,name).clone() for name in ('arm','elapsed','commands')}
    first=raw._get_observations()['policy'].clone()
    second=raw._get_observations()['policy'].clone()
    torch.testing.assert_close(first,second)
    for name,value in before.items():torch.testing.assert_close(getattr(raw.motion,name),value)
    torch.testing.assert_close(first[:,294:300],raw._robot.data.joint_pos[:,raw.arm_ids])
    # Verify the properties applied on the actual spawned bodies, not just cfg.
    rigid_properties={}
    expected_properties={
        'disable_gravity':('GetDisableGravityAttr',False),
        'retain_accelerations':('GetRetainAccelerationsAttr',False),
        'linear_damping':('GetLinearDampingAttr',0.),
        'angular_damping':('GetAngularDampingAttr',0.),
        'max_linear_velocity':('GetMaxLinearVelocityAttr',1000.),
        'max_angular_velocity':('GetMaxAngularVelocityAttr',1000.),
        'max_depenetration_velocity':('GetMaxDepenetrationVelocityAttr',1.),
    }
    for prim in raw.scene.stage.Traverse():
        if str(prim.GetPath()).startswith('/World/envs/env_0/Robot/') and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api=PhysxSchema.PhysxRigidBodyAPI(prim)
            values={key:getattr(api,getter)().Get() for key,(getter,_) in expected_properties.items()}
            for key,(_,expected) in expected_properties.items():
                assert values[key] is not None and math.isclose(values[key],expected,rel_tol=1e-6,abs_tol=1e-7),(prim.GetPath(),key,values[key])
            rigid_properties[str(prim.GetPath())]=values
    assert rigid_properties, 'No spawned rigid bodies were checked'
    reward_checks=0
    original_rewards=raw._get_rewards
    seen_commands=raw.motion.commands.clone()
    seen_phase=raw.phase.clone()
    def checked_rewards():
        global reward_checks
        torch.testing.assert_close(raw.motion.commands,seen_commands,rtol=0,atol=0)
        torch.testing.assert_close(raw.phase,seen_phase,rtol=0,atol=0)
        reward_checks+=1
        return original_rewards()
    raw._get_rewards=checked_rewards
    failures=0
    actor_noise_seen=False
    action_noise_seen=False
    for _ in range(args.steps):
        clean=raw._get_observations()['policy']
        seen_commands=clean[:,249:254].clone()
        seen_phase=raw.phase.clone()
        obs,reward,terminated,truncated,_=env.step(torch.zeros((args.num_envs,12),device=raw.device))
        assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
        assert torch.isfinite(obs['critic']).all()
        if cfg.observation_noise_model:
            actor_noise_seen |= not torch.equal(obs['policy'],obs['critic'][:,:300])
        if cfg.action_noise_model:
            action_noise_seen |= bool(torch.any(raw.actions != 0))
        failures+=int(terminated.sum().item())
    if cfg.observation_noise_model and args.steps:
        assert actor_noise_seen, 'Actor noise must not be copied into the critic'
    if cfg.action_noise_model and args.steps:
        assert action_noise_seen, 'Action noise must reach the actuator command path'
    if args.num_envs>1:
        before=raw.motion.commands[1:].clone()
        raw._reset_idx(torch.tensor([0],device=raw.device))
        torch.testing.assert_close(raw.motion.commands[1:],before)
        assert raw.episode_length_buf[0]==0, 'Partial reset must start the reset episode at zero'
    raw._reset_idx(raw._robot._ALL_INDICES)
    assert torch.all((raw.episode_length_buf>=0)&(raw.episode_length_buf<raw.max_episode_length))
    if args.num_envs>1:
        assert torch.unique(raw.episode_length_buf).numel()>1
    report=dict(task=args.task,num_envs=args.num_envs,steps=args.steps,
        active_joints=raw._robot.joint_names,zero_action_terminations=failures,
        actor_shape=list(obs['policy'].shape),critic_shape=list(obs['critic'].shape),
        leg_actuators={name:type(raw._robot.actuators[name]).__name__ for name in ('hip','thigh','calf')},
        calf_velocity_limit=raw._robot.actuators['calf'].cfg.velocity_limit,
        schema=spec.SCHEMA,command_schedule=spec.LEGACY_COMMAND_SCHEDULE,
        initial_episode_ages=initial_episode_ages.tolist(),
        reward_command_and_phase_checks=reward_checks,
        spawned_rigid_body_properties=rigid_properties,
        terrain_curriculum=cfg.terrain.terrain_generator.curriculum if cfg.terrain.terrain_type=='generator' else None,
        randomization_terms=list(cfg.events.to_dict()),
        observation_noise_std=cfg.observation_noise_model.noise_cfg.std if cfg.observation_noise_model else None,
        observation_bias_std=cfg.observation_noise_model.bias_noise_cfg.std if cfg.observation_noise_model else None,
        action_noise_std=cfg.action_noise_model.noise_cfg.std if cfg.action_noise_model else None,
        action_bias_std=cfg.action_noise_model.bias_noise_cfg.std if cfg.action_noise_model else None,
        passed=True,note='Physics/interface smoke only; zero actions are not a trained locomotion policy')
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    env.close()
except Exception:
    # Kit shutdown can suppress a pending traceback; print it before closing.
    traceback.print_exc()
    raise
finally:
    app.app.close()
