"""Fresh physics, motor/observation timing, and task dependency checks."""
import argparse,json
from pathlib import Path
from bootstrap import activate,ROOT
activate()

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-from',type=Path,required=True)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--report',type=Path,required=True)
    AppLauncher.add_app_launcher_args(p);args=p.parse_args();app=AppLauncher(args);env=None
    try:
        import torch
        from climb.config import ClimbEnvCfg,ClimbRunnerCfg
        from climb.env import ClimbEnv
        from climb.policy import WbcTerrainActorCritic
        from climb.contract import validate_wbc_checkpoint,verify_reference,sha256
        import policy_contract as wbc
        verify_reference();source=validate_wbc_checkpoint(args.init_from)
        cfg=ClimbEnvCfg();cfg.scene.num_envs=8;cfg.sim.device=args.device or 'cuda:0'
        cfg.random_initial_stage=False;cfg.observation_noise_model=None;cfg.action_noise_model=None
        env=ClimbEnv(cfg);obs,_=env.reset()
        amp_state,_=env._amp_snapshot()
        for i,leg in enumerate(('FL','FR','RL','RR')):
            for j,joint in enumerate(('hip','thigh','calf')):
                idx=env._robot.find_joints(f'{leg}_{joint}_joint')[0][0]
                torch.testing.assert_close(amp_state[:,3*i+j],env._robot.data.joint_pos[:,idx])
        assert set(obs)=={'policy','critic'}
        assert obs['policy'].shape==(8,531) and obs['critic'].shape==(8,564)
        torch.testing.assert_close(obs['policy'][:,:300],obs['critic'][:,:300])
        agent=ClimbRunnerCfg()
        net=WbcTerrainActorCritic(obs,agent.obs_groups,12,actor_hidden_dims=agent.policy.actor_hidden_dims,
            critic_hidden_dims=agent.policy.critic_hidden_dims).to(env.device)
        net.initialize_from_wbc(torch.load(args.init_from,map_location=env.device,weights_only=False)['model_state_dict'])
        with torch.no_grad():
            torch.testing.assert_close(net.act_inference(obs),net.actor.base(obs['policy'][:,:300]),rtol=0,atol=0)
        assert all(type(env._robot.actuators[k]).__name__=='PaceDCMotor' for k in ('hip','thigh','calf'))
        seen={};checks=0;original_reward=env._get_rewards
        def checked_rewards():
            nonlocal checks
            torch.testing.assert_close(env.motion.commands,seen['commands'],rtol=0,atol=0)
            torch.testing.assert_close(env.phase,seen['phase'],rtol=0,atol=0)
            assert env.substep_count==4
            assert env.substep_torques.shape==(8,4,12)
            reward=original_reward();checks+=1
            assert set(env.episode_metrics)==set(__import__('climb.rewards',fromlist=['WEIGHTS']).WEIGHTS)
            assert env.extras['amp_transition']['before'].shape==(8,30)
            assert env.extras['amp_transition']['after'].shape==(8,30)
            return reward
        env._get_rewards=checked_rewards
        for step in range(args.steps):
            # Exercise the real timeout/reset/record/curriculum path as well.
            if step==args.steps-2:env.episode_length_buf[0]=env.max_episode_length-1
            seen['commands']=env.motion.commands.clone();seen['phase']=env.phase.clone()
            with torch.no_grad():obs,reward,_,_,_=env.step(net.act_inference(obs))
            assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
            torch.testing.assert_close(env.motion.arm,torch.zeros_like(env.motion.arm))
        assert len(env.records)>0,'Timeout/reset path was not exercised'
        # Same states, with huge synthetic contact force and impossible scanner
        # ground height: these must not reintroduce WBC contact/clearance dones.
        base_failure=env.failure.clone()
        force=env._contact.data.net_forces_w_history;old_force=force.clone()
        force.fill_(1000.)
        ground=env.ground_height;env.ground_height=lambda:torch.full((8,),1.e3,device=env.device)
        env._get_dones()
        torch.testing.assert_close(env.failure,base_failure)
        env.ground_height=ground;force.copy_(old_force)
        report={'engineering_only':True,'passed':True,'steps':args.steps,'num_envs':8,
            'source_checkpoint_sha256':source['sha256'],'source_manifest_sha256':sha256(ROOT/'SHA256.json'),
            'actor_input':531,'critic_input':564,'extra_phase_or_gate_input':False,
            'initial_action_equal_to_source':True,'all_network_parameters_trainable':all(v.requires_grad for v in net.parameters()),
            'motor':'PaceDCMotor','wbc_contract':wbc.manifest(),
            'physics_substeps_per_reward':4,'command_phase_timing_checks':checks,
            'amp_transition_shapes':{k:list(v.shape) for k,v in env.extras['amp_transition'].items()},
            'amp_leg_order_checked_against_robot_joint_names':True,
            'timeout_reset_curriculum_path_checked':True,
            'inherited_contact_and_clearance_dones_absent':True,
            'arm_target':[0]*6,'capability_validated':False}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report))
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:env.close()
        app.app.close()
if __name__=='__main__':main()
