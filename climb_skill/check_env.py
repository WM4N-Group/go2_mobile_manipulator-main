"""Small physics/ABI/reset check, never a Climb capability evaluation."""
import argparse,json
from pathlib import Path
from bootstrap import activate,ROOT
activate()

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--report',type=Path,default=ROOT/'reports/physics-smoke.json')
    AppLauncher.add_app_launcher_args(p);args=p.parse_args()
    app=AppLauncher(args);env=None
    try:
        import torch
        from climb.config import ClimbEnvCfg
        from climb.env import ClimbEnv
        from climb.core import StairSpec
        cfg=ClimbEnvCfg();cfg.seed=42;cfg.scene.num_envs=4;cfg.sim.device=args.device or 'cuda:0'
        cfg.observation_noise_model=None;cfg.action_noise_model=None
        env=ClimbEnv(cfg);obs,_=env.reset()
        assert obs['policy'].shape==(4,531) and obs['critic'].shape==(4,564)
        assert obs['climb_context'].shape==(4,5) and obs['wbc_teacher_weight'].shape==(4,1)
        torch.testing.assert_close(obs['policy'][:,:300],obs['critic'][:,:300])
        torch.testing.assert_close(env.motion.arm,torch.zeros_like(env.motion.arm))
        import policy_contract as wbc
        origin=torch.tensor(getattr(wbc,'ARM_OBSERVATION_REFERENCE',wbc.HOME_ARM),device=env.device)
        torch.testing.assert_close(obs['policy'][:,294:300],-origin.expand(4,-1))
        assert torch.all(env.episode_length_buf==0)
        commands=env.motion.commands.clone();phase=env.phase.clone()
        repeated=env._get_observations()['policy']
        torch.testing.assert_close(repeated,env._get_observations()['policy'])
        torch.testing.assert_close(env.motion.commands,commands)
        torch.testing.assert_close(env.phase,phase)
        assert all(type(env._robot.actuators[k]).__name__=='PaceDCMotor' for k in ('hip','thigh','calf'))
        reward_checks=0
        seen={}
        original_rewards=env._get_rewards
        def checked_rewards():
            nonlocal reward_checks
            if wbc.manifest().get('policy_input_timing')=='commands_and_phase_advance_after_reward_before_next_observation':
                torch.testing.assert_close(env.motion.commands,seen['commands'],rtol=0,atol=0)
                torch.testing.assert_close(env.phase,seen['phase'],rtol=0,atol=0)
                reward_checks+=1
            return original_rewards()
        env._get_rewards=checked_rewards
        failures=0
        for _ in range(args.steps):
            seen['commands']=env.motion.commands.clone();seen['phase']=env.phase.clone()
            obs,reward,terminated,truncated,_=env.step(torch.zeros((4,12),device=env.device))
            assert torch.isfinite(obs['policy']).all() and torch.isfinite(obs['critic']).all()
            assert torch.isfinite(reward).all()
            torch.testing.assert_close(env.motion.arm,torch.zeros_like(env.motion.arm))
            failures+=int(terminated.sum())
        # A local reset must not change other environments' histories/commands/levels.
        before={k:getattr(env,k)[1:].clone() for k in ('history','level','success_hold',
            'route_phase','hold_steps','task_completed','residual_gate','context_version')}
        commands=env.motion.commands[1:].clone()
        env._reset_idx(torch.tensor([0],device=env.device))
        for k,v in before.items():torch.testing.assert_close(getattr(env,k)[1:],v)
        torch.testing.assert_close(env.motion.commands[1:],commands)
        # Synthetic terminal record tests the success-window transition, not ability.
        env.curriculum_enabled=True
        env.level[0]=0;env.stage_episodes[0]=31;env.stage_successes[0]=25
        env.success[0]=True;env.failure[0]=False;env.reset_buf[0]=True
        env.episode_length_buf[0]=50
        env._reset_idx(torch.tensor([0],device=env.device))
        assert env.level[0].item()==1
        assert env.stage_episodes[0].item()==0
        # Verify final stage is four risers of 30cm, without wrapping.
        env.level[:]=4;env.curriculum_enabled=False
        env.reset_buf[:]=False
        env._reset_idx(torch.arange(4,device=env.device))
        torch.testing.assert_close(env._top_height()[env.is_stair],torch.full_like(env._top_height()[env.is_stair],1.2))
        # Validate actual ray hits against each stage's analytic stair geometry.
        from climb.core import surface_height
        scan_checks=[]
        for stage in range(len(env.stairs.heights)):
            env.level[:]=stage
            env._reset_idx(torch.arange(4,device=env.device))
            pose=env._robot.data.root_state_w[:,:7].clone()
            pose[:,:3]=env._terrain.env_origins
            pose[:,0]+=1.713;pose[:,2]+=1.8
            pose[:,3:]=torch.tensor([1.,0.,0.,0.],device=env.device)
            env._robot.write_root_pose_to_sim(pose)
            env.sim.forward()
            env.scene.update(env.step_dt)
            env._parkour_scanner.update(env.step_dt,force_recompute=True)
            hits=env._parkour_scanner.data.ray_hits_w
            local=hits-env._terrain.env_origins[:,None,:]
            expected=surface_height(local[:,:,0],env._step_height(),env._step_counts(),env.stairs)
            torch.testing.assert_close(local[:,:,2],expected,atol=2.e-4,rtol=0)
            scan_checks.append({'height':env.stairs.heights[stage],
                'count':env.stairs.steps_by_stage[stage],'max_error':float((local[:,:,2]-expected).abs().max())})
        # Synthetic completed latch in this deliberately airborne geometry must
        # fail extended evaluation; this is not a learned-task success sample.
        env.cfg.post_success_seconds=5.
        env.task_completed[:]=True
        env.completion_step[:]=env.episode_length_buf
        env._get_dones()
        assert env.post_success_failed.all() and env.failure.all() and not env.success.any()
        report={'passed':True,'envs':4,'steps':args.steps,'actor':531,'critic':564,
            'actor_with_context':536,'critic_with_context':569,
            'post_success_loss_rejected':True,
            'wbc_schema':wbc.SCHEMA,'arm_observation_reference':origin.tolist(),
            'arm_target':[0]*6,'leg_motor':'PaceDCMotor','stage_heights':list(env.stairs.heights),
            'terrain_scan_geometry':scan_checks,'zero_action_terminal_events':failures,'local_reset_isolated':True,
            'reward_command_phase_checks':reward_checks,'initial_route_age_zero':True,
            'note':'Engineering physics/ABI check only, not learned stair ability'}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report))
    except Exception:
        import traceback;traceback.print_exc();raise
    finally:
        if env is not None:env.close()
        app.app.close()
if __name__=='__main__':main()
