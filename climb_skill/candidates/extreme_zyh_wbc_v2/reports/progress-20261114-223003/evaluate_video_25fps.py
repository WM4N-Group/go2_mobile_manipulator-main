"""Count independent complete Climb episodes at a fixed height, not auto-reset events."""
import argparse
import math
from pathlib import Path
import json
import sys
sys.path.insert(0,'/mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/extreme_zyh_wbc_v2')
from bootstrap import activate,ROOT
activate()
from climb.core import StairSpec
from climb.contract import verify_reference,validate_climb_checkpoint,sha256


def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=32)
    p.add_argument('--stage',type=int,default=2)
    p.add_argument('--seed',type=int,default=10001)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--video',action='store_true')
    p.add_argument('--post-success-seconds',type=float,default=5.,
        help='Monitor after platform completion with recovery V1 (2s deadline, 1s confirmation)')
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    verify_reference()
    checkpoint=args.checkpoint.resolve()
    contract=json.loads((checkpoint.parent/'params/climb_contract.json').read_text())
    spec=StairSpec(**contract['stair_spec']).validate()
    stability=contract.get('stability_spec',{})
    validate_climb_checkpoint(checkpoint,spec.to_dict(),stability)
    if not math.isfinite(args.post_success_seconds) or args.post_success_seconds<=0:
        p.error('Recovery monitor duration must be finite and positive')
    if args.episodes<1 or not 0<=args.stage<len(spec.heights):p.error('Invalid episodes/stage')
    if args.report.exists():p.error('Report exists; choose a new output path')
    args.enable_cameras=args.enable_cameras or args.video
    app=AppLauncher(args);env=None
    try:
        import torch
        import gymnasium as gym
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from climb.config import ClimbEnvCfg,ClimbRunnerCfg
        from climb.env import ClimbEnv
        from climb.terrain import generator
        cfg=ClimbEnvCfg();cfg.stair_spec=spec.to_dict();cfg.seed=args.seed
        cfg.stability_spec=stability;cfg.post_success_seconds=args.post_success_seconds
        cfg.terrain.terrain_generator=generator(spec,args.seed)
        cfg.random_initial_stage=False
        cfg.scene.num_envs=args.episodes;cfg.initial_stage=args.stage;cfg.sim.device=args.device or 'cuda:0'
        cfg.observation_noise_model=None;cfg.action_noise_model=None
        cfg.viewer.resolution=(960,540)
        cfg.sim.render_interval=400000  # render explicitly at capture time; physics stays 200 Hz
        # Allocation capacities only, for the single robot beside ongoing training.
        # Solver, time steps, contacts/materials and motor/PD remain unchanged.
        small_buffers={'gpu_max_rigid_contact_count':2**17,'gpu_max_rigid_patch_count':2**15,
            'gpu_found_lost_pairs_capacity':2**18,'gpu_found_lost_aggregate_pairs_capacity':2**18,
            'gpu_total_aggregate_pairs_capacity':2**18,'gpu_collision_stack_size':2**24,
            'gpu_heap_capacity':2**24,'gpu_temp_buffer_capacity':2**22,
            'gpu_max_soft_body_contacts':2**12,'gpu_max_particle_contacts':2**12}
        for name,value in small_buffers.items():setattr(cfg.sim.physx,name,value)
        env=ClimbEnv(cfg=cfg,render_mode='rgb_array' if args.video else None);raw=env
        raw.curriculum_enabled=False
        from evaluation.recovery_v1.recovery import RecoveryMonitor, RecoverySpec
        import climb.env as env_module
        monitor=RecoveryMonitor(raw.num_envs,raw.device,raw.step_dt,RecoverySpec(monitor_seconds=args.post_success_seconds))
        env_module.completion_state=monitor.advance
        original_reset=raw._reset_idx
        def monitored_reset(env_ids):
            original_reset(env_ids)
            monitor.reset(raw._robot._ALL_INDICES if env_ids is None else env_ids)
        raw._reset_idx=monitored_reset
        for event_name,term in zip(raw.event_manager._mode_term_names.get('interval',[]),raw.event_manager._mode_term_cfgs.get('interval',[])):
            if event_name=='push_robot':
                def observed_push(environment,env_ids,_function=term.func,**params):
                    value=_function(environment,env_ids,**params)
                    monitor.notify_push(environment._robot._ALL_INDICES if env_ids is None else env_ids,environment.episode_length_buf,details=params)
                    return value
                term.func=observed_push
        # Evaluate stairs only; flat replay columns are for training, never pad success rates.
        raw._terrain.terrain_types[:]=torch.arange(args.episodes,device=raw.device)%4
        raw.is_stair[:]=True
        if args.video:
            class HalfRateVideo(gym.wrappers.RecordVideo):
                def _capture_frame(self):
                    if self.step_id%2==0:super()._capture_frame()
            env=HalfRateVideo(env,fps=25,video_folder=str(args.report.with_suffix(''))+'_video',
                step_trigger=lambda s:s==0,video_length=raw.max_episode_length+10,disable_logger=True)
        wrapped=RslRlVecEnvWrapper(env)
        agent=ClimbRunnerCfg();agent.device=cfg.sim.device
        agent.configure_stability(stability)
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=agent.device)
        runner.load(str(checkpoint),load_optimizer=False)
        policy=runner.get_inference_policy(device=agent.device)
        cfg_eye=None
        obs,_=wrapped.reset()
        rootpos=raw._robot.data.root_pos_w[0].detach().cpu().tolist()
        raw.sim.set_camera_view(eye=[rootpos[0]+1.8,rootpos[1]-4.6,rootpos[2]+1.6],
            target=[rootpos[0]+1.8,rootpos[1],rootpos[2]+.5])
        trace=[]
        completed={}
        for step in range(raw.max_episode_length+2):
            if step%250==0:print(f'VIDEO_STEP={step}/{raw.max_episode_length}',flush=True)
            with torch.inference_mode():
                if step%5==0 and 0 not in completed:
                    rootpos,feet=raw._local()
                    rpy=raw._angles()
                    trace.append({'time':step*raw.step_dt,'root_local':rootpos[0].tolist(),
                        'feet_local':feet[0].tolist(),'rpy':[float(a[0]) for a in rpy],
                        'velocity_b':raw._robot.data.root_lin_vel_b[0].tolist(),
                        'angular_velocity_b':raw._robot.data.root_ang_vel_b[0].tolist(),
                        'command':raw.motion.commands[0].tolist(),
                        'phase':int(raw.route_phase[0]),'stable':bool(raw.stable_now[0]),
                        'wbc_flat_mask':float(obs['wbc_flat_mask'][0,0])})
                obs,_,_,_=wrapped.step(policy(obs))
            for row in raw.records:
                if row['env'] not in completed: completed[row['env']]=dict(row)
            if len(completed)==args.episodes:break
        rows=[completed.get(i,{'env':i,'success':False,'missing_terminal':True}) for i in range(args.episodes)]
        count=sum(bool(r['success']) for r in rows)
        report={'engine':'Isaac','evaluation_protocol':'go2-piper-climb-eval-recovery-v1','checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
            'seed':args.seed,'stage':args.stage,'step_height':spec.heights[args.stage],
            'stair_count':spec.steps_by_stage[args.stage],'stair_spec':spec.to_dict(),'arm_target':[0]*6,'observation_noise':False,'action_noise':False,
            'physical_randomization':True,'gpu_allocation_capacities':small_buffers,'episodes':args.episodes,'successes':count,
            'post_success_seconds':args.post_success_seconds,
            'strict_completions':sum(bool(r.get('strict_completed')) for r in rows),
            'post_success_failures':sum(bool(r.get('post_success_failed')) for r in rows),
            'missing_terminal':sum(r.get('missing_terminal',False) for r in rows),'results':rows,
            'note':'One first complete episode per environment; no cherry-picking later auto-resets. Isaac only; not sim2sim acceptance.'}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        args.report.with_suffix('.trace.json').write_text(json.dumps(trace)+'\n')
        print(f'CLIMB_SUCCESS={count}/{args.episodes}')
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:env.close()
        app.app.close()

if __name__=='__main__':main()
