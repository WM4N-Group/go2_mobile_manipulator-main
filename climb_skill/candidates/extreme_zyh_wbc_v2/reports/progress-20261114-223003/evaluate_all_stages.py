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
        cfg.scene.num_envs=args.episodes*len(spec.heights);cfg.initial_stage=0;cfg.sim.device=args.device or 'cuda:0'
        cfg.observation_noise_model=None;cfg.action_noise_model=None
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
        raw._terrain.terrain_types[:]=torch.arange(raw.num_envs,device=raw.device)%4
        raw.is_stair[:]=True
        if args.video:
            env=gym.wrappers.RecordVideo(env,video_folder=str(args.report.with_suffix(''))+'_video',
                step_trigger=lambda s:s==0,video_length=raw.max_episode_length+10,disable_logger=True)
        wrapped=RslRlVecEnvWrapper(env)
        agent=ClimbRunnerCfg();agent.device=cfg.sim.device
        agent.configure_stability(stability)
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=agent.device)
        runner.load(str(checkpoint),load_optimizer=False)
        policy=runner.get_inference_policy(device=agent.device)
        raw.level[:]=torch.arange(raw.num_envs,device=raw.device)//args.episodes
        import types
        peak=torch.full((raw.num_envs,),-1.e6,device=raw.device)
        terminal={}
        base_reset=raw._reset_idx
        def diagnostic_reset(self,env_ids):
            ids=self._robot._ALL_INDICES if env_ids is None else env_ids
            root,feet=self._local()
            angles=self._angles()
            for idx in ids.tolist():
                if idx not in terminal and bool(self.reset_buf[idx]) and int(self.episode_length_buf[idx])>0:
                    terminal[idx]={'root_local':root[idx].tolist(),'feet_local':feet[idx].tolist(),
                        'velocity_b':self._robot.data.root_lin_vel_b[idx].tolist(),
                        'rpy':[float(a[idx]) for a in angles],
                        'max_forward':float(peak[idx]),'hold_seconds':float(self.success_hold[idx])}
            base_reset(env_ids)
        raw._reset_idx=types.MethodType(diagnostic_reset,raw)
        obs,_=wrapped.reset()
        completed={}
        for _ in range(raw.max_episode_length+2):
            with torch.inference_mode():
                peak.copy_(torch.maximum(peak,raw._local()[0][:,0]))
                obs,_,_,_=wrapped.step(policy(obs))
            for row in raw.records:
                if row['env'] not in completed: completed[row['env']]=dict(row)
            if len(completed)==raw.num_envs:break
        rows=[completed.get(i,{'env':i,'success':False,'missing_terminal':True}) for i in range(raw.num_envs)]
        for row in rows:row.update(terminal.get(row['env'],{}))
        stages=[]
        for stage in range(len(spec.heights)):
            group=rows[stage*args.episodes:(stage+1)*args.episodes]
            stages.append({'stage':stage,'step_height':spec.heights[stage],
                'stair_count':spec.steps_by_stage[stage],'episodes':args.episodes,
                'successes':sum(bool(r.get('success')) for r in group),
                'strict_completions':sum(bool(r.get('strict_completed')) for r in group),
                'failures':sum(bool(r.get('failure')) for r in group),
                'timeouts':sum(bool(r.get('timeout')) for r in group),
                'missing_terminal':sum(bool(r.get('missing_terminal')) for r in group)})
        count=sum(bool(r['success']) for r in rows)
        report={'engine':'Isaac','evaluation_protocol':'go2-piper-climb-eval-recovery-v1','checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
            'seed':args.seed,'stages':stages,'episodes_per_stage':args.episodes,
            'stair_spec':spec.to_dict(),'arm_target':[0]*6,'observation_noise':False,'action_noise':False,
            'physical_randomization':True,'episodes':raw.num_envs,'successes':count,
            'post_success_seconds':args.post_success_seconds,
            'strict_completions':sum(bool(r.get('strict_completed')) for r in rows),
            'post_success_failures':sum(bool(r.get('post_success_failed')) for r in rows),
            'missing_terminal':sum(r.get('missing_terminal',False) for r in rows),'results':rows,
            'note':'One first complete episode per environment; no cherry-picking later auto-resets. Isaac only; not sim2sim acceptance.'}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(f'CLIMB_SUCCESS={count}/{raw.num_envs}')
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:env.close()
        app.app.close()

if __name__=='__main__':main()
