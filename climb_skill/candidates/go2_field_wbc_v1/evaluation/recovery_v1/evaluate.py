"""Count independent complete Climb episodes at a fixed height, not auto-reset events."""
import argparse
import math
from pathlib import Path
import json
import sys
import types
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recovery import RecoveryMonitor, RecoverySpec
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
    p.add_argument('--recovery-seconds',type=float,default=2.)
    p.add_argument('--recovery-stable-seconds',type=float,default=1.)
    p.add_argument('--post-success-seconds',type=float,default=5.,
        help='Monitor the same episode after strict completion; allow bounded recovery')
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    recovery_spec=RecoverySpec(args.post_success_seconds,args.recovery_seconds,
        args.recovery_stable_seconds).validate()
    verify_reference()
    checkpoint=args.checkpoint.resolve()
    contract=json.loads((checkpoint.parent/'params/climb_contract.json').read_text())
    spec=StairSpec(**contract['stair_spec']).validate()
    stability=contract.get('stability_spec',{})
    validate_climb_checkpoint(checkpoint,spec.to_dict(),stability)
    if not math.isfinite(args.post_success_seconds) or args.post_success_seconds<0:
        p.error('Post-success duration must be finite and nonnegative')
    if args.episodes<1 or not 0<=args.stage<len(spec.heights):p.error('Invalid episodes/stage')
    if args.report.exists():p.error('Report exists; choose a new output path')
    args.enable_cameras=args.enable_cameras or args.video
    app=AppLauncher(args);env=None;env_module=None;source_completion=None
    try:
        import torch
        import gymnasium as gym
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from climb.config import ClimbEnvCfg,ClimbRunnerCfg
        from climb.env import ClimbEnv
        import climb.env as env_module
        from climb.terrain import generator
        cfg=ClimbEnvCfg();cfg.stair_spec=spec.to_dict();cfg.seed=args.seed
        cfg.stability_spec=stability;cfg.post_success_seconds=args.post_success_seconds
        cfg.terrain.terrain_generator=generator(spec,args.seed)
        cfg.scene.num_envs=args.episodes;cfg.initial_stage=args.stage;cfg.sim.device=args.device or 'cuda:0'
        cfg.observation_noise_model=None;cfg.action_noise_model=None
        env=ClimbEnv(cfg=cfg,render_mode='rgb_array' if args.video else None);raw=env
        raw.curriculum_enabled=False
        # Evaluate stairs only; flat replay columns are for training, never pad success rates.
        raw._terrain.terrain_types[:]=torch.arange(args.episodes,device=raw.device)%4
        raw.is_stair[:]=True
        monitor=RecoveryMonitor(raw.num_envs,raw.device,raw.step_dt,recovery_spec)
        source_completion=env_module.completion_state
        env_module.completion_state=monitor.advance
        terminal_recovery={}
        original_reset=raw._reset_idx
        def recorded_reset(self,env_ids):
            ids=self._robot._ALL_INDICES if env_ids is None else env_ids
            for idx in ids.tolist():
                if idx not in terminal_recovery and bool(self.reset_buf[idx]) and int(self.episode_length_buf[idx])>0:
                    terminal_recovery[idx]=monitor.snapshot(idx)
            original_reset(env_ids)
            monitor.reset(ids)
        raw._reset_idx=types.MethodType(recorded_reset,raw)
        for name,term in zip(raw.event_manager._mode_term_names.get('interval',[]),
                             raw.event_manager._mode_term_cfgs.get('interval',[])):
            if name=='push_robot':
                def observed_push(environment,env_ids,_function=term.func,**params):
                    result=_function(environment,env_ids,**params)
                    ids=environment._robot._ALL_INDICES if env_ids is None else env_ids
                    monitor.notify_push(ids,environment.episode_length_buf,details=params)
                    return result
                term.func=observed_push
        if args.video:
            env=gym.wrappers.RecordVideo(env,video_folder=str(args.report.with_suffix(''))+'_video',
                step_trigger=lambda s:s==0,video_length=raw.max_episode_length+10,disable_logger=True)
        wrapped=RslRlVecEnvWrapper(env)
        agent=ClimbRunnerCfg();agent.device=cfg.sim.device
        agent.configure_stability(stability)
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=agent.device)
        runner.load(str(checkpoint),load_optimizer=False)
        policy=runner.get_inference_policy(device=agent.device)
        obs,_=wrapped.reset()
        if args.video:
            root=raw._robot.data.root_pos_w[0].tolist()
            raw.sim.set_camera_view(eye=[root[0]+1.8,root[1]-4.6,root[2]+1.6],
                target=[root[0]+1.8,root[1],root[2]+.6])
        completed={}
        for _ in range(raw.max_episode_length+2):
            with torch.inference_mode():obs,_,_,_=wrapped.step(policy(obs))
            for row in raw.records:
                if row['env'] not in completed: completed[row['env']]=dict(row)
            if len(completed)==args.episodes:break
        rows=[completed.get(i,{'env':i,'success':False,'missing_terminal':True}) for i in range(args.episodes)]
        for row in rows:row['recovery']=terminal_recovery.get(row['env'],{})
        count=sum(bool(r['success']) for r in rows)
        report={'evaluation_protocol':'go2-piper-climb-eval-recovery-v1',
            'recovery_settings':recovery_spec.__dict__,
            'evaluation_source_sha256':{'evaluate.py':sha256(__file__),
                'recovery.py':sha256(Path(__file__).with_name('recovery.py'))},
            'episodes_with_push_after_completion':sum(r['recovery'].get('pushes_after_completion',0)>0 for r in rows),
            'successful_recoveries':sum(r['recovery'].get('successful_recoveries',0) for r in rows),
            'recovery_deadline_failures':sum(r['recovery'].get('recovery_deadline_failures',0) for r in rows),
            'engine':'Isaac','checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
            'seed':args.seed,'stage':args.stage,'step_height':spec.heights[args.stage],
            'stair_count':spec.steps_by_stage[args.stage],'stair_spec':spec.to_dict(),'arm_target':[0]*6,'observation_noise':False,'action_noise':False,
            'physical_randomization':True,'episodes':args.episodes,'successes':count,
            'post_success_seconds':args.post_success_seconds,
            'hard_failures':sum(bool(r['recovery'].get('hard_failure')) for r in rows),
            'strict_completions':sum(bool(r.get('strict_completed')) for r in rows),
            'post_success_failures':sum(bool(r.get('post_success_failed')) for r in rows),
            'missing_terminal':sum(r.get('missing_terminal',False) for r in rows),'results':rows,
            'note':'Initial source-defined 3-second completion, then 5-second monitor. Pushes or instability allow at most 2 seconds to confirm 1 continuous second stable; values in recovery_settings are authoritative. Hard failures remain immediate. First complete episode per environment; physical randomization including push preserved. Evaluation-only protocol; training contract unchanged. Isaac development check, not sim2sim acceptance.'}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(f'CLIMB_SUCCESS={count}/{args.episodes}')
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:env.close()
        if env_module is not None and source_completion is not None:
            env_module.completion_state=source_completion
        app.app.close()

if __name__=='__main__':main()
