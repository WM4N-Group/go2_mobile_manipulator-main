"""Count independent complete Climb episodes at a fixed height, not auto-reset events."""
import argparse
from pathlib import Path
import json
import sys
sys.path.insert(0,'/mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill')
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
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    verify_reference()
    checkpoint=args.checkpoint.resolve()
    contract=json.loads((checkpoint.parent/'params/climb_contract.json').read_text())
    spec=StairSpec(**contract['stair_spec']).validate()
    validate_climb_checkpoint(checkpoint,spec.to_dict())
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
        cfg.terrain.terrain_generator=generator(spec,args.seed)
        cfg.scene.num_envs=args.episodes*len(spec.heights);cfg.initial_stage=0;cfg.sim.device=args.device or 'cuda:0'
        cfg.observation_noise_model=None;cfg.action_noise_model=None
        env=ClimbEnv(cfg=cfg,render_mode='rgb_array' if args.video else None);raw=env
        raw.curriculum_enabled=False
        # Evaluate stairs only; flat replay columns are for training, never pad success rates.
        raw._terrain.terrain_types[:]=torch.arange(raw.num_envs,device=raw.device)%4
        raw.is_stair[:]=True
        if args.video:
            env=gym.wrappers.RecordVideo(env,video_folder=str(args.report.with_suffix(''))+'_video',
                step_trigger=lambda s:s==0,video_length=raw.max_episode_length+10,disable_logger=True)
        wrapped=RslRlVecEnvWrapper(env)
        agent=ClimbRunnerCfg();agent.device=cfg.sim.device
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=agent.device)
        runner.load(str(checkpoint),load_optimizer=False)
        policy=runner.get_inference_policy(device=agent.device)
        raw.level[:]=torch.arange(raw.num_envs,device=raw.device)//args.episodes
        # Per-environment terminal diagnostics are captured before automatic reset.
        import types
        original_reset=raw._reset_idx
        peak=torch.full((raw.num_envs,),-1.e6,device=raw.device)
        terminal={}
        def diagnostic_reset(self,env_ids):
            ids=env_ids if env_ids is not None else self._robot._ALL_INDICES
            root,feet=self._local()
            angles=self._angles()
            velocity=self._robot.data.root_lin_vel_b
            peak.maximum_(root[:,0]) if hasattr(peak,'maximum_') else peak.copy_(torch.maximum(peak,root[:,0]))
            for idx in ids.tolist():
                if idx not in terminal and bool(self.reset_buf[idx]) and int(self.episode_length_buf[idx])>0:
                    terminal[idx]={'root_local':root[idx].tolist(),'feet_local':feet[idx].tolist(),
                        'velocity_b':velocity[idx].tolist(),'rpy':[float(a[idx]) for a in angles],
                        'max_forward':float(peak[idx]),'hold_seconds':float(self.success_hold[idx])}
            original_reset(env_ids)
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
        count=sum(bool(r['success']) for r in rows)
        stage_reports=[]
        for stage in range(len(spec.heights)):
            group=rows[stage*args.episodes:(stage+1)*args.episodes]
            stage_reports.append({'stage':stage,'step_height':spec.heights[stage],
                'stair_count':spec.steps_by_stage[stage],'episodes':args.episodes,
                'successes':sum(bool(r['success']) for r in group),
                'failures':sum(bool(r.get('failure')) for r in group),
                'timeouts':sum(bool(r.get('timeout')) for r in group),
                'missing_terminal':sum(bool(r.get('missing_terminal')) for r in group)})
        report={'engine':'Isaac','checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
            'seed':args.seed,'stage':args.stage,'step_height':spec.heights[args.stage],
            'stair_count':spec.steps_by_stage[args.stage],'stair_spec':spec.to_dict(),'arm_target':[0]*6,'observation_noise':False,'action_noise':False,
            'physical_randomization':True,'episodes':raw.num_envs,'episodes_per_stage':args.episodes,'stages':stage_reports,'successes':count,
            'missing_terminal':sum(r.get('missing_terminal',False) for r in rows),'results':rows,
            'note':'One first complete episode per environment; no cherry-picking later auto-resets. Isaac only; not sim2sim acceptance.'}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(stage_reports,indent=2));print(f'CLIMB_SUCCESS={count}/{raw.num_envs}')
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:env.close()
        app.app.close()

if __name__=='__main__':main()
