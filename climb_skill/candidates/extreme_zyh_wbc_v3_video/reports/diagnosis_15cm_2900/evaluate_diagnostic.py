"""Count independent complete Climb episodes at a fixed height, not auto-reset events."""
import argparse
import math
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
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
    if args.video and args.episodes!=1:p.error('Video records one complete episode; run batch evaluation separately')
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
        if args.video:
            cfg.viewer.resolution=(960,540)
            cfg.sim.render_interval=400000  # Explicit capture at 25fps; physics remains 200Hz
        # Diagnostic hooks collect first episodes only, never optimize the policy.
        original_dones=ClimbEnv._get_dones
        original_rewards=ClimbEnv._get_rewards
        audit={}
        def diagnosed_dones(self):
            result=original_dones(self)
            if not audit:
                audit.update(max_x=torch.full((self.num_envs,),-100.,device=self.device),
                    min_foot_x=torch.full((self.num_envs,),-100.,device=self.device),
                    top_steps=torch.zeros(self.num_envs,device=self.device),
                    condition_counts={},rewards={},reward_steps=torch.zeros(self.num_envs,device=self.device),
                    max_traversal_hold=torch.zeros(self.num_envs,device=self.device))
            active=self.total_episodes==0
            root,feet=self._local();data=self._robot.data
            audit['max_x']=torch.where(active,torch.maximum(audit['max_x'],root[:,0]),audit['max_x'])
            audit['min_foot_x']=torch.where(active,torch.maximum(audit['min_foot_x'],feet[:,:,0].amin(-1)),audit['min_foot_x'])
            audit['max_traversal_hold']=torch.where(active,torch.maximum(audit['max_traversal_hold'],self.traversal_hold),audit['max_traversal_hold'])
            top=(feet[:,:,0]>self._last_riser()[:,None]+.06).all(-1)&active
            audit['top_steps']+=top.float()
            c=__import__('climb.settings',fromlist=['METHOD']).METHOD['curriculum']['traversal']
            support=self._contact.data.net_forces_w[:,self.feet_sensor_ids,2]>=8.
            checks={'stance_width':feet[:,:,1].amax(-1)-feet[:,:,1].amin(-1)>=c['minimum_stance_width'],
                'stance_length':feet[:,:,0].amax(-1)-feet[:,:,0].amin(-1)>=c['minimum_stance_length'],
                'recent_load':(self.traversal_contact_age<=c['top_contact_memory']).all(-1),
                'foot_height':(feet[:,:,2]-.02>=self._top_height()[:,None]-.035).all(-1),
                'root_finish':root[:,0]>=self._last_riser()+.5,
                'heading':self._angles()[2].abs()<=c['traversal_heading_tolerance'],
                'lateral':root[:,1].abs()<=c['traversal_lateral_tolerance'],
                'tilt':torch.acos((-data.projected_gravity_b[:,2]).clamp(-1,1))<.3,
                'support':support.sum(-1)>=2,
                'strict_posture':(data.joint_pos[:,self.leg_ids]-self.default_leg).square().mean(-1).sqrt()<self.stability.leg_posture_rms_limit}
            for k,v in checks.items():
                audit['condition_counts'].setdefault(k,torch.zeros(self.num_envs,device=self.device))
                audit['condition_counts'][k]+=(top&v).float()
            return result
        def diagnosed_rewards(self):
            active=self.total_episodes==0
            from climb.rewards import compute_terms
            terms=compute_terms(self)
            root,feet=self._local()
            phases={'approach':root[:,0]<1.4,'stairs':(root[:,0]>=1.4)&(self.route_phase<2),
                'stop':self.route_phase>=2}
            for phase,mask in phases.items():
                selected=(mask&active).float()
                key=phase+'/steps'
                audit['rewards'].setdefault(key,torch.zeros(self.num_envs,device=self.device))
                audit['rewards'][key]+=selected
                for k,v in terms.items():
                    key=phase+'/'+k
                    audit['rewards'].setdefault(key,torch.zeros(self.num_envs,device=self.device))
                    audit['rewards'][key]+=selected*v
            return original_rewards(self)
        ClimbEnv._get_dones=diagnosed_dones;ClimbEnv._get_rewards=diagnosed_rewards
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
            class EpisodeVideo(gym.wrappers.RecordVideo):
                def _capture_frame(self):
                    # Do not append the automatic next-episode reset frame.
                    if self.step_id%2==0 and int(raw.total_episodes[0])==0:
                        super()._capture_frame()
            env=EpisodeVideo(env,fps=25,video_folder=str(args.report.with_suffix(''))+'_video',
                step_trigger=lambda s:s==0,video_length=raw.max_episode_length+10,disable_logger=True)
        wrapped=RslRlVecEnvWrapper(env)
        agent=ClimbRunnerCfg();agent.device=cfg.sim.device
        agent.configure_stability(stability)
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=agent.device)
        runner.load(str(checkpoint),load_optimizer=False)
        policy=runner.get_inference_policy(device=agent.device)
        obs,_=wrapped.reset()
        if args.video:
            origin=raw._terrain.env_origins[0].detach().cpu().tolist()
            center=spec.approach+(spec.steps_by_stage[args.stage]-1)*spec.tread_depth/2
            raw.sim.set_camera_view(eye=[origin[0]+center-1.,origin[1]-5.,origin[2]+2.4],
                target=[origin[0]+center,origin[1],origin[2]+.5])
        completed={}
        for _ in range(raw.max_episode_length+2):
            with torch.inference_mode():obs,_,_,_=wrapped.step(policy(obs))
            for row in raw.records:
                if row['env'] not in completed: completed[row['env']]=dict(row)
            if len(completed)==args.episodes:break
        rows=[completed.get(i,{'env':i,'success':False,'missing_terminal':True}) for i in range(args.episodes)]
        count=sum(bool(r['success']) for r in rows)
        report={'engine':'Isaac','evaluation_protocol':'go2-piper-climb-eval-recovery-v1','checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
            'seed':args.seed,'stage':args.stage,'step_height':spec.heights[args.stage],
            'stair_count':spec.steps_by_stage[args.stage],'stair_spec':spec.to_dict(),'arm_target':[0]*6,'observation_noise':False,'action_noise':False,
            'physical_randomization':True,'episodes':args.episodes,'successes':count,
            'post_success_seconds':args.post_success_seconds,
            'strict_completions':sum(bool(r.get('strict_completed')) for r in rows),
            'post_success_failures':sum(bool(r.get('post_success_failed')) for r in rows),
            'missing_terminal':sum(r.get('missing_terminal',False) for r in rows),'results':rows,
            'video_fps':25 if args.video else None,'video_is_success_selected':False,
            'note':'One first complete episode per environment; no cherry-picking later auto-resets. Isaac only; not sim2sim acceptance.'}
        report['diagnostic']={k:({a:b.tolist() for a,b in v.items()} if isinstance(v,dict) else v.tolist()) for k,v in audit.items()}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(f'CLIMB_SUCCESS={count}/{args.episodes}')
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:env.close()
        app.app.close()

if __name__=='__main__':main()
