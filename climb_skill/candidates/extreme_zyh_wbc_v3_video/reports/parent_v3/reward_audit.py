"""Frozen-checkpoint rollout groups; no policy optimization or training restart."""
import sys,json,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bootstrap import activate
activate()

def main():
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--per-group',type=int,default=32)
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    source=json.loads((ROOT/'reports/source-state-before.json').read_text())
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==source['last_checkpoint_sha256']
    app=AppLauncher(args);env=None
    try:
        import torch
        from climb.config import ClimbEnvCfg,ClimbRunnerCfg
        from climb.env import ClimbEnv
        from climb.policy import WbcTerrainActorCritic
        from climb.core import StairSpec,RECOVER
        from climb.terrain import generator
        import policy_contract as wbc
        old=json.loads((args.checkpoint.parent/'params/climb_contract.json').read_text())
        assert old['wbc_contract']==json.loads(json.dumps(wbc.manifest()))
        cfg=ClimbEnvCfg();cfg.seed=143001;cfg.stair_spec=old['stair_spec'];cfg.stability_spec=old['stability_spec']
        cfg.terrain.terrain_generator=generator(StairSpec(**old['stair_spec']),cfg.seed)
        cfg.random_initial_stage=False;cfg.initial_stage=0;cfg.post_success_seconds=0.
        cfg.scene.num_envs=args.per_group*4;cfg.sim.device=args.device or 'cuda:0'
        env=ClimbEnv(cfg);env.curriculum_enabled=False
        env._terrain.terrain_types[:]=torch.arange(env.num_envs,device=env.device)%4
        env.is_stair[:]=True
        env.level[args.per_group*2:]=2
        obs,_=env.reset();agent=ClimbRunnerCfg()
        net=WbcTerrainActorCritic(obs,agent.obs_groups,12,actor_hidden_dims=agent.policy.actor_hidden_dims,
            critic_hidden_dims=agent.policy.critic_hidden_dims).to(env.device)
        saved=torch.load(args.checkpoint,map_location=env.device,weights_only=False)
        net.load_state_dict(saved['model_state_dict'],strict=True);net.eval()
        sigma=(net.std if net.noise_std_type=='scalar' else net.log_std.exp()).detach()
        teacher=net.wbc_teacher_std.detach()
        covariance_cost={}
        for value in [.15,.30,float(sigma.mean())]:
            s=torch.full_like(teacher,value)
            covariance_cost[str(value)]=float((torch.log(s/teacher)+teacher.square()/(2*s.square())-.5).sum())
        n=env.num_envs;group=torch.arange(n,device=env.device)//args.per_group
        scales=(group%2==1).float()
        max_forward=torch.zeros(n,device=env.device)
        post_steps=torch.zeros(n,device=env.device)
        violation={k:torch.zeros(n,device=env.device) for k in
            ('roll','pitch','height','linear_speed','angular_speed','foot_slip','posture','command')}
        import importlib.util
        module_spec=importlib.util.spec_from_file_location('climb._audit_old_rewards',ROOT/'reports/rewards_v2_frozen.py')
        old_rewards=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(old_rewards)
        audit={};original_rewards=env._get_rewards
        def observed_rewards():
            root,feet=env._local();data=env._robot.data
            active=env.total_episodes==0
            oldterms=old_rewards.compute_terms(env)
            masks={'approach':root[:,0]<1.4,
                'stairs':(root[:,0]>=1.4)&(env.route_phase<RECOVER),
                'stalled':(root[:,0]>=1.4)&(env.route_phase<RECOVER)&(data.root_lin_vel_w[:,:2].norm(dim=-1)<.05)&(env.episode_length_buf>500),
                'stop':env.motion.commands[:,0]<=.05}
            forward=(data.root_lin_vel_w[:,:2]*torch.nn.functional.normalize(torch.stack((env._goal_x()-root[:,0],-root[:,1]),-1),dim=-1)).sum(-1)
            new_heading=oldterms['tracking_yaw']*(forward/env.motion.commands[:,0].clamp_min(1e-6)).clamp(0,1)
            stop_sum=sum(oldterms[k] for k in ('stop_velocity','stop_yaw_rate','stop_height'))
            support=env._contact.data.net_forces_w[:,env.feet_sensor_ids,2]>=8.
            for gi in range(4):
                for phase,mask in masks.items():
                    selected=mask&active&(group==gi)
                    count=int(selected.sum())
                    if not count:continue
                    key=f'{gi}/{phase}'
                    row=audit.setdefault(key,{'steps':0,'terms':{},'forward_sum':0.,'new_heading_sum':0.,'old_positive_sum':0.,'old_negative_sum':0.,'stop_reward_before_landing':0.,'stance_width_sum':0.,'stance_length_sum':0.})
                    row['steps']+=count
                    for k,v in oldterms.items():row['terms'][k]=row['terms'].get(k,0.)+float(v[selected].sum())
                    row['forward_sum']+=float(forward[selected].sum());row['new_heading_sum']+=float(new_heading[selected].sum())
                    row['old_positive_sum']+=float(sum(v.clamp_min(0) for v in oldterms.values())[selected].sum())
                    row['old_negative_sum']+=float(sum(v.clamp_max(0) for v in oldterms.values())[selected].sum())
                    row['stop_reward_before_landing']+=float(stop_sum[selected&(env.landing_step<0)].sum())
                    row['stance_width_sum']+=float((feet[:,:,1].amax(-1)-feet[:,:,1].amin(-1))[selected].sum())
                    row['stance_length_sum']+=float((feet[:,:,0].amax(-1)-feet[:,:,0].amin(-1))[selected].sum())
            return original_rewards()
        env._get_rewards=observed_rewards
        original_dones=env._get_dones
        def observed_dones():
            result=original_dones()
            active=env.total_episodes==0
            root,feet=env._local();data=env._robot.data;s=env.stability
            roll,pitch,_=env._angles()
            after=(env.route_phase>=RECOVER)&active
            post_steps.add_(after.float())
            max_forward.copy_(torch.where(active,torch.maximum(max_forward,root[:,0]),max_forward))
            bad={'roll':roll.abs()>=s.roll_limit,'pitch':pitch.abs()>=s.pitch_limit,
                'height':(root[:,2]-env._top_height()-.3).abs()>=s.height_error_limit,
                'linear_speed':data.root_lin_vel_b.norm(dim=-1)>=s.linear_speed_limit,
                'angular_speed':data.root_ang_vel_b.norm(dim=-1)>=s.angular_speed_limit,
                'foot_slip':data.body_lin_vel_w[:,env.feet_ids,:2].norm(dim=-1).amax(-1)>=s.foot_slip_limit,
                'posture':(data.joint_pos[:,env.leg_ids]-env.default_leg).square().mean(-1).sqrt()>=s.leg_posture_rms_limit,
                'command':env.motion.commands[:,:3].norm(dim=-1)>=s.command_speed_limit}
            for key,value in bad.items():violation[key].add_((value&after).float())
            return result
        env._get_dones=observed_dones
        # Groups have independently randomized physical instances; this is a
        # fixed-seed screening contrast, not identical-state paired trajectories.
        obs,_=env.reset();completed={}
        for step in range(env.max_episode_length+2):
            with torch.inference_mode():
                clean=env._get_observations()
                policy_obs=dict(obs);policy_obs['policy']=obs['policy'].clone()
                policy_obs['policy'][:args.per_group]=clean['policy'][:args.per_group]
                mean=net.act_inference(policy_obs)
                action=mean+torch.randn_like(mean)*sigma*scales[:,None]
                obs,_,_,_,_=env.step(action)
            for row in env.records:
                if row['env'] not in completed:completed[row['env']]=dict(row)
            if step%500==0:print(f'DIAGNOSTIC_STEP={step}, completed={len(completed)}/{n}',flush=True)
            if len(completed)==n:break
        names=['10cm_mean','10cm_sample','20cm_mean','20cm_sample']
        groups=[]
        for i,name in enumerate(names):
            ids=range(i*args.per_group,(i+1)*args.per_group)
            rows=[completed.get(j,{'env':j,'missing_terminal':True}) for j in ids]
            begin,end=i*args.per_group,(i+1)*args.per_group
            count=float(post_steps[begin:end].sum())
            groups.append({'name':name,'episodes':args.per_group,'strict_successes':sum(r.get('success',False) for r in rows),
                'traversals':sum(r.get('traversal_completed',False) for r in rows),
                'curriculum_qualified':sum(r.get('curriculum_qualified',False) for r in rows),
                'landed':sum(r.get('landing_step',-1)>=0 for r in rows),
                'missing_terminal':sum(r.get('missing_terminal',False) for r in rows),
                'max_stable_hold_seconds':max(r.get('max_stable_hold_seconds',0) for r in rows),
                'mean_max_stable_hold_seconds':sum(r.get('max_stable_hold_seconds',0) for r in rows)/args.per_group,
                'post_landing_constraint_violation_fraction':{k:float(v[begin:end].sum())/max(1,count) for k,v in violation.items()},
                'mean_max_forward':float(max_forward[begin:end].mean()),'results':rows})
        report={'checkpoint':str(args.checkpoint),'checkpoint_sha256':source['last_checkpoint_sha256'],
            'seed':cfg.seed,'group_step_heights':[.1,.1,.2,.2],'groups':groups,'student_std':sigma.tolist(),'teacher_std':teacher.tolist(),
            'old_variance_only_kl_when_means_equal':covariance_cost,
            'physical_randomization':True,'strict_completion_seconds':3.,'curriculum_enabled':False,
            'note':'V3 traversal counters are diagnostic only; frozen V2 actor weights, unchanged task rewards and strict task completion. Independently randomized environments, not paired initial states.'}
        report['reward_audit']={k:{**{a:b/v['steps'] for a,b in v.items() if a not in ('steps','terms')},'samples':v['steps'],'weighted_terms_per_second':{a:b/v['steps'] for a,b in v['terms'].items()}} for k,v in audit.items()}
        report['note']='Frozen model5000; first episodes only; groups 10cm mean/sample,20cm mean/sample. Physical/action noise on; clean actor observations for first group only. V2 rewards calculated on actual states.'
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps([{k:v for k,v in g.items() if k!='results'} for g in groups],indent=2))
    finally:
        if env is not None:env.close()
        app.app.close()

if __name__=='__main__':main()
