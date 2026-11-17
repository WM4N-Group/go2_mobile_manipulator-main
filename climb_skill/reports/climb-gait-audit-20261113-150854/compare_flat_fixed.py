"""Read-only matched-condition WBC/Climb diagnostic; no training code changes."""
import sys,argparse,json,copy,hashlib,types,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from bootstrap import activate,ROOT
activate()
from climb.contract import verify_reference,validate_climb_checkpoint,sha256

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--wbc',type=Path,required=True)
    p.add_argument('--mode',choices=['wbc','climb'],required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--seed',type=int,default=10001)
    AppLauncher.add_app_launcher_args(p);args=p.parse_args()
    contract=json.loads((args.checkpoint.parent/'params/climb_contract.json').read_text())
    validate_climb_checkpoint(args.checkpoint,contract['stair_spec']);verify_reference()
    app=AppLauncher(args);env=None
    try:
        import numpy as np,torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from climb.config import ClimbEnvCfg,ClimbRunnerCfg
        from climb.core import StairSpec
        from climb.terrain import generator
        from climb.env import ClimbEnv
        spec=StairSpec(**contract['stair_spec'])
        cfg=ClimbEnvCfg();cfg.stair_spec=spec.to_dict();cfg.seed=args.seed
        cfg.terrain.terrain_generator=generator(spec,args.seed)
        cfg.scene.num_envs=32;cfg.initial_stage=1;cfg.sim.device=args.device or 'cuda:0'
        cfg.observation_noise_model=None;cfg.action_noise_model=None
        env=ClimbEnv(cfg=cfg);raw=env;raw.curriculum_enabled=False
        raw._terrain.terrain_types[:]=4
        raw.is_stair[:]=False
        command=torch.zeros((32,5),device=raw.device);command[:,0]=.25
        raw._update_route_commands=types.MethodType(lambda self:self.motion.set_commands(command),raw)
        wrapper=RslRlVecEnvWrapper(env)
        agent=ClimbRunnerCfg();agent.device=cfg.sim.device
        runner=OnPolicyRunner(wrapper,agent.to_dict(),log_dir=None,device=agent.device)
        wbc_data=torch.load(args.wbc,map_location=agent.device,weights_only=False)
        if args.mode=='wbc':runner.alg.policy.initialize_from_wbc(wbc_data['model_state_dict'])
        else:runner.load(str(args.checkpoint),load_optimizer=False)
        policy=runner.alg.policy
        original=copy.deepcopy(policy.actor.base).eval()
        original.load_state_dict({k.removeprefix('actor.'):v for k,v in wbc_data['model_state_dict'].items() if k.startswith('actor.')},strict=True)
        torch.manual_seed(args.seed+777);np.random.seed(args.seed+777);random.seed(args.seed+777)
        obs,_=wrapper.reset()
        def fingerprint(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        initial={'root_state':fingerprint(raw._robot.data.root_state_w),'joint_pos':fingerprint(raw._robot.data.joint_pos),'joint_vel':fingerprint(raw._robot.data.joint_vel),
                 'masses':fingerprint(raw._robot.root_physx_view.get_masses()),'inertias':fingerprint(raw._robot.root_physx_view.get_inertias()),'materials':fingerprint(raw._robot.root_physx_view.get_material_properties()),
                 'joint_stiffness':fingerprint(raw._robot.data.joint_stiffness),'joint_damping':fingerprint(raw._robot.data.joint_damping)}
        completed=torch.zeros(32,device=raw.device,dtype=torch.bool);traces=[];terms_trace=[];action_traces=[];terminal={}
        original_reward=raw._get_rewards
        names=['roll','pitch_world','pitch_terrain_relative','root_clearance','vx','vy','vz','wx','wy','wz','action_delta_rms','action_second_delta_rms','torque_rms','joint_velocity_rms','arm_error','height_error','foot_lateral_asymmetry','foot_slip_speed','body_contact','arm_contact']
        from climb.rewards import compute_terms
        term_names=None
        def measured_reward(self):
            nonlocal term_names
            result=original_reward()
            root,feet=self._local();m=self.metrics();d=self._robot.data
            fv=d.body_lin_vel_w[:,self.feet_ids,:2].norm(dim=-1)
            cf=self._contact.data.net_forces_w[:,self.feet_sensor_ids,2]>1
            values=torch.stack([m['roll'],m['pitch'],m['pitch']-self.terrain_pitch(),d.root_pos_w[:,2]-self.ground_height(),
                *d.root_lin_vel_b.unbind(-1),*d.root_ang_vel_b.unbind(-1),
                (self.actions-self.previous_actions).square().mean(-1).sqrt(),
                (self.actions-2*self.previous_actions+self.older_actions).square().mean(-1).sqrt(),
                d.applied_torque[:,self.leg_ids].square().mean(-1).sqrt(),d.joint_vel[:,self.leg_ids].square().mean(-1).sqrt(),
                m['arm_tracking_error'],m['height_error'],
                ((feet[:,0,1]+feet[:,1,1])-(feet[:,2,1]+feet[:,3,1])).abs()/2,
                (fv*cf).sum(-1)/cf.sum(-1).clamp_min(1),m['body_contact'].float(),m['arm_contact'].float()],dim=-1)
            valid=(~completed)&(self.episode_length_buf>50)
            traces.append((valid.clone(),values.clone()))
            terms=compute_terms(self);term_names=list(terms)
            terms_trace.append(torch.stack([terms[k] for k in term_names],dim=-1))
            done=(self.reset_buf|self.reset_time_outs)&~completed
            for idx in done.nonzero().flatten().tolist():
                terminal[idx]={'root':root[idx].tolist(),'rpy':[float(a[idx]) for a in self._angles()],
                    'body_contact':bool(m['body_contact'][idx]),'arm_contact':bool(m['arm_contact'][idx]),
                    'height_clearance':float(values[idx,3]),'arm_error':float(m['arm_tracking_error'][idx])}
            return result
        raw._get_rewards=types.MethodType(measured_reward,raw)
        rows={}
        for step in range(400):
            with torch.inference_mode():
                proprio=obs['policy'][...,:300]
                base=policy.actor.base(proprio);frozen=original(proprio);act=policy.act_inference(obs)
                correction=act-base
                valid=(~completed)&(raw.episode_length_buf>50)
                action_traces.append((valid.clone(),torch.stack([(base-frozen).square().mean(-1).sqrt(),correction.square().mean(-1).sqrt(),(act-frozen).square().mean(-1).sqrt()],dim=-1)))
                obs,_,_,_=wrapper.step(act)
            for row in raw.records:
                if row['env'] not in rows:
                    rows[row['env']]=dict(row);completed[row['env']]=True
            if step%250==0:print('DIAGNOSTIC_STEP',step,'completed',int(completed.sum()),flush=True)
            if bool(completed.all()):break
        mask=torch.stack([v[0] for v in traces]);values=torch.stack([v[1] for v in traces])
        term_values=torch.stack(terms_trace)
        action_mask=torch.stack([v[0] for v in action_traces]);action_values=torch.stack([v[1] for v in action_traces])
        groups={}
        for idx in range(32):
            if idx not in rows:rows[idx]={'env':idx,'success':False,'failure':False,'timeout':False,'diagnostic_window_complete':True}
        for name,start,end in [('flat_fixed_command_8s',0,32)]:
            v=values[:,start:end][mask[:,start:end]];t=term_values[:,start:end][mask[:,start:end]]
            a=action_values[:,start:end][action_mask[:,start:end]]
            selected=[rows[i] for i in range(start,end) if i in rows]
            groups[name]={'episodes':32,'successes':sum(x['success'] for x in selected),'failures':sum(x['failure'] for x in selected),'timeouts':sum(x['timeout'] for x in selected),'missing_terminal':32-len(selected),'diagnostic_window_complete':sum(x.get('diagnostic_window_complete',False) for x in selected),'samples':len(v),
                'metrics':{k:{'mean':float(v[:,j].mean()),'rms':float(v[:,j].square().mean().sqrt()),'abs_p95':float(torch.quantile(v[:,j].abs(),.95)),'abs_max':float(v[:,j].abs().max())} for j,k in enumerate(names)},
                'mean_weighted_reward_rates':{k:float(t[:,j].mean()) for j,k in enumerate(term_names)},
                'action_comparison_rms':{k:float(a[:,j].square().mean().sqrt()) for j,k in enumerate(['base_drift_from_wbc','terrain_correction','total_deviation_from_wbc'])}}
        for idx,row in rows.items():row['terminal_diagnostics']=terminal.get(idx,{})
        report={'mode':args.mode,'checkpoint':str(args.checkpoint),'wbc':str(args.wbc),'checkpoint_sha256':sha256(args.checkpoint),'wbc_sha256':sha256(args.wbc),'seed':args.seed,'initial_fingerprints':initial,'groups':groups,'results':list(rows.values()),
                'sample_note':'Fixed 8-second flat diagnostic; constant forward command 0.25 m/s, yaw/pitch/height commands zero. Metrics exclude first second and any post-reset samples. Physical randomization on, observation/action noise off; zero arm. Gait/pose comparison, no goal-success claim.'}
        args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(groups,indent=2))
    finally:
        if env is not None:env.close()
        app.app.close()
if __name__=='__main__':main()
