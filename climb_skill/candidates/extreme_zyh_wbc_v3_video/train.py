"""Train a separate 12-joint Climb policy; never writes into the source WBC run."""
import argparse
from pathlib import Path
import json
import sys
from bootstrap import activate, ROOT
import bootstrap
activate()
from climb.core import StairSpec, StabilitySpec
from climb.contract import verify_reference, validate_wbc_checkpoint, validate_climb_checkpoint, write_run_contract, sha256


def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--init-from',type=Path,help='Source-matched walking WBC; initializes a fully trainable WBC terrain network')
    source.add_argument('--adapt-from',type=Path,help='Audited V2 weights and original frozen WBC teacher; reset optimizer/iteration/curriculum')
    source.add_argument('--resume',type=Path,help='Exact Climb checkpoint; restores optimizer and curriculum')
    p.add_argument('--config',type=Path,default=ROOT/'config/stairs.json')
    p.add_argument('--stability-config',type=Path,default=ROOT/'config/stability.json')
    p.add_argument('--num-envs',type=int,default=1024)
    p.add_argument('--iterations',type=int,default=10000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--run-name',default='extreme_zyh_wbc_v3')
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    p.add_argument('--video',action='store_true')
    p.add_argument('--stage-video-result',type=Path,help='Supervisor IPC; pause after a curriculum milestone')
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    spec=StairSpec(**json.loads(args.config.read_text())).validate()
    stability=StabilitySpec(**json.loads(args.stability_config.read_text())).validate()
    if spec.hold_seconds<3.:p.error('Keep the existing 3-second platform completion metric')
    if args.num_envs<1 or args.iterations<1: p.error('Positive envs/iterations required')
    verify_reference()
    provenance=validate_wbc_checkpoint(args.init_from) if args.init_from else {'mode':'resume_pending'}
    if args.resume:
        checkpoint=validate_climb_checkpoint(args.resume,spec.to_dict(),stability.to_dict())
        provenance={'mode':'resume_climb','path':str(checkpoint),'sha256':sha256(checkpoint)}
    if args.adapt_from:
        from climb.migration import validate_parent
        provenance=validate_parent(args.adapt_from,spec.to_dict(),stability.to_dict())
    args.enable_cameras=args.enable_cameras or args.video
    app=AppLauncher(args)
    env=None
    try:
        import torch
        import gymnasium as gym
        from datetime import datetime
        from isaaclab.utils.io import dump_yaml
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from climb.config import ClimbEnvCfg,ClimbRunnerCfg
        from climb.terrain import generator
        from climb.env import ClimbEnv

        cfg=ClimbEnvCfg();cfg.stair_spec=spec.to_dict()
        cfg.stability_spec=stability.to_dict()
        cfg.terrain.terrain_generator=generator(spec,args.seed)
        cfg.scene.num_envs=args.num_envs;cfg.seed=args.seed;cfg.sim.device=args.device or 'cuda:0'
        agent=ClimbRunnerCfg();agent.seed=args.seed;agent.device=cfg.sim.device
        agent.configure_stability(stability.to_dict())
        agent.max_iterations=args.iterations
        logdir=args.output.resolve()/(datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')+('_'+args.run_name if args.run_name else ''))
        logdir.mkdir(parents=True,exist_ok=False)
        write_run_contract(logdir/'params',spec.to_dict(),provenance,stability.to_dict())
        # Freeze the exact candidate sources used for this run.
        import tarfile
        with tarfile.open(logdir/'params/climb-source.tar.gz','w:gz') as archive:
            for name in json.loads((ROOT/'SHA256.json').read_text()):
                archive.add(ROOT/name,arcname=name)
            archive.add(ROOT/'SHA256.json',arcname='SHA256.json')
            for name in bootstrap.REFERENCE_HASHES:
                archive.add(bootstrap.REFERENCE/name,arcname='wbc_reference/'+name)
        dump_yaml(str(logdir/'params/env.yaml'),cfg);dump_yaml(str(logdir/'params/agent.yaml'),agent)
        env=ClimbEnv(cfg=cfg,render_mode='rgb_array' if args.video else None)
        raw=env
        if args.video:
            env=gym.wrappers.RecordVideo(env,video_folder=str(logdir/'videos'),
                step_trigger=lambda s:s%5000==0,video_length=1500,disable_logger=True)
        wrapped=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)

        class ClimbRunner(OnPolicyRunner):
            def save(self,path,infos=None):
                info=dict(infos or {})
                info['climb_curriculum']=raw.curriculum_state()
                info['stage_video_seen']=sorted(getattr(self,'stage_video_state',{}).get('seen',set()))
                info['actor_base_trainable']=True
                info['wbc_teacher_source_sha256']=bytes(self.alg.policy.wbc_teacher_source_hash.tolist()).hex()
                super().save(path,infos=info)

        runner=ClimbRunner(wrapped,agent.to_dict(),log_dir=str(logdir),device=agent.device)
        seen_stages=[]
        if args.init_from:
            saved=torch.load(args.init_from,map_location=agent.device,weights_only=False)
            transfer=runner.alg.policy.initialize_from_wbc(saved['model_state_dict'],provenance['sha256'])
            probe=wrapped.get_observations()
            with torch.no_grad():
                actor_base=runner.alg.policy.actor.base(probe['policy'][:,:300])
                critic_base=runner.alg.policy.critic.base(probe['critic'][:,:333])
                actor_full=runner.alg.policy.act_inference(probe)
                critic_full=runner.alg.policy.evaluate(probe)
                torch.testing.assert_close(actor_base,actor_full,rtol=0,atol=0)
                torch.testing.assert_close(critic_base,critic_full,rtol=0,atol=0)
            transfer['max_initial_action_difference']=float((actor_base-actor_full).abs().max())
            transfer['max_initial_value_difference']=float((critic_base-critic_full).abs().max())
            runner.current_learning_iteration=0
            (logdir/'params/transfer_check.json').write_text(json.dumps({
                **transfer,'optimizer_reset':True,'iteration_reset':True,
                'source_iteration':int(saved['iter']),'policy_tensors':len(saved['model_state_dict'])},indent=2)+'\n')
        elif args.adapt_from:
            saved=torch.load(args.adapt_from,map_location=agent.device,weights_only=False)
            runner.alg.policy.load_state_dict(saved['model_state_dict'],strict=True)
            for key,value in runner.alg.policy.state_dict().items():
                torch.testing.assert_close(value,saved['model_state_dict'][key],rtol=0,atol=0)
            runner.current_learning_iteration=0
            (logdir/'params/transfer_check.json').write_text(json.dumps(provenance,indent=2)+'\n')
        elif args.resume:
            info=runner.load(str(checkpoint),load_optimizer=True)
            raw.restore_curriculum(info['climb_curriculum'])
            seen_stages=info.get('stage_video_seen',[])
            if bytes(runner.alg.policy.wbc_teacher_source_hash.tolist()).hex()!=info['wbc_teacher_source_sha256']:
                raise ValueError('Teacher source hash differs from the saved training provenance')
            runner.alg.learning_rate=runner.alg.optimizer.param_groups[0]['lr']
            runner.current_learning_iteration+=1
        # Preserve actual route progress: randomized episode lengths would corrupt
        # completion-based curricula and timeout statistics at startup.
        wrapped.reset()
        if args.stage_video_result:
            from climb.video_milestones import install_milestone_monitor
            runner.stage_video_state=install_milestone_monitor(raw,runner,args.stage_video_result,seen_stages)
        print(f'CLIMB_OUTPUT={logdir}',flush=True)
        from climb.video_milestones import StageVideoPause,write_result
        try:
            runner.learn(num_learning_iterations=args.iterations,init_at_random_ep_len=False)
        except StageVideoPause:
            return
        if args.stage_video_result:
            checkpoint=logdir/f'model_{runner.current_learning_iteration}.pt'
            write_result(args.stage_video_result,{'status':'complete','checkpoint':str(checkpoint),
                'iteration':runner.current_learning_iteration,'checkpoint_sha256':sha256(checkpoint)})
        (logdir/'completed.json').write_text(json.dumps({'engineering_smoke':args.iterations<=2 and args.num_envs<=16,
            'iterations_requested':args.iterations,'num_envs':args.num_envs,
            'actor_base_trainable':True,'task_schema':'go2-piper-climb-extreme-zyh-wbc-noamp-v3',
            'capability_validated':False,'output':str(logdir)},indent=2)+'\n')
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None: env.close()
        app.app.close()

if __name__=='__main__': main()
