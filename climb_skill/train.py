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
    source.add_argument('--init-from',type=Path,help='Exact compatible WBC checkpoint; copies model weights, resets optimizer/iteration')
    source.add_argument('--resume',type=Path,help='Exact Climb checkpoint; restores optimizer and curriculum')
    source.add_argument('--smoke',action='store_true',help='Untrained random-network engineering check only')
    p.add_argument('--config',type=Path,default=ROOT/'config/stairs.json')
    p.add_argument('--stability-config',type=Path,default=ROOT/'config/stability.json')
    p.add_argument('--num-envs',type=int,default=1024)
    p.add_argument('--iterations',type=int,default=10000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--run-name',default='')
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    p.add_argument('--video',action='store_true')
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    spec=StairSpec(**json.loads(args.config.read_text())).validate()
    stability=StabilitySpec(**json.loads(args.stability_config.read_text())).validate()
    if spec.hold_seconds<3.:p.error('Stability-v4 requires at least 3 seconds of continuous stable stance')
    if args.num_envs<1 or args.iterations<1: p.error('Positive envs/iterations required')
    if args.smoke and (args.num_envs>16 or args.iterations>2):
        p.error('--smoke is limited to <=16 environments and <=2 iterations')
    verify_reference()
    provenance=validate_wbc_checkpoint(args.init_from) if args.init_from else {'mode':'random_network_smoke'}
    if args.resume:
        checkpoint=validate_climb_checkpoint(args.resume,spec.to_dict(),stability.to_dict())
        provenance={'mode':'resume_climb','path':str(checkpoint),'sha256':sha256(checkpoint)}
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

        frozen_actor_snapshot={}
        class ClimbRunner(OnPolicyRunner):
            def save(self,path,infos=None):
                for name,value in self.alg.policy.actor.base.state_dict().items():
                    torch.testing.assert_close(value,frozen_actor_snapshot[name],rtol=0,atol=0)
                info=dict(infos or {})
                info['climb_curriculum']=raw.curriculum_state()
                info['frozen_actor_unchanged']=True
                super().save(path,infos=info)

        runner=ClimbRunner(wrapped,agent.to_dict(),log_dir=str(logdir),device=agent.device)
        if args.init_from:
            saved=torch.load(args.init_from,map_location=agent.device,weights_only=False)
            transfer=runner.alg.policy.initialize_from_wbc(saved['model_state_dict'])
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
        elif args.resume:
            info=runner.load(str(checkpoint),load_optimizer=True)
            raw.restore_curriculum(info['climb_curriculum'])
            runner.alg.learning_rate=runner.alg.optimizer.param_groups[0]['lr']
            runner.current_learning_iteration+=1
        frozen_actor_snapshot={name:value.detach().clone()
            for name,value in runner.alg.policy.actor.base.state_dict().items()}
        # Preserve actual route progress: randomized episode lengths would corrupt
        # completion-based curricula and timeout statistics at startup.
        wrapped.reset()
        print(f'CLIMB_OUTPUT={logdir}',flush=True)
        runner.learn(num_learning_iterations=args.iterations,init_at_random_ep_len=False)
        (logdir/'completed.json').write_text(json.dumps({'engineering_smoke':args.smoke or (args.iterations<=2 and args.num_envs<=16),
            'iterations_requested':args.iterations,'num_envs':args.num_envs,
            'frozen_actor_unchanged':True,'task_schema':'go2-piper-climb-frozen-wbc-stability-v4',
            'capability_validated':False,'output':str(logdir)},indent=2)+'\n')
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None: env.close()
        app.app.close()

if __name__=='__main__': main()
