"""Read-only first-episode diagnostics and full side-view video for stability V4."""
import argparse
import json
import math
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bootstrap import activate
activate()
from climb.core import StairSpec
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"evaluation/recovery_v1"))
from recovery import RecoveryMonitor, RecoverySpec
from climb.contract import validate_climb_checkpoint, verify_reference, sha256


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--seed', type=int, default=10001)
    parser.add_argument('--stage', type=int, default=0)
    parser.add_argument('--all-stages', action='store_true')
    parser.add_argument('--video', action='store_true')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a new report path')
    if args.episodes < 1 or args.stage not in range(5):
        parser.error('Invalid stage/episodes')
    if args.video and (args.all_stages or args.episodes != 1):
        parser.error('Video must show one complete first episode')
    checkpoint = args.checkpoint.resolve()
    contract = json.loads((checkpoint.parent/'params/climb_contract.json').read_text())
    spec = StairSpec(**contract['stair_spec']).validate()
    stability = contract['stability_spec']
    validate_climb_checkpoint(checkpoint, spec.to_dict(), stability)
    verify_reference()
    args.enable_cameras = args.enable_cameras or args.video
    app = AppLauncher(args)
    env = None
    try:
        import torch
        import gymnasium as gym
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from climb.config import ClimbEnvCfg, ClimbRunnerCfg
        from climb.env import ClimbEnv
        import climb.env as env_module
        from climb.terrain import generator

        cfg = ClimbEnvCfg()
        cfg.stair_spec = spec.to_dict()
        cfg.stability_spec = stability
        cfg.post_success_seconds = 5.
        cfg.seed = args.seed
        cfg.terrain.terrain_generator = generator(spec, args.seed)
        cfg.initial_stage = args.stage
        cfg.scene.num_envs = args.episodes*5+16 if args.all_stages else args.episodes
        cfg.sim.device = args.device or 'cuda:0'
        cfg.observation_noise_model = None
        cfg.action_noise_model = None
        cfg.viewer.resolution = (1280, 720)
        env = ClimbEnv(cfg=cfg, render_mode='rgb_array' if args.video else None)
        raw = env
        raw.curriculum_enabled = False
        n = raw.num_envs
        raw._terrain.terrain_types[:] = torch.arange(n, device=raw.device) % 4
        raw.is_stair[:] = True
        groups = []
        if args.all_stages:
            raw.is_stair[:16] = False
            raw._terrain.terrain_types[:16] = 4
            raw.level[:16] = 0
            groups.append(('flat', 0, 16, None))
            for stage in range(5):
                start = 16+stage*args.episodes
                end = start+args.episodes
                raw.level[start:end] = stage
                groups.append((f'{int(spec.heights[stage]*100)}cm', start, end, stage))
        else:
            groups.append((f'{int(spec.heights[args.stage]*100)}cm', 0, n, args.stage))
        monitor = RecoveryMonitor(raw.num_envs, raw.device, raw.step_dt, RecoverySpec())
        env_module.completion_state = monitor.advance
        terminal_recovery = {}
        original_reset = raw._reset_idx
        def recorded_reset(self, env_ids):
            selected = self._robot._ALL_INDICES if env_ids is None else env_ids
            for idx in selected.tolist():
                if idx not in terminal_recovery and bool(self.reset_buf[idx]) and int(self.episode_length_buf[idx]) > 0:
                    terminal_recovery[idx] = monitor.snapshot(idx)
            original_reset(env_ids)
            monitor.reset(selected)
        raw._reset_idx = types.MethodType(recorded_reset, raw)
        for event_name, term in zip(raw.event_manager._mode_term_names.get('interval', []),
                                    raw.event_manager._mode_term_cfgs.get('interval', [])):
            if event_name == 'push_robot':
                def observed_push(environment, env_ids, _function=term.func, **params):
                    result = _function(environment, env_ids, **params)
                    selected = environment._robot._ALL_INDICES if env_ids is None else env_ids
                    monitor.notify_push(selected, environment.episode_length_buf, details=params)
                    return result
                term.func = observed_push
        if args.video:
            env = gym.wrappers.RecordVideo(env,
                video_folder=str(args.report.with_suffix(''))+'_video',
                step_trigger=lambda step: step == 0,
                video_length=raw.max_episode_length+10, disable_logger=True)
        wrapped = RslRlVecEnvWrapper(env)
        agent = ClimbRunnerCfg()
        agent.device = cfg.sim.device
        agent.configure_stability(stability)
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
        runner.load(str(checkpoint), load_optimizer=False)
        policy = runner.get_inference_policy(device=agent.device)
        completed = torch.zeros(n, dtype=torch.bool, device=raw.device)
        names = ['roll_deg', 'pitch_deg', 'height_clearance_m', 'contact_foot_slip_mps',
                 'linear_speed_mps', 'angular_speed_radps', 'leg_posture_rms_rad',
                 'action_delta_rms', 'residual_gate']
        counts = torch.zeros((n, 4), device=raw.device)
        sums = torch.zeros((n, 4, len(names)), device=raw.device)
        squares = sums.clone()
        maxima = sums.clone()
        max_hold = torch.zeros(n, device=raw.device)
        max_x = torch.full((n,), -1.e6, device=raw.device)
        terminal = {}
        terminal_causes = {}
        original_dones = raw._get_dones
        def diagnosed_dones(self):
            done, timeout = original_dones()
            selected = ((done | timeout) & ~completed).nonzero().flatten().tolist()
            if selected:
                metric = self.metrics()
                ground = self.ground_height()
                clearance = self._robot.data.root_pos_w[:, 2] - ground
                forces = self._contact.data.net_forces_w_history.norm(dim=-1).amax(dim=1)
                local_root, _ = self._local()
                finite = torch.isfinite(self._robot.data.root_state_w).all(-1) & torch.isfinite(self._robot.data.joint_pos).all(-1)
                flags = {
                    'roll_limit': metric['roll'].abs() > .8,
                    'pitch_limit': metric['pitch'].abs() > .8,
                    'low_clearance': clearance < self.cfg.min_ground_clearance,
                    'arm_contact': metric['arm_contact'],
                    'body_contact': metric['body_contact'],
                    'motion_fault': self.motion.fault,
                    'arm_tracking_timeout': self.arm_error_time > .5,
                    'nonfinite': ~finite,
                    'outside_lateral': local_root[:, 1].abs() > self.stairs.width/2-.1,
                    'outside_backward': local_root[:, 0] < -.7,
                    'post_completion_failed': self.post_success_failed,
                }
                for idx in selected:
                    if idx in terminal_causes:
                        continue
                    arm_ids = list(self.arm_sensor_ids)
                    body_ids = list(self.body_sensor_ids)
                    hits = []
                    for sensor_id in arm_ids+body_ids:
                        value = float(forces[idx, sensor_id])
                        if value > self.cfg.termination_contact_force:
                            hits.append({'body': self._contact.body_names[sensor_id], 'max_force_N': value,
                                'kind': 'arm' if sensor_id in arm_ids else 'body'})
                    terminal_causes[idx] = {
                        'flags': {name: bool(value[idx]) for name, value in flags.items()},
                        'clearance_m': float(clearance[idx]),
                        'ground_height_world_m': float(ground[idx]),
                        'root_height_world_m': float(self._robot.data.root_pos_w[idx, 2]),
                        'arm_tracking_max_error_rad': float(metric['arm_tracking_error'][idx]),
                        'arm_error_time_s': float(self.arm_error_time[idx]),
                        'contacts_over_threshold': hits,
                        'arm_contact_max_N': float(forces[idx, arm_ids].max()),
                        'body_contact_max_N': float(forces[idx, body_ids].max()),
                    }
            return done, timeout
        raw._get_dones = types.MethodType(diagnosed_dones, raw)
        original_reward = raw._get_rewards
        ids = torch.arange(n, device=raw.device)

        def measured_reward(self):
            result = original_reward()
            root, feet = self._local()
            roll, pitch, yaw = self._angles()
            data = self._robot.data
            contacts = self._contact.data.net_forces_w[:, self.feet_sensor_ids, 2] > stability['contact_force']
            slips = data.body_lin_vel_w[:, self.feet_ids, :2].norm(dim=-1)
            values = torch.stack((roll*180/math.pi, pitch*180/math.pi,
                data.root_pos_w[:, 2]-self.ground_height(),
                (slips*contacts).sum(-1)/contacts.sum(-1).clamp_min(1),
                data.root_lin_vel_b.norm(dim=-1), data.root_ang_vel_b.norm(dim=-1),
                (data.joint_pos[:, self.leg_ids]-self.default_leg).square().mean(-1).sqrt(),
                (self.actions-self.previous_actions).square().mean(-1).sqrt(),
                self.residual_gate), dim=-1)
            valid = (~completed) & (self.episode_length_buf > 50)
            phase = self.route_phase
            filtered = torch.where(valid[:, None], values, 0.)
            counts[ids, phase] += valid.float()
            sums[ids, phase] += filtered
            squares[ids, phase] += filtered.square()
            maxima[ids, phase] = torch.maximum(maxima[ids, phase], filtered.abs())
            max_hold.copy_(torch.where(~completed, torch.maximum(max_hold, self.success_hold), max_hold))
            max_x.copy_(torch.where(~completed, torch.maximum(max_x, root[:, 0]), max_x))
            done = (self.reset_buf | self.reset_time_outs) & ~completed
            for idx in done.nonzero().flatten().tolist():
                terminal[idx] = {'root_local': root[idx].tolist(),
                    'rpy_deg': [float(a[idx]*180/math.pi) for a in (roll, pitch, yaw)],
                    'height_error_top_m': float(root[idx, 2]-self._top_height()[idx]-.30),
                    'linear_speed_mps': float(values[idx, 4]),
                    'angular_speed_radps': float(values[idx, 5]),
                    'contact_foot_slip_mps': float(values[idx, 3]),
                    'max_continuous_hold_seconds': float(max_hold[idx]),
                    'max_forward_m': float(max_x[idx])}
            return result

        raw._get_rewards = types.MethodType(measured_reward, raw)
        obs, _ = wrapped.reset()
        if args.video:
            root = raw._robot.data.root_pos_w[0].tolist()
            raw.sim.set_camera_view(eye=[root[0]+1.8, root[1]-4.6, root[2]+1.6],
                                    target=[root[0]+1.8, root[1], root[2]+.6])
        rows = {}
        for step in range(raw.max_episode_length+2):
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(policy(obs))
            for record in raw.records:
                idx = record['env']
                if idx not in rows:
                    rows[idx] = dict(record)
                    rows[idx]['terminal_diagnostics'] = terminal.get(idx, {})
                    rows[idx]['termination_causes'] = terminal_causes.get(idx, {})
                    rows[idx]['recovery'] = terminal_recovery.get(idx, {})
                    completed[idx] = True
            if step % 250 == 0:
                print(f'PROBE_STEP={step} COMPLETE={len(rows)}/{n}', flush=True)
            if len(rows) == n:
                break
        rows = [rows.get(i, {'env': i, 'success': False, 'missing_terminal': True}) for i in range(n)]
        summaries = []
        for label, start, end, stage in groups:
            selected = rows[start:end]
            quality = {}
            for phase, phase_name in enumerate(('approach', 'ascend', 'recover', 'hold')):
                count = int(counts[start:end, phase].sum())
                if count:
                    means = (sums[start:end, phase].sum(0)/count).tolist()
                    rms = (squares[start:end, phase].sum(0)/count).sqrt().tolist()
                    peak = maxima[start:end, phase].amax(0).tolist()
                    quality[phase_name] = {'samples': count,
                        'metrics': {name: {'mean': means[j], 'rms': rms[j], 'abs_max': peak[j]}
                                    for j, name in enumerate(names)}}
            summaries.append({'group': label, 'stage': stage, 'episodes': end-start,
                'successes': sum(bool(r['success']) for r in selected),
                'landed': sum(r.get('landing_step', -1) >= 0 for r in selected),
                'strict_completions': sum(bool(r.get('strict_completed')) for r in selected),
                'post_success_failures': sum(bool(r.get('post_success_failed')) for r in selected),
                'failures': sum(bool(r.get('failure')) for r in selected),
                'timeouts': sum(bool(r.get('timeout')) for r in selected),
                'missing_terminal': sum(bool(r.get('missing_terminal')) for r in selected),
                'episodes_with_push': sum(r.get('recovery', {}).get('pushes_after_completion', 0)>0 for r in selected),
                'hard_failures': sum(bool(r.get('recovery', {}).get('hard_failure')) for r in selected),
                'recovery_deadline_failures': sum(r.get('recovery', {}).get('recovery_deadline_failures', 0) for r in selected),
                'quality_by_phase': quality})
        report = {'evaluation_protocol': 'go2-piper-climb-eval-recovery-v1',
            'recovery_settings': monitor.spec.__dict__, 'engine': 'Isaac', 'checkpoint': str(checkpoint),
            'checkpoint_sha256': sha256(checkpoint), 'seed': args.seed,
            'post_success_seconds': 5., 'stair_spec': spec.to_dict(),
            'stability_spec': stability, 'arm_target': [0]*6,
            'physical_randomization': True, 'observation_noise': False, 'action_noise': False,
            'groups': summaries, 'results': rows,
            'note': 'Allow bounded 2-second recovery with 1-second continuous stable confirmation after source 3-second completion; original hard failures remain immediate. First complete episode per environment; deterministic policy; quality excludes first second; no later resets replace failures. Read-only development check; not sim2sim acceptance.'}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2)+'\n')
        print('PROBE_RESULT='+json.dumps([{k: v for k, v in r.items() if k != 'quality_by_phase'}
                                          for r in summaries]), flush=True)
    finally:
        if env is not None:
            env.close()
        app.app.close()


if __name__ == '__main__':
    main()
