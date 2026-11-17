"""Direct-joint Climb fine-tuning, with a zero-arm controller and outcome curriculum."""
from collections import deque
import math
import torch
import policy_contract as spec
from isaaclab.utils import math as math_utils
from isaaclab.sensors import RayCaster
from locomanipulation_teleop_isaaclab.tasks.locomanipulation.locomanipulation_env import LocomotionManipulationEnv
from .core import StairSpec, completion_candidate, route_progress, curriculum_update, relative_height_scan
from .core import StabilitySpec, APPROACH, ASCEND, RECOVER, HOLD, terrain_gate, slew_gate, stable_stance, completion_state
from .rewards import compute_terms, PROGRESS_WEIGHT, SUCCESS_BONUS, FAILURE_PENALTY


class ClimbEnv(LocomotionManipulationEnv):
    def __init__(self,cfg,render_mode=None,**kwargs):
        self.stairs=StairSpec(**cfg.stair_spec).validate()
        self.stability=StabilitySpec(**cfg.stability_spec).validate()
        if cfg.post_success_seconds < 0 or not math.isfinite(cfg.post_success_seconds):
            raise ValueError('Invalid post-success evaluation duration')
        super().__init__(cfg,render_mode,**kwargs)
        # Preserve the WBC observation reference; only actual arm targets change.
        self.motion.poses.zero_()
        self.motion.arm.zero_();self.motion.target.zero_();self.motion.start.zero_()
        self.level=torch.full((self.num_envs,),cfg.initial_stage,device=self.device,dtype=torch.long)
        if cfg.initial_stage not in range(len(self.stairs.heights)):
            raise ValueError('Invalid initial stage')
        self.stage_episodes=torch.zeros_like(self.level)
        self.stage_successes=torch.zeros_like(self.level)
        self.total_episodes=torch.zeros_like(self.level)
        self.success_hold=torch.zeros(self.num_envs,device=self.device)
        self.last_x=torch.zeros_like(self.success_hold)
        self.success=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        self.failure=self.success.clone()
        self.route_phase=torch.full_like(self.level,APPROACH)
        self.hold_steps=torch.zeros_like(self.level)
        self.landing_step=torch.full_like(self.level,-1)
        self.completion_step=torch.full_like(self.level,-1)
        self.task_completed=self.success.clone()
        self.post_success_failed=self.success.clone()
        self.stable_now=self.success.clone()
        self.residual_gate=torch.zeros_like(self.success_hold)
        self.context_version=torch.full_like(self.level,-1)
        self.records=deque(maxlen=4096)
        self.curriculum_enabled=self.stairs.curriculum
        self._climb_ready=True
        # TerrainGenerator assigns columns in proportion order: 4 stairs + 1 flat.
        self.is_stair=self._terrain.terrain_types<4

    def _local(self):
        origins=self._terrain.env_origins
        root=self._robot.data.root_pos_w-origins
        feet=self._robot.data.body_pos_w[:,self.feet_ids]-origins[:,None,:]
        return root,feet

    def _setup_scene(self):
        super()._setup_scene()
        self._parkour_scanner=RayCaster(self.cfg.parkour_scanner)
        self.scene.sensors['parkour_scanner']=self._parkour_scanner

    def _step_counts(self):
        return torch.tensor(self.stairs.steps_by_stage,device=self.device)[self.level]

    def _step_height(self):
        return torch.tensor(self.stairs.heights,device=self.device)[self.level]*self.is_stair

    def _last_riser(self):
        return self.stairs.approach+(self._step_counts()-1)*self.stairs.tread_depth

    def _goal_x(self):
        return self._last_riser()+self.stairs.landing_margin

    def _top_height(self):
        return self._step_height()*self._step_counts()

    def _angles(self):
        angles=math_utils.euler_xyz_from_quat(self._robot.data.root_quat_w)
        return tuple(torch.atan2(a.sin(),a.cos()) for a in angles)

    def _get_observations(self):
        self._update_route_commands()
        base=super()._get_observations()
        scan=relative_height_scan(self._robot.data.root_pos_w[:,2],
            self._parkour_scanner.data.ray_hits_w[...,2],spec.BASE_HEIGHT)
        if scan.shape[-1]!=231:
            raise RuntimeError('Expected a 21 by 11 Parkour terrain scan')
        fresh=self.context_version!=self.common_step_counter
        detected=terrain_gate(scan,self.stability)
        valid=torch.isfinite(self._parkour_scanner.data.ray_hits_w[...,2]).all(-1)
        detected=torch.where(valid,detected,torch.ones_like(detected))
        recovering=self.route_phase>=RECOVER
        blend=((self.episode_length_buf-self.landing_step).float()*self.step_dt/
            self.stability.recovery_seconds).clamp(0.,1.)
        target=torch.where(self.route_phase==ASCEND,torch.ones_like(detected),detected)
        target=torch.where(recovering,1.-blend,target)
        advanced=slew_gate(self.residual_gate,target,self.step_dt,self.stability)
        self.residual_gate[fresh]=advanced[fresh]
        self.context_version[fresh]=self.common_step_counter
        contact=self._contact.data.net_forces_w[:,self.feet_sensor_ids,2]>self.stability.contact_force
        safe=((self.route_phase==APPROACH)&(detected<.01)) | (recovering&contact.all(-1))
        teacher=(1.-self.residual_gate)*(1.-detected)*safe*valid
        context=torch.cat((torch.nn.functional.one_hot(self.route_phase,4).float(),
            self.residual_gate[:,None]),dim=-1)
        return {'policy':torch.cat((base['policy'],scan),dim=-1),
                'critic':torch.cat((base['critic'],scan),dim=-1),
                'climb_context':context,'wbc_teacher_weight':teacher[:,None]}

    def _update_route_commands(self):
        # Set the target before forming the next policy observation.
        root,_=self._local()
        distance=self._goal_x()-root[:,0]
        forward=(distance*.8).clamp(0.,self.stairs.max_speed)
        forward=torch.where(distance<.12,torch.zeros_like(forward),forward)
        _,_,yaw=math_utils.euler_xyz_from_quat(self._robot.data.root_quat_w)
        yaw=torch.atan2(yaw.sin(),yaw.cos())
        command=torch.zeros((self.num_envs,5),device=self.device)
        command[:,0]=forward
        heading=torch.atan2(-root[:,1],distance.clamp_min(.1))
        error=torch.atan2((heading-yaw).sin(),(heading-yaw).cos())
        command[:,2]=(1.5*error).clamp(-.5,.5)
        command[self.route_phase>=RECOVER,:3]=0.
        self.motion.set_commands(command)

    def _get_dones(self):
        failure,_=super()._get_dones()
        root,feet=self._local()
        # A past horizontal impact is not current weight-bearing support.
        contact=self._contact.data.net_forces_w[:,self.feet_sensor_ids,2]>self.stability.contact_force
        outside=(root[:,1].abs()>self.stairs.width/2-.1)|(root[:,0]<-.7)
        failure=failure|outside
        candidate=completion_candidate(root,feet,contact,self._top_height(),self.stairs,self._last_riser())
        ascending=self.is_stair & (root[:,0]>self.stairs.approach-.6) & (self.route_phase<RECOVER)
        self.route_phase[ascending]=ASCEND
        slipped_back=self.is_stair & (self.route_phase>=RECOVER) & (
            (feet[:,:,0].amin(-1)<self._last_riser()+.02)|(root[:,0]<self._last_riser()+.25))
        self.route_phase[slipped_back]=ASCEND
        self.landing_step[slipped_back]=-1
        arrived=candidate & (self.route_phase<RECOVER) & ~failure
        self.route_phase[arrived]=RECOVER
        self.landing_step[arrived]=self.episode_length_buf[arrived]
        speed=self._robot.data.root_lin_vel_b.norm(dim=-1)
        metrics=self.metrics()
        slip=self._robot.data.body_lin_vel_w[:,self.feet_ids,:2].norm(dim=-1).amax(-1)
        posture=(self._robot.data.joint_pos[:,self.leg_ids]-self.default_leg).square().mean(-1).sqrt()
        stable=stable_stance(candidate,metrics['roll'],metrics['pitch'],
            root[:,2]-self._top_height()-spec.BASE_HEIGHT,speed,
            self._robot.data.root_ang_vel_b.norm(dim=-1),slip,posture,
            self.motion.commands[:,:3].norm(dim=-1),self.stability) & ~failure
        self.stable_now=stable
        recovering=self.route_phase>=RECOVER
        self.route_phase[recovering & stable]=HOLD
        self.route_phase[recovering & ~stable]=RECOVER
        # Evaluation stays in the SAME physical episode after strict completion.
        (self.hold_steps,self.task_completed,self.completion_step,
            self.post_success_failed,self.success)=completion_state(
                self.hold_steps,self.task_completed,self.completion_step,self.post_success_failed,
                stable,failure,self.episode_length_buf,self.step_dt,
                self.stairs.hold_seconds,self.cfg.post_success_seconds)
        self.success_hold=self.hold_steps.float()*self.step_dt
        failure |= self.post_success_failed
        self.failure=failure
        return self.failure|self.success,self.episode_length_buf>=self.max_episode_length-1

    def _get_rewards(self):
        terms=compute_terms(self)
        root,_=self._local()
        progress=route_progress(self.last_x,root[:,0],self.step_dt)
        progress*=self.route_phase<RECOVER
        self.last_x[:]=root[:,0]
        for key,value in terms.items():
            if key not in self.episode_metrics:
                self.episode_metrics[key]=torch.zeros(self.num_envs,device=self.device)
            self.episode_metrics[key]+=value*self.step_dt
        reward=sum(terms.values())*self.step_dt+PROGRESS_WEIGHT*progress
        reward+=SUCCESS_BONUS*self.success-FAILURE_PENALTY*self.failure
        if not torch.isfinite(reward).all():
            raise RuntimeError('Non-finite Climb reward')
        return reward

    def _reset_idx(self,env_ids):
        if env_ids is None: env_ids=self._robot._ALL_INDICES
        ready=getattr(self,'_climb_ready',False)
        if ready:
            # Only completed episodes count; explicit initial/reset calls do not.
            finished=self.reset_buf[env_ids] & (self.episode_length_buf[env_ids]>0)
            done_ids=env_ids[finished]
            for idx in done_ids.tolist():
                self.records.append({'env':idx,'episode':int(self.total_episodes[idx]),
                    'stage':int(self.level[idx]),'height':float(self._step_height()[idx]),
                    'stair_count':int(self._step_counts()[idx]),
                    'stairs':bool(self.is_stair[idx]),'success':bool(self.success[idx]),
                    'failure':bool(self.failure[idx]),'timeout':bool(self.reset_time_outs[idx]),
                    'landing_step':int(self.landing_step[idx]),
                    'strict_completion_step':int(self.completion_step[idx]),
                    'strict_completed':bool(self.task_completed[idx]),
                    'post_success_failed':bool(self.post_success_failed[idx]),
                    'post_success_steps':max(0,int(self.episode_length_buf[idx]-self.completion_step[idx])) if self.task_completed[idx] else 0,
                    'final_stable':bool(self.stable_now[idx]),'phase':int(self.route_phase[idx]),
                    'steps':int(self.episode_length_buf[idx])})
            self.total_episodes[done_ids]+=1
            ids=done_ids[self.is_stair[done_ids]]
            self.stage_episodes[ids]+=1
            self.stage_successes[ids]+=self.success[ids].long()
            if self.curriculum_enabled:
                levels,episodes,successes=curriculum_update(self.level[ids],
                    self.stage_episodes[ids],self.stage_successes[ids],self.stairs)
                self.level[ids]=levels;self.stage_episodes[ids]=episodes;self.stage_successes[ids]=successes
            self._terrain.terrain_levels[env_ids]=self.level[env_ids]
            self._terrain.env_origins[env_ids]=self._terrain.terrain_origins[
                self.level[env_ids],self._terrain.terrain_types[env_ids]]
        # Disable the inherited distance-based terrain curriculum. Our levels are
        # updated solely from completed episode success above.
        initialized=self._initialized
        self._initialized=False
        super()._reset_idx(env_ids)
        # The WBC may randomize whole-batch episode ages; Climb starts a full route.
        self.episode_length_buf[env_ids]=0
        self._initialized=initialized or ready
        if ready:
            root=self._robot.data.default_root_state[env_ids].clone()
            root[:,:3]+=self._terrain.env_origins[env_ids]
            root[:,1]+=torch.empty(len(env_ids),device=self.device).uniform_(-self.stairs.lateral_range,self.stairs.lateral_range)
            yaw=torch.empty(len(env_ids),device=self.device).uniform_(-self.stairs.heading_range,self.stairs.heading_range)
            root[:,3:7]=math_utils.quat_from_euler_xyz(torch.zeros_like(yaw),torch.zeros_like(yaw),yaw)
            root[:,7:]=0.
            self._robot.write_root_pose_to_sim(root[:,:7],env_ids)
            self._robot.write_root_velocity_to_sim(root[:,7:],env_ids)
            self.success_hold[env_ids]=0;self.success[env_ids]=False;self.failure[env_ids]=False
            self.route_phase[env_ids]=APPROACH;self.hold_steps[env_ids]=0
            self.landing_step[env_ids]=-1;self.completion_step[env_ids]=-1
            self.task_completed[env_ids]=False;self.post_success_failed[env_ids]=False
            self.stable_now[env_ids]=False;self.residual_gate[env_ids]=0.
            self.context_version[env_ids]=-1
            self.last_x[env_ids]=0.
            self.extras['log'].update({'Climb/mean_level':self.level.float().mean(),
                'Climb/recent_success':sum(r['success'] for r in self.records)/max(1,len(self.records))})

    def curriculum_state(self):
        return {k:getattr(self,k).detach().cpu() for k in
            ('level','stage_episodes','stage_successes','total_episodes')}

    def restore_curriculum(self,state):
        for key in ('level','stage_episodes','stage_successes','total_episodes'):
            value=state[key].to(self.device)
            if value.shape!=getattr(self,key).shape:
                raise ValueError('Resume requires the same environment count')
            getattr(self,key).copy_(value)
        if ((self.level<0)|(self.level>=len(self.stairs.heights))).any():
            raise ValueError('Invalid saved curriculum level')
