"""Direct-joint Climb fine-tuning, with a zero-arm controller and outcome curriculum."""
from collections import deque
import math
import torch
import policy_contract as spec
from isaaclab.utils import math as math_utils
from isaaclab.sensors import RayCaster
from locomanipulation_teleop_isaaclab.tasks.locomanipulation.locomanipulation_env import LocomotionManipulationEnv
from .core import StairSpec, completion_candidate, relative_height_scan
from .core import StabilitySpec, APPROACH, ASCEND, RECOVER, HOLD, stable_stance, completion_state
from .rewards import compute_terms, terminal_terms
from .settings import METHOD
from .task_rules import failure_terms, curriculum, wbc_flat_mask, crossing_events
from .traversal import traversal_state, curriculum_qualification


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
        self.traversal_contact_age=torch.full((self.num_envs,4),float('inf'),device=self.device)
        self.traversal_hold=torch.zeros_like(self.success_hold)
        self.traversal_reached=self.success.clone()
        self.max_stable_hold=torch.zeros_like(self.success_hold)
        self.records=deque(maxlen=4096)
        self.curriculum_enabled=self.stairs.curriculum
        self._climb_ready=True
        # TerrainGenerator assigns columns in proportion order: 4 stairs + 1 flat.
        self.is_stair=self._terrain.terrain_types<4
        self.penalized_contact_ids=self._contact.find_bodies('.*_thigh|.*_calf')[0]
        self.last_foot_contacts=torch.zeros((self.num_envs,4),dtype=torch.bool,device=self.device)
        self.contact_filt=self.last_foot_contacts.clone()
        self.crossed_edges=torch.zeros((self.num_envs,4,self.stairs.steps),dtype=torch.long,device=self.device)
        self.low_crossings=torch.zeros_like(self.crossed_edges)
        self.flat_surface_gate=torch.zeros(self.num_envs,device=self.device)
        self.previous_leg_target=self.leg_target.clone()
        self.previous_previous_leg_target=self.leg_target.clone()
        self.substep_torques=torch.zeros((self.num_envs,self.cfg.decimation,12),device=self.device)
        self.substep_dof_vel=torch.zeros_like(self.substep_torques)
        self.substep_exceed_dof_pos_limits=torch.zeros_like(self.substep_torques,dtype=torch.bool)
        self.substep_count=0
        self._collect_physics_substeps=False
        original_update=self.scene.update
        def collect_update(dt):
            original_update(dt)
            if self._collect_physics_substeps:
                i=self.substep_count
                if i>=self.cfg.decimation:raise RuntimeError('Unexpected extra physics update')
                data=self._robot.data
                self.substep_torques[:,i]=data.applied_torque[:,self.leg_ids]
                self.substep_dof_vel[:,i]=data.joint_vel[:,self.leg_ids]
                limits=data.joint_pos_limits[:,self.leg_ids]
                middle=limits.mean(-1);half=(limits[:,:,1]-limits[:,:,0])*.45
                q=data.joint_pos[:,self.leg_ids]
                self.substep_exceed_dof_pos_limits[:,i]=(q<middle-half)|(q>middle+half)
                self.substep_count+=1
        self.scene.update=collect_update
        if self.cfg.random_initial_stage:
            self.level[:]=torch.randint(0,METHOD['curriculum']['initial_max_stage']+1,(self.num_envs,),device=self.device)

    def _pre_physics_step(self,actions):
        self.previous_previous_leg_target.copy_(self.previous_leg_target)
        self.previous_leg_target.copy_(self.leg_target)
        self.reward_previous_torques=self._robot.data.applied_torque[:,self.leg_ids].clone()
        self.reward_previous_dof_vel=self._robot.data.joint_vel[:,self.leg_ids].clone()
        self.before_feet=self._local()[1].clone()
        super()._pre_physics_step(actions)
        self.substep_count=0
        self._collect_physics_substeps=True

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
        root,feet=self._local()
        label=wbc_flat_mask(root,feet,self._step_height(),self._step_counts(),self.stairs,self.is_stair)
        return {'policy':torch.cat((base['policy'],scan),dim=-1),
                'critic':torch.cat((base['critic'],scan),dim=-1),
                'wbc_flat_mask':label[:,None]}

    def _update_route_commands(self):
        root,_=self._local()
        delta=torch.zeros_like(root)
        delta[:,0]=self._goal_x()-root[:,0];delta[:,1]=-root[:,1]
        local=math_utils.quat_apply_inverse(self._robot.data.root_quat_w,delta)
        yaw=torch.atan2(local[:,1],local[:,0])
        command=torch.zeros((self.num_envs,5),device=self.device)
        # Keep the WBC's bounded command contract while rewarding goal-directed
        # motion with Extreme's projection formula, not xy speed-error tracking.
        command[:,0]=self.stairs.max_speed
        command[:,2]=yaw.clamp(-.5,.5)
        command[self.route_phase>=RECOVER,:3]=0.
        self.motion.set_commands(command)

    def _get_dones(self):
        self._collect_physics_substeps=False
        roll,pitch,_=self._angles()
        data=self._robot.data
        root,feet=self._local()
        self.failure_terms=failure_terms(roll,pitch,data.root_state_w,data.joint_pos,root[:,2])
        failure=torch.stack(list(self.failure_terms.values())).any(0)
        self.traversal_contact_age,self.traversal_hold,self.traversal_reached=traversal_state(
            self.traversal_contact_age,self.traversal_hold,self.traversal_reached,
            root,feet,self._contact.data.net_forces_w[:,self.feet_sensor_ids],
            data.projected_gravity_b,self._angles()[2],data.joint_pos[:,self.arm_ids].abs().amax(-1),
            failure,self._top_height(),self._last_riser(),self.stairs,self.step_dt)
        foot_contact=self._contact.data.net_forces_w[:,self.feet_sensor_ids].norm(dim=-1)>2.
        self.contact_filt=foot_contact|self.last_foot_contacts
        self.last_foot_contacts=foot_contact
        crossed,low=crossing_events(self.before_feet,feet,self._step_height(),self._step_counts(),self.stairs,self.is_stair)
        self.crossed_edges+=crossed.long();self.low_crossings+=low.long()
        # A past horizontal impact is not current weight-bearing support.
        contact=self._contact.data.net_forces_w[:,self.feet_sensor_ids,2]>self.stability.contact_force
        outside=(root[:,1].abs()>self.stairs.width/2)|(root[:,0]<-self.stairs.spawn_x)|(root[:,0]>self.stairs.length-self.stairs.spawn_x)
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
        self.max_stable_hold=torch.maximum(self.max_stable_hold,self.success_hold)
        failure |= self.post_success_failed
        self.failure=failure
        return self.failure|self.success,(self.episode_length_buf>=self.max_episode_length-1)|outside

    def _get_rewards(self):
        if self.substep_count!=self.cfg.decimation:
            raise RuntimeError('Reward requires fresh physics update')
        terms=compute_terms(self)
        increments={key:value*self.step_dt for key,value in terms.items()}
        increments.update(terminal_terms(self.success,self.failure))
        for key,value in increments.items():
            if key not in self.episode_metrics:
                self.episode_metrics[key]=torch.zeros(self.num_envs,device=self.device)
            self.episode_metrics[key]+=value
        reward=sum(increments.values())
        if not torch.isfinite(reward).all():raise RuntimeError('Nonfinite task reward')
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
                    'traversal_completed':bool(self.traversal_reached[idx]),
                    'curriculum_qualified':bool(curriculum_qualification(self.traversal_reached[idx],self.success[idx],self.failure[idx])),
                    'max_stable_hold_seconds':float(self.max_stable_hold[idx]),
                    'weighted_episode_return':float(sum(v[idx] for v in self.episode_metrics.values())),
                    'post_success_failed':bool(self.post_success_failed[idx]),
                    'post_success_steps':max(0,int(self.episode_length_buf[idx]-self.completion_step[idx])) if self.task_completed[idx] else 0,
                    'final_stable':bool(self.stable_now[idx]),'phase':int(self.route_phase[idx]),
                    'steps':int(self.episode_length_buf[idx]),
                    'crossed_edges_by_foot':self.crossed_edges[idx].tolist(),
                    'low_crossings_by_foot':self.low_crossings[idx].tolist(),
                    'failure_terms':{k:bool(v[idx]) for k,v in getattr(self,'failure_terms',{}).items()},
                    'arm_tracking_max_rad':float(self.metrics()['arm_tracking_error'][idx]),
                    'body_contact_peak_N':float(self._contact.data.net_forces_w_history[idx,:,self.body_sensor_ids].norm(dim=-1).max()),
                    'arm_contact_peak_N':float(self._contact.data.net_forces_w_history[idx,:,self.arm_sensor_ids].norm(dim=-1).max())})
            self.total_episodes[done_ids]+=1
            ids=done_ids[self.is_stair[done_ids]]
            if self.curriculum_enabled:
                new,good,bad=curriculum(self.level[ids],curriculum_qualification(self.traversal_reached[ids],self.success[ids],self.failure[ids]),
                    self.stage_successes[ids],self.stage_episodes[ids],len(self.stairs.heights))
                self.level[ids]=new;self.stage_successes[ids]=good;self.stage_episodes[ids]=bad
            self._terrain.terrain_levels[env_ids]=self.level[env_ids]
            self._terrain.env_origins[env_ids]=self._terrain.terrain_origins[
                self.level[env_ids],self._terrain.terrain_types[env_ids]]
        # Disable the inherited distance-based terrain curriculum. Our levels are
        # updated from V1-style traversal evidence at episode reset, separately
        # from strict stop completion. A later physical failure disqualifies it.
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
            self.stable_now[env_ids]=False
            self.traversal_contact_age[env_ids]=float('inf')
            self.traversal_hold[env_ids]=0;self.traversal_reached[env_ids]=False
            self.max_stable_hold[env_ids]=0
            self.last_x[env_ids]=0.
            self.last_foot_contacts[env_ids]=False;self.contact_filt[env_ids]=False
            self.previous_leg_target[env_ids]=self.leg_target[env_ids]
            self.previous_previous_leg_target[env_ids]=self.leg_target[env_ids]
            self.crossed_edges[env_ids]=0;self.low_crossings[env_ids]=0
            self.extras['log'].update({'Climb/mean_level':self.level.float().mean(),
                'Climb/max_level':self.level.max(),
                'Climb/landing_rate':sum(r['landing_step']>=0 for r in self.records)/max(1,len(self.records)),
                'Climb/physical_failure_rate':sum(r['failure'] for r in self.records)/max(1,len(self.records)),
                'Climb/recent_success':sum(r['success'] for r in self.records)/max(1,len(self.records)),
                'Climb/traversal_rate':sum(r['traversal_completed'] for r in self.records)/max(1,len(self.records)),
                'Curriculum/qualified_rate':sum(r['curriculum_qualified'] for r in self.records)/max(1,len(self.records)),
                'Climb/max_stable_hold_seconds':sum(r['max_stable_hold_seconds'] for r in self.records)/max(1,len(self.records))})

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
