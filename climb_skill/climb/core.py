"""Geometry and episode rules shared by training and independent validation."""
from dataclasses import dataclass, asdict
import math
import torch

@dataclass
class StairSpec:
    heights: tuple = (.10, .15, .20, .25, .30)
    steps: int = 4
    steps_by_stage: tuple = (1, 2, 3, 4, 4)
    tread_depth: float = .30
    width: float = 4.0
    length: float = 10.0
    approach: float = 2.0
    spawn_x: float = 2.0
    landing_margin: float = .65
    hold_seconds: float = 3.0
    max_speed: float = .25
    heading_range: float = .10
    lateral_range: float = .15
    promote_episodes: int = 32
    promote_rate: float = .8
    demote_rate: float = .3
    curriculum: bool = True

    def validate(self):
        if not self.heights or any(not math.isfinite(h) or h < .10 or h > .30 for h in self.heights):
            raise ValueError('Step heights must be finite and in [.10, .30] m')
        if any(a >= b for a,b in zip(self.heights,self.heights[1:])):
            raise ValueError('Curriculum heights must increase strictly')
        if len(self.steps_by_stage)!=len(self.heights) or any(type(n) is not int or not 1<=n<=self.steps for n in self.steps_by_stage):
            raise ValueError('One valid stair count is required per stage')
        if any(a>b for a,b in zip(self.steps_by_stage,self.steps_by_stage[1:])):
            raise ValueError('Stair count curriculum must be nondecreasing')
        if not 1 <= self.steps <= 12 or not .15 <= self.tread_depth <= 1.0:
            raise ValueError('Invalid stair count/tread depth')
        if self.width < 2 or self.approach < 1 or self.spawn_x < 1:
            raise ValueError('Insufficient spawn/stair clearance')
        if self.spawn_x+self.goal_x+1 > self.length:
            raise ValueError('Stairs and landing do not fit the terrain patch')
        if not 0 < self.max_speed <= .5 or self.hold_seconds <= 0:
            raise ValueError('Invalid speed/hold duration')
        if self.promote_episodes < 1 or not 0 <= self.demote_rate < self.promote_rate <= 1:
            raise ValueError('Invalid curriculum thresholds')
        return self

    @property
    def last_riser(self):
        return self.approach+(self.steps-1)*self.tread_depth

    @property
    def goal_x(self):
        return self.last_riser+self.landing_margin

    def to_dict(self):
        return asdict(self)


def stage_index(difficulty, count):
    return min(count-1, max(0, int(float(difficulty)*count)))


def stair_boxes(spec, height, steps=None):
    """Axis-aligned disjoint boxes, coordinate origin at patch lower-left."""
    spec.validate()
    boxes = [((spec.length,spec.width,.10),(spec.length/2,spec.width/2,-.05))]
    steps=spec.steps if steps is None else steps
    first = spec.spawn_x+spec.approach
    # Disjoint tread slabs avoid overlapping coplanar surfaces/internal contacts.
    for i in range(steps):
        start=first+i*spec.tread_depth
        end=start+spec.tread_depth if i+1<steps else spec.length
        top=(i+1)*height
        if top>0:
            boxes.append(((end-start,spec.width,top),((start+end)/2,spec.width/2,top/2)))
    return boxes


def completion_candidate(root_local, feet_local, contact, top_height, spec, last_riser=None):
    """All feet must be beyond the last riser and supported on the final landing."""
    if last_riser is None:
        last_riser=torch.full_like(root_local[:,0],spec.last_riser)
    on_landing=(feet_local[:,:,0]>last_riser[:,None]+.08).all(-1)
    on_landing &= (feet_local[:,:,1].abs()<spec.width/2-.15).all(-1)
    on_landing &= (feet_local[:,:,2]-top_height[:,None]).abs().amax(-1)<.08
    on_landing &= contact.all(-1)
    return on_landing & (root_local[:,0]>(last_riser+spec.landing_margin)-.15)


def update_hold(hold, candidate, speed, dt):
    return torch.where(candidate & (speed<.15), hold+dt, torch.zeros_like(hold))


def route_progress(old, current, dt):
    # Signed increment: retreat and re-approach cannot manufacture net progress.
    return (current-old).clamp(-.5*dt,.5*dt)


def curriculum_update(level, episodes, successes, spec):
    """Update only full outcome windows; failure can never promote a stage."""
    tested=episodes>=spec.promote_episodes
    rate=successes.float()/episodes.clamp_min(1)
    delta=(rate>=spec.promote_rate).long()-(rate<=spec.demote_rate).long()
    new_level=torch.where(tested,(level+delta).clamp(0,len(spec.heights)-1),level)
    return new_level,torch.where(tested,0,episodes),torch.where(tested,0,successes)


def relative_height_scan(root_z, hits_z, base_height):
    """Body-relative heights; invalid rays use a conservative low-surface value."""
    relative=root_z[:,None]-base_height-hits_z
    return torch.nan_to_num(relative,nan=1.,posinf=1.,neginf=1.).clamp(-1.,1.)


def goal_velocity_reward(velocity_xy, delta_xy, command_speed):
    direction=delta_xy/delta_xy.norm(dim=-1,keepdim=True).clamp_min(1.e-5)
    projected=(velocity_xy*direction).sum(-1)
    tracking=torch.minimum(projected,command_speed)/command_speed.clamp_min(.05)
    stopped=torch.exp(-velocity_xy.square().sum(-1)/.02)
    return torch.where(command_speed>.01,tracking,stopped)


def support_edge_penalty(feet, contact, height, count, is_stair, spec):
    risers=spec.approach+torch.arange(spec.steps,device=feet.device)*spec.tread_depth
    active=torch.arange(spec.steps,device=feet.device)[None,:]<count[:,None]
    near=(feet[:,:,0,None]-risers).abs()<.04
    # A foot on a vertical face or swinging over a riser is not support on an edge.
    expected=surface_height(feet[:,:,0],height,count,spec)
    supported=contact & ((feet[:,:,2]-expected).abs()<.06)
    return ((near & active[:,None,:]).any(-1)&supported).float().sum(-1)*is_stair


def surface_height(x, height, count, spec):
    reached=(torch.floor((x-spec.approach)/spec.tread_depth)+1).clamp_min(0)
    return torch.minimum(reached,count[:,None])*height[:,None]


APPROACH, ASCEND, RECOVER, HOLD = range(4)


@dataclass
class StabilitySpec:
    """Candidate thresholds, not a claim of validated WBC-level stability."""
    residual_limit: float = 2.0
    flat_residual_limit: float = .10
    gate_rate: float = 1.0
    recovery_seconds: float = 2.0
    flat_scan_range: float = .03
    stair_scan_range: float = .15
    teacher_loss_coef: float = 1.0
    max_learning_rate: float = 3.e-4
    roll_limit: float = .10
    pitch_limit: float = .12
    height_error_limit: float = .03
    linear_speed_limit: float = .08
    angular_speed_limit: float = .20
    foot_slip_limit: float = .05
    leg_posture_rms_limit: float = .25
    contact_force: float = 5.0
    command_speed_limit: float = .02

    def validate(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError('Stability settings must be finite and positive')
        if self.flat_residual_limit > self.residual_limit:
            raise ValueError('Flat residual limit cannot exceed stair residual limit')
        if self.flat_scan_range >= self.stair_scan_range:
            raise ValueError('Scan gate thresholds must increase')
        return self

    def to_dict(self):
        return asdict(self)


def terrain_gate(scan, spec):
    span = scan.amax(-1) - scan.amin(-1)
    x = ((span-spec.flat_scan_range)/(spec.stair_scan_range-spec.flat_scan_range)).clamp(0.,1.)
    return x.square()*(3.-2.*x)


def slew_gate(current, target, dt, spec):
    return (current+(target-current).clamp(-spec.gate_rate*dt,spec.gate_rate*dt)).clamp(0.,1.)


def stable_stance(landing, roll, pitch, height_error, linear_speed, angular_speed,
                  max_slip, posture_rms, command_speed, spec):
    return (landing & (roll.abs()<spec.roll_limit) & (pitch.abs()<spec.pitch_limit)
        & (height_error.abs()<spec.height_error_limit) & (linear_speed<spec.linear_speed_limit)
        & (angular_speed<spec.angular_speed_limit) & (max_slip<spec.foot_slip_limit)
        & (posture_rms<spec.leg_posture_rms_limit) & (command_speed<spec.command_speed_limit))


def completion_state(hold_steps, completed, completion_step, post_failed, stable,
                     failure, step, dt, hold_seconds, post_seconds):
    """Integer dwell counters; never erase a failure after first completion."""
    hold_steps=torch.where(stable,hold_steps+1,torch.zeros_like(hold_steps))
    reached=(hold_steps>=math.ceil(hold_seconds/dt)) & ~failure
    first=reached & ~completed
    post_failed=post_failed | (completed & ~stable)
    completion_step=torch.where(first,step,completion_step)
    completed=completed | reached
    success=completed & ~failure & ~post_failed & (
        (step-completion_step)>=math.ceil(post_seconds/dt))
    return hold_steps,completed,completion_step,post_failed,success
