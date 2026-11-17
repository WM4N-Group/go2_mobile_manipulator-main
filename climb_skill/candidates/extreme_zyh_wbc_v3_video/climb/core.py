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








def relative_height_scan(root_z, hits_z, base_height):
    """Body-relative heights; invalid rays use a conservative low-surface value."""
    relative=root_z[:,None]-base_height-hits_z
    return torch.nan_to_num(relative,nan=1.,posinf=1.,neginf=1.).clamp(-1.,1.)






def surface_height(x, height, count, spec):
    reached=(torch.floor((x-spec.approach)/spec.tread_depth)+1).clamp_min(0)
    return torch.minimum(reached,count[:,None])*height[:,None]


APPROACH, ASCEND, RECOVER, HOLD = range(4)


@dataclass
class StabilitySpec:
    """Candidate thresholds, not a claim of validated WBC-level stability."""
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
        return self

    def to_dict(self):
        return asdict(self)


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
