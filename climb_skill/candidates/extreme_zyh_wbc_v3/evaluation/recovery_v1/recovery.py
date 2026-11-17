"""Evaluation-only bounded recovery after landing; no changes to training rules."""
from dataclasses import dataclass, asdict
import math
import torch


@dataclass(frozen=True)
class RecoverySpec:
    monitor_seconds: float = 5.
    recovery_seconds: float = 2.
    confirmation_seconds: float = 1.

    def validate(self):
        values = asdict(self).values()
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Recovery durations must be finite and positive')
        if self.confirmation_seconds > self.recovery_seconds:
            raise ValueError('Stable confirmation must fit inside the recovery deadline')
        return self


class RecoveryMonitor:
    """Drop-in completion_state for an isolated evaluator process.

    Initial completion still needs the source three-second dwell. Afterward, a
    push or stability interruption starts a fixed recovery deadline. Repeated
    pushes/interruptions cannot move an existing deadline. One full second of
    source-defined stable stance must finish before that deadline. Hard failures
    are never suppressed. A late disturbance extends monitoring only until the
    current recovery ends; the environment's source episode timeout still applies.
    """
    def __init__(self, count, device, dt, spec=None):
        self.spec = (spec or RecoverySpec()).validate()
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid control period')
        self.dt = dt
        self.recovery_steps = math.ceil(self.spec.recovery_seconds/dt)
        self.confirm_steps = math.ceil(self.spec.confirmation_seconds/dt)
        self.monitor_steps = math.ceil(self.spec.monitor_seconds/dt)
        self.pending = torch.zeros(count, dtype=torch.bool, device=device)
        self.started = torch.full((count,), -1, dtype=torch.long, device=device)
        self.confirm = torch.zeros(count, dtype=torch.long, device=device)
        self.known_completed = self.pending.clone()
        self.recoveries = self.confirm.clone()
        self.deadline_failures = self.confirm.clone()
        self.pushes = self.confirm.clone()
        self.hard_failure = self.pending.clone()
        self.events = [[] for _ in range(count)]

    def _begin(self, ids, step, cause):
        for idx in ids.tolist():
            when = int(step[idx])
            if not bool(self.pending[idx]):
                self.pending[idx] = True
                self.started[idx] = when
                self.confirm[idx] = 0
                self.events[idx].append({'kind': 'recovery_begin', 'cause': cause, 'step': when})

    def notify_push(self, ids, step, details=None):
        """Call after the original event function, without sampling any RNG."""
        for idx in ids.tolist():
            if bool(self.known_completed[idx]):
                self.pushes[idx] += 1
                self.events[idx].append({'kind': 'push', 'step': int(step[idx]),
                                         'details': details})
        active = ids[self.known_completed[ids]]
        self._begin(active, step, 'push_robot')
        # A second push restarts stable confirmation, but never the deadline.
        self.confirm[active] = 0

    def advance(self, hold_steps, completed, completion_step, post_failed, stable,
                failure, step, dt, hold_seconds, post_seconds):
        if dt != self.dt:
            raise ValueError('Control period changed')
        if not math.isclose(post_seconds, self.spec.monitor_seconds):
            raise ValueError('Environment and evaluation monitor durations differ')
        self.hard_failure.copy_(failure)
        hold_steps = torch.where(stable, hold_steps+1, torch.zeros_like(hold_steps))
        reached = (hold_steps >= math.ceil(hold_seconds/dt)) & ~failure
        first = reached & ~completed
        completion_step = torch.where(first, step, completion_step)
        completed = completed | reached
        self.known_completed.copy_(completed)
        begin = (completed & ~stable & ~failure & ~self.pending & ~post_failed).nonzero().flatten()
        self._begin(begin, step, 'stability_interruption')
        active = self.pending & ~failure & ~post_failed
        self.confirm = torch.where(active & stable, self.confirm+1,
                                   torch.where(active, torch.zeros_like(self.confirm), self.confirm))
        recovered = active & (self.confirm >= self.confirm_steps) & (
            (step-self.started) <= self.recovery_steps)
        for idx in recovered.nonzero().flatten().tolist():
            self.events[idx].append({'kind': 'recovered', 'step': int(step[idx]),
                'confirmation_elapsed_seconds': float((step[idx]-self.started[idx])*dt),
                'stable_confirmation_seconds': self.confirm_steps*dt})
        self.recoveries += recovered.long()
        self.pending[recovered] = False
        expired = active & ~recovered & ((step-self.started) >= self.recovery_steps)
        for idx in expired.nonzero().flatten().tolist():
            self.events[idx].append({'kind': 'recovery_deadline_failed', 'step': int(step[idx])})
        self.deadline_failures += expired.long()
        post_failed = post_failed | expired
        success = completed & ~failure & ~post_failed & ~self.pending & stable & (
            hold_steps >= self.confirm_steps) & ((step-completion_step) >= self.monitor_steps)
        return hold_steps, completed, completion_step, post_failed, success

    def snapshot(self, idx):
        return {'pending_recovery': bool(self.pending[idx]),
                'hard_failure': bool(self.hard_failure[idx]),
                'pushes_after_completion': int(self.pushes[idx]),
                'successful_recoveries': int(self.recoveries[idx]),
                'recovery_deadline_failures': int(self.deadline_failures[idx]),
                'events': list(self.events[idx])}

    def reset(self, ids):
        self.pending[ids] = False
        self.started[ids] = -1
        self.confirm[ids] = 0
        self.known_completed[ids] = False
        self.recoveries[ids] = 0
        self.deadline_failures[ids] = 0
        self.pushes[ids] = 0
        self.hard_failure[ids] = False
        for idx in ids.tolist():
            self.events[idx] = []
