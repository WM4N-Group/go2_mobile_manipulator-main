import unittest
import torch
from recovery import RecoveryMonitor, RecoverySpec


class RecoveryTests(unittest.TestCase):
    def setup_monitor(self, n=1):
        self.monitor = RecoveryMonitor(n, 'cpu', .02)
        self.state = (torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.bool),
                      torch.full((n,), -1, dtype=torch.long), torch.zeros(n, dtype=torch.bool))
        self.step = -1

    def tick(self, stable=True, failure=False):
        self.step += 1
        n = len(self.state[0])
        stable = torch.as_tensor(stable, dtype=torch.bool).expand(n)
        failure = torch.as_tensor(failure, dtype=torch.bool).expand(n)
        result = self.monitor.advance(*self.state, stable, failure,
            torch.full((n,), self.step), .02, 3., 5.)
        self.state = result[:4]
        return result[-1]

    def complete(self):
        for _ in range(150):
            self.tick()
        self.assertTrue(self.state[1].all())

    def push(self, ids=None):
        ids = torch.arange(len(self.state[0])) if ids is None else torch.tensor(ids)
        self.monitor.notify_push(ids, torch.full_like(self.state[0], self.step))

    def test_initial_dwell_still_requires_three_uninterrupted_seconds(self):
        self.setup_monitor()
        for _ in range(100): self.tick()
        self.tick(False)
        for _ in range(149): self.tick()
        self.assertFalse(self.state[1].item())
        self.tick()
        self.assertTrue(self.state[1].item())

    def test_stable_episode_needs_original_dwell_plus_five_seconds(self):
        self.setup_monitor()
        for _ in range(399): self.assertFalse(self.tick().item())
        self.assertTrue(self.tick().item())

    def test_push_is_allowed_and_recovery_confirmed(self):
        self.setup_monitor(); self.complete(); self.push()
        for _ in range(20):
            self.assertFalse(self.tick(False).item())
            self.assertFalse(self.state[3].item())
        for _ in range(50): self.tick()
        self.assertEqual(self.monitor.recoveries.item(), 1)
        self.assertFalse(self.monitor.pending.item())
        while self.step < 399: result = self.tick()
        self.assertTrue(result.item())

    def test_deadline_fails_without_recovery_and_stays_failed(self):
        self.setup_monitor(); self.complete(); self.push()
        for _ in range(99): self.tick(False)
        self.assertFalse(self.state[3].item())
        self.tick(False)
        self.assertTrue(self.state[3].item())
        for _ in range(300): self.assertFalse(self.tick().item())
        self.assertEqual(self.monitor.deadline_failures.item(), 1)

    def test_confirmation_can_finish_exactly_at_deadline(self):
        self.setup_monitor(); self.complete(); self.push()
        for _ in range(50): self.tick(False)
        for _ in range(50): self.tick()
        self.assertFalse(self.state[3].item())
        self.assertFalse(self.monitor.pending.item())

    def test_intermittent_stability_cannot_manufacture_confirmation(self):
        self.setup_monitor(); self.complete(); self.push()
        for i in range(100): self.tick(i % 2 == 0)
        self.assertTrue(self.state[3].item())
        self.assertEqual(self.monitor.recoveries.item(), 0)

    def test_late_push_extends_episode_until_recovery_confirmation(self):
        self.setup_monitor(); self.complete()
        while self.step < 390: self.tick()
        self.push()
        for _ in range(20): self.assertFalse(self.tick(False).item())
        for _ in range(49): self.assertFalse(self.tick().item())
        self.assertTrue(self.tick().item())
        self.assertEqual(self.step, 460)

    def test_repeated_push_does_not_move_existing_deadline(self):
        self.setup_monitor(); self.complete(); self.push()
        for _ in range(90): self.tick(False)
        self.push()
        for _ in range(10): self.tick()
        self.assertTrue(self.state[3].item())
        self.assertEqual(self.monitor.started.item(), 149)

    def test_hard_failure_is_never_reported_as_success(self):
        self.setup_monitor(); self.complete()
        while self.step < 398: self.tick()
        self.assertFalse(self.tick(failure=True).item())

    def test_natural_interruption_also_has_bounded_recovery(self):
        self.setup_monitor(); self.complete()
        self.tick(False)
        for _ in range(50): self.tick()
        self.assertEqual(self.monitor.recoveries.item(), 1)
        self.assertEqual(self.monitor.events[0][0]['cause'], 'stability_interruption')

    def test_environment_states_and_resets_are_independent(self):
        self.setup_monitor(2); self.complete(); self.push([1])
        for _ in range(100): self.tick([True, False])
        self.assertEqual(self.state[3].tolist(), [False, True])
        saved = self.monitor.snapshot(1)
        self.monitor.reset(torch.tensor([1]))
        self.assertTrue(self.monitor.known_completed[0])
        self.assertFalse(self.monitor.known_completed[1])
        self.assertEqual(saved['recovery_deadline_failures'], 1)
        self.assertEqual(self.monitor.events[1], [])

    def test_invalid_durations_rejected(self):
        for spec in (RecoverySpec(recovery_seconds=0), RecoverySpec(monitor_seconds=float('nan')),
                     RecoverySpec(confirmation_seconds=3)):
            with self.assertRaises(ValueError): spec.validate()


if __name__ == '__main__': unittest.main()
