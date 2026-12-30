import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from replay_buffer import replay_buffer
from reward_scaling import RewardTransform, update_reward_transforms
from training_utils import (dispatch_workers, install_rollout_actors, rank_population,
                            rollout_rewards, save_evaluated_actor, training_reports)


class TrainingTest(unittest.TestCase):
    def test_scratch_checkpoint_uses_evaluated_slot_before_next_update(self):
        import torch
        agents = [SimpleNamespace(actor_net=torch.nn.Linear(1, 1, bias=False)) for _ in range(4)]
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            for i, agent in enumerate(agents):
                agent.actor_net.weight.fill_(i)
            # Slots 0 and 2 failed evaluation. Slot 3 wins on success despite lower return.
            winner = save_evaluated_actor(agents, [1, 3], [0.5, 1.0], [100, 50], folder, False)
            self.assertEqual(winner, 3)
            agents[3].actor_net.weight.fill_(99)
            for name in ('fixed_model.pt', 'fixed_best_model.pt'):
                self.assertEqual(torch.load(str(Path(folder) / name))['weight'].item(), 3)
            # With no successes, ranking falls back to the environment return.
            winner = save_evaluated_actor(agents, [1, 3], [0., 0.], [100, 50], folder, True)
            self.assertEqual(winner, 1)
            self.assertEqual(torch.load(str(Path(folder) / 'model.pt'))['weight'].item(), 1)
            self.assertFalse((Path(folder) / 'best_model.pt').exists())

    def test_constant_roundoff_and_one_success(self):
        old = [RewardTransform()]
        values = np.full(10000, -0.21000000000000002)
        for mean, std in [(values.mean(), values.std()), (-0.21, 2.78e-17), (0, 0)]:
            with self.assertRaisesRegex(ValueError, "slot 0"):
                update_reward_transforms(old, [0], {0: (mean, std)}, 0., 1.)
        values[-1] = 0.
        transform, = update_reward_transforms(
            old, [0], {0: (values.mean(), values.std())}, 3., 2.)
        self.assertAlmostEqual(transform(values).mean(), 3.)
        self.assertAlmostEqual(transform(values).std(), 2.)

    def test_actor_installed_before_rollout_for_both_population_layouts(self):
        import torch
        for size in (5, 6):
            agents = []
            for i in range(size):
                actor = torch.nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    actor.weight.fill_(i)
                agents.append(SimpleNamespace(actor_net=actor))
            install_rollout_actors(agents, 2, [1, 2])
            for i, agent in enumerate(agents):
                self.assertEqual(agent.actor_net(torch.ones(1)).item(), 1 if i == 1 else 2)
            self.assertNotEqual(agents[0].actor_net.weight.data_ptr(),
                                agents[2].actor_net.weight.data_ptr())

    def test_constant_elite_does_not_erase_other_reward_signals(self):
        old = [RewardTransform(1., 2., 3.), RewardTransform(2., 3., 4.)]
        with self.assertWarnsRegex(RuntimeWarning, "unscaled"):
            fitted = update_reward_transforms(old, [1], {1: (1., 2.)}, 0., 0.)
        self.assertIs(fitted[0], old[0])
        self.assertEqual([fitted[1](x) for x in [0., 1.]], [0., 1.])

    def test_small_denominator_and_large_future_reward(self):
        old = [RewardTransform()]
        for std in (1.95e-23, 4.9e-50):
            with self.assertRaisesRegex(ValueError, "slot 0"):
                update_reward_transforms(old, [0], {0: (std, std)}, -0.37, 0.053)
        fitted = update_reward_transforms(old, [0], {0: (0., 1.e-10)}, 0., 1.)
        self.assertAlmostEqual(fitted[0](1.e-10), 1.)
        invalid = []
        self.assertEqual(rollout_rewards({}, [lambda: (1.e11,)], [[]], invalid, fitted), [0.])
        self.assertEqual(invalid, [0])

    def test_mutating_candidate_cannot_change_replay_or_neighbors(self):
        for fail in (False, True):
            info = {'target': np.array([0., 0., 0.25]), 'extra': [[1.]]}

            def mutate(target, extra):
                target[2] = 0.30
                extra[0][0] = 4.
                if fail:
                    raise ValueError("failure after mutation")
                return target[2], {}

            def read(target, extra):
                return target[2] + extra[0][0], {}

            for functions in ([mutate, read], [read, mutate]):
                invalid = []
                values = rollout_rewards(info, functions, [['target', 'extra']] * 2, invalid)
                self.assertEqual(values[functions.index(read)], 1.25)
                self.assertEqual(invalid, [functions.index(mutate)] if fail else [])
                self.assertEqual(info['target'][2], 0.25)
                self.assertEqual(info['extra'], [[1.]])

    def test_tied_winner_is_retained(self):
        for size in (5, 6):
            best, elites, order = rank_population([1.] * 4 + [.95] * (size - 4),
                                                  [0.] * size, [], 3)
            self.assertEqual(best, 0)
            self.assertEqual(list(elites), [0, 1, 2])
            self.assertEqual(best, order[0])

    def test_failed_loss_sends_one_reply_and_does_not_block_healthy_workers(self):
        replies = queue.Queue()
        invalid = [2]
        for reply in [(0, "nonfinite_loss", "critic"), (2,), (1, "trained")]:
            replies.put(reply)
        self.assertEqual(list(training_reports(replies, 3, {0, 1}, invalid)), [(1, "trained")])
        self.assertEqual(invalid, [2, 0])
        self.assertTrue(replies.empty())
        replies.put((0, "nonfinite_loss", "critic"))
        with self.assertRaisesRegex(RuntimeError, "All active workers"):
            list(training_reports(replies, 1, {0}, []))

    def test_failed_reward_is_disabled_once_and_other_columns_stay_aligned(self):
        for fail_at in (1, 4):
            calls = []
            invalid = []

            def fails(x):
                calls.append(x)
                if x == fail_at:
                    raise ValueError("injected failure")
                return x, {}

            for x in range(1, 7):
                row = rollout_rewards({'x': x}, [fails, lambda v: (2 * v, {})],
                                      [['x'], ['x']], invalid,
                                      [RewardTransform(), RewardTransform(scale=3)])
                self.assertEqual(row, [x if x < fail_at else 0., 6 * x])
            self.assertEqual(invalid, [0])
            self.assertEqual(calls, list(range(1, fail_at + 1)))

    def test_nonfinite_and_missing_inputs_do_not_enter_training(self):
        invalid = []
        rows = rollout_rewards({}, [lambda: (np.nan,), lambda: (np.inf,), lambda x: (x,)],
                               [[], [], ['missing']], invalid)
        self.assertEqual(rows, [0., 0., 0.])
        self.assertEqual(invalid, [0, 1, 2])
        with self.assertRaisesRegex(RuntimeError, "No valid worker"):
            dispatch_workers({}, 3, invalid, replay_buffer(8), 1, [rows])

    def test_invalid_slots_never_win_even_if_elite_count_exceeds_survivors(self):
        for successes in ([0., 0., 0.], [0., 1., 0.]):
            best, elites, ranking = rank_population(successes, [0., -4., 0.], [0, 2], 2)
            self.assertEqual(best, 1)
            self.assertEqual(list(elites), [1])
            self.assertEqual(list(ranking), [1])

    def test_delivery_uses_dispatch_snapshot_and_drains_idle_reply(self):
        invalid = [0]
        replay = replay_buffer(40)
        for i in range(34):
            replay.add({}, i, 0, [0., i, i], i + 1, 0.)
        inbox = {}
        active = dispatch_workers(inbox, 3, invalid, replay, 4, replay.storge[-4:])
        invalid.append(1)  # A policy failed evaluation after this batch was sent.
        for i in range(3):
            self.assertEqual(inbox[i][:2], (34, 0 if i == 0 else 4))
            self.assertEqual(inbox[i][2], replay.storge[-4:])
        replies = queue.Queue()
        for reply in ((2, 'trained'), (0,), (1, 'trained')):
            replies.put(reply)
        self.assertEqual(list(training_reports(replies, 3, active)),
                         [(2, 'trained'), (1, 'trained')])
        self.assertTrue(replies.empty())


if __name__ == "__main__":
    unittest.main()
