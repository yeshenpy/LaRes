import unittest

from reward_scaling import RewardTransform, update_reward_transforms


class RewardScalingTest(unittest.TestCase):
    def test_promoted_elite_keeps_replay_scale_and_offset(self):
        # Generation 1. Both original rewards enter replay unscaled.
        first = [RewardTransform(), RewardTransform()]
        self.assertEqual(first[0](3.0), 3.0)

        # Generation 2. Slot 0 is replaced. Its raw [1, 3] is aligned to [3, 7].
        second = update_reward_transforms(first, [0], {0: (2.0, 1.0)}, 5.0, 2.0)
        replay = [second[0](r) for r in (1.0, 3.0)]
        self.assertEqual(replay, [3.0, 7.0])
        self.assertEqual(second[1](3.0), 3.0)

        # Generation 3. Slot 0 survives and a new target is used for slot 1.
        third = update_reward_transforms(second, [1], {1: (4.0, 2.0)}, 100.0, 6.0)
        self.assertEqual([third[0](r) for r in (1.0, 3.0)], replay)
        self.assertEqual(third[1](6.0), 106.0)
        self.assertEqual(second[1](6.0), 6.0)

    def test_replacement_refits_from_raw_rewards_without_composing(self):
        old = [RewardTransform(2.0, 2.0, 5.0)]
        retained = update_reward_transforms(old, [], {}, 80.0, 9.0)
        self.assertEqual(retained[0](3.0), 7.0)
        replaced = update_reward_transforms(retained, [0], {0: (3.0, 2.0)}, 9.0, 1.0)
        self.assertEqual(replaced[0](3.0), 9.0)
        self.assertEqual(replaced[0](5.0), 10.0)

    def test_human_reference_is_not_an_extra_generated_slot(self):
        old = [RewardTransform() for _ in range(5)]
        stats = {0: (1.0, 2.0), 4: (-3.0, 1.0), 5: (4.0, 1.0)}
        new = update_reward_transforms(old, [4, 0], stats, *stats[5])
        self.assertEqual(len(new), 5)
        self.assertEqual(new[4](-2.0), 5.0)
        self.assertEqual(new[0](-1.0), 3.0)
        self.assertEqual(new[2](9.0), 9.0)

    def test_invalid_replacement_does_not_overwrite_previous_transforms(self):
        old = [RewardTransform(), RewardTransform()]
        for std in (0.0, float("nan"), float("inf")):
            with self.subTest(std=std), self.assertRaisesRegex(ValueError, "slot 1"):
                update_reward_transforms(old, [0, 1], {0: (1.0, 2.0), 1: (0.0, std)}, 5.0, 3.0)
            self.assertEqual(old[0](1.0), 1.0)


if __name__ == "__main__":
    unittest.main()
