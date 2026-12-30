"""Reward transforms shared by online sampling and replay relabeling."""

from dataclasses import dataclass
from math import isfinite
from sys import float_info
from warnings import warn


def usable_reward_stats(mean, std):
    """Use an absolute floor too: a near-zero mean can hide a tiny denominator."""
    return (isfinite(mean) and isfinite(std)
            and std > 32 * float_info.epsilon * max(1.0, abs(mean)))


def usable_reward_value(value):
    """Leave headroom for squaring in float32. SAC checks the actual batch losses."""
    return isfinite(value) and abs(value) < 2.0 ** 63


@dataclass(frozen=True)
class RewardTransform:
    source_mean: float = 0.0
    scale: float = 1.0
    target_mean: float = 0.0

    def __call__(self, raw_reward):
        return (raw_reward - self.source_mean) * self.scale + self.target_mean


def update_reward_transforms(previous, replaced, new_stats, elite_mean, elite_std):
    """Fit only new functions. Retained replay columns already use their old transforms."""
    updated = previous.copy()
    constant_target = False
    for index in replaced:
        mean, std = new_stats[index]
        if (not usable_reward_stats(mean, std) or not isfinite(elite_mean)
                or not isfinite(elite_std) or elite_std < 0
                or not isfinite(float(elite_std) / float(std))):
            raise ValueError(f"Cannot fit reward transform for slot {index}: "
                             f"source=({mean}, {std}), target=({elite_mean}, {elite_std})")
        if not usable_reward_stats(elite_mean, elite_std):
            # A sparse elite with no successes would otherwise erase all new signals.
            constant_target = True
            updated[index] = RewardTransform()
        else:
            updated[index] = RewardTransform(mean, elite_std / std, elite_mean)
    if constant_target:
        warn("Elite reward has no usable variation. Keeping new rewards unscaled.", RuntimeWarning)
    return updated
