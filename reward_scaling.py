"""Reward transforms shared by online sampling and replay relabeling."""

from dataclasses import dataclass
from math import isfinite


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
    for index in replaced:
        mean, std = new_stats[index]
        if not all(map(isfinite, (mean, std, elite_mean, elite_std))) or std <= 0:
            raise ValueError(f"Cannot fit reward transform for slot {index}: "
                             f"source=({mean}, {std}), target=({elite_mean}, {elite_std})")
        updated[index] = RewardTransform(mean, elite_std / std, elite_mean)
    return updated
