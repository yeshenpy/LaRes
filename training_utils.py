"""Generation changes and rollout bookkeeping shared by both LaRes entry points."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from reward_scaling import usable_reward_value


def local_run_name(args, label):
    # The full experiment label can exceed the filename limit at a generation change.
    suffix = sha256(label.encode('utf-8')).hexdigest()[:12]
    return f"{args.seed}_{args.env_name}_{suffix}"


def invalidate(invalid, index, reason):
    if index not in invalid:
        invalid.append(index)
        print(f"Disabling slot {index} until the next generation: {reason}")


def _reward_input(value):
    # Generated functions may assign to a slice of an observation in place.
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return value.copy()
    return deepcopy(value)


def candidate_reward(info, function, names, transform=None):
    value = function(*(_reward_input(info[name]) for name in names))[0]
    if transform is not None:
        value = transform(value)
    if not np.isscalar(value) or not usable_reward_value(value):
        raise ValueError("reward is not a scalar safe for float32 squared loss")
    return value


def rollout_rewards(info, functions, names, invalid, transforms=None):
    """Keep every column in place. Disabled workers only synchronize replay."""
    rewards = [0.0] * len(functions)
    for i, function in enumerate(functions):
        if i in invalid:
            continue
        transform = None if transforms is None else transforms[i]
        try:
            rewards[i] = candidate_reward(info, function, names[i], transform)
        except Exception as exc:
            invalidate(invalid, i, exc)
    return rewards


def rank_population(successes, rewards, invalid, elite_count):
    valid = np.array([i for i in range(len(rewards)) if i not in invalid], dtype=int)
    if not len(valid):
        raise RuntimeError("No valid policy remains to start the next generation.")
    scores = np.asarray(successes)[valid]
    if np.mean(scores) == 0:
        scores = np.asarray(rewards)[valid]
    # Preserve argmax's first-index tie break in both the winner and elite set.
    ranking = valid[np.argsort(-scores, kind='mergesort')]
    return ranking[0], ranking[:elite_count], ranking


def save_evaluated_actor(population, slots, successes, rewards, model_path, random_init):
    """Save the evaluated policy before worker updates replace its weights."""
    import torch

    winner, _, _ = rank_population(successes, rewards, [], 1)
    slot = slots[winner]
    state = population[slot].actor_net.state_dict()
    prefix = '' if random_init else 'fixed_'
    torch.save(state, Path(model_path) / (prefix + 'model.pt'))
    if successes[winner] == 1.0:
        torch.save(state, Path(model_path) / (prefix + 'best_model.pt'))
    return slot


def install_rollout_actors(agents, best, elites):
    """Mirror the worker actor reset before the main process samples a new arm."""
    state = agents[best].actor_net.state_dict()
    for i, agent in enumerate(agents):
        if i != best and i not in elites:
            agent.actor_net.load_state_dict(state)


def dispatch_workers(parameters, count, invalid, replay, steps, data, *updates):
    # Periodic evaluation may discover more failures after dispatch.
    active = frozenset(i for i in range(count) if i not in invalid)
    if not active or not steps:
        raise RuntimeError("No valid worker or no transitions available for training.")
    for i in range(count):
        parameters[i] = (len(replay.storge), steps if i in active else 0,
                         data, replay.next_idx, *updates)
    return active


def training_reports(queue, count, active, invalid=None):
    """Drain one reply per worker, including replay-only acknowledgements."""
    pending = set(range(count))
    trained = 0
    while pending:
        reply = queue.get()
        i = reply[0]
        if i not in pending or (i in active) != (len(reply) > 1):
            raise RuntimeError(f"Unexpected worker reply from slot {i}")
        pending.remove(i)
        if len(reply) == 3 and reply[1] == "nonfinite_loss":
            if invalid is None:
                raise FloatingPointError(reply[2])
            invalidate(invalid, i, reply[2])
            continue
        if i in active:
            trained += 1
            yield reply
    if active and not trained:
        raise RuntimeError("All active workers failed their SAC loss checks.")
