# Appended to each candidate script before it runs in a separate process.
import argparse
import inspect
import pickle

import numpy as np

from reward_scaling import usable_reward_stats, usable_reward_value


parser = argparse.ArgumentParser()
parser.add_argument('path')
parser.add_argument('--require-variation', action='store_true')
args = parser.parse_args()
with open(args.path, 'rb') as f:
    temp_org_info_list = pickle.load(f)

input_names = inspect.getfullargspec(compute_reward).args
rewards = []
for info in temp_org_info_list:
    value = compute_reward(*(info[name] for name in input_names))[0]
    if not isinstance(value, float) or not usable_reward_value(value):
        raise SystemExit("Candidate reward must be a scalar float safe for squared loss.")
    if args.require_variation:
        rewards.append(value)

# Only replacements are normalized. The initial probe can miss sparse successes.
if args.require_variation and (not rewards or min(rewards) == max(rewards)
                               or not usable_reward_stats(np.mean(rewards), np.std(rewards))):
    raise SystemExit("Cannot normalize this candidate on the current replay buffer.")
print("Success!")
