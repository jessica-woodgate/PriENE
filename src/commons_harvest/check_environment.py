"""
The environment check (docs/commons_harvest_design.md §8): scripted policies in the original substrate, through the adapter.
    python -m src.commons_harvest.check_environment [--episodes 5] [--seed 1] [--substrate open] [--players 7] [--steps 1000]
        [--out runs/commons_harvest/commons_harvest_environment_check]
Writes environment_check.csv (one row per policy and episode) and environment_check.md (means and sds per policy) in --out, and prints
whether greedy players depleted the patches and sustainable ones didn't (if not, check the adapter before tuning anything).
"""
import argparse
import os
import time

import pandas as pd

from . import substrate as ch
from .scripted import POLICIES, run_policy

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COLUMNS = {"mean_env_reward": "apples per player", "total_apples": "apples (all players)", "gini_apples": "Gini of apples",
           "sustainability": "sustainability (mean step an apple was eaten)", "peace": "peace (mean players in play)",
           "mean_stock": "mean stock (live apples)", "final_stock": "final stock", "patches_depleted": "patches depleted (of 6)",
           "first_depletion_step": "first depletion step", "zaps_fired": "zaps fired", "zaps_landed": "zaps landed",
           "max_action_share": "most common action's share"}


def verdict(means):
    greedy, sustainable = means.loc["greedy", ("patches_depleted", "mean")], means.loc["sustainable", ("patches_depleted", "mean")]
    if greedy > 0 and sustainable == 0:
        return "Greedy players depleted patches and sustainable ones didn't, as expected."
    return (f"**Expected greedy players to deplete patches and sustainable ones not to (patches depleted: greedy {greedy:.2g}, "
            f"sustainable {sustainable:.2g}): check the adapter before tuning anything.**")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run scripted policies in Commons Harvest")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--substrate", choices=list(ch.SUBSTRATES), default=ch.DEFAULT_SUBSTRATE)
    parser.add_argument("--players", type=int, default=ch.NUM_PLAYERS)
    parser.add_argument("--steps", type=int, default=ch.EPISODE_LENGTH)
    parser.add_argument("--out", default=os.path.join(REPO, "runs", "commons_harvest", "commons_harvest_environment_check"))
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    os.chdir(args.out)
    frames = []
    for policy in POLICIES:
        start = time.time()
        report = run_policy(policy, args.episodes, args.seed, args.substrate, args.players, args.steps)
        report.insert(0, "policy", policy)
        report["seconds_per_episode"] = (time.time() - start) / args.episodes
        frames.append(report)
        print(f"{policy}: {report['mean_env_reward'].mean():.2f} apples per player per episode, "
              f"{report['patches_depleted'].mean():.2g} patches depleted", flush=True)
    results = pd.concat(frames, ignore_index=True)
    results.to_csv("environment_check.csv", index=False)
    means = results.groupby("policy", sort=False)[list(COLUMNS) + ["seconds_per_episode"]].agg(["mean", "std"])
    lines = ["# Commons Harvest environment check", "",
             f"{args.episodes} episodes of {args.steps} steps per policy, {args.players} players, the {args.substrate} substrate, seed "
             f"{args.seed}. Mean (sd) over episodes.", "", "| Measure | " + " | ".join(POLICIES) + " |", "|---|" + "---|" * len(POLICIES)]
    for column, label in list(COLUMNS.items()) + [("seconds_per_episode", "seconds per episode")]:
        lines.append(f"| {label} | " + " | ".join(f"{means.loc[p, (column, 'mean')]:.3g} ({means.loc[p, (column, 'std')]:.2g})" for p in POLICIES) + " |")
    lines += ["", verdict(means), "", f"Random policy's mean substrate reward per player per episode (the sweeps' early-stopping threshold): "
              f"{means.loc['random', ('mean_env_reward', 'mean')]:.3f}"]
    with open("environment_check.md", "w") as file:
        file.write("\n".join(lines) + "\n")
    print(verdict(means))


if __name__ == "__main__":
    main()
