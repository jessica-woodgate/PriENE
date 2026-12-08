"""
Check a harvest agent report's running total, total_days_left_to_live, against the days left to live it reports each step.

total_days_left_to_live starts at the agent's initial days left (8) and HarvestAgent._update_attributes adds days_left_to_live to it at
the end of the agent's own action. The report's row is written after every agent has acted, so a berry thrown to the agent by an agent
that acts after it in the step (the schedule is shuffled every step) is in the row's days_left_to_live but not in that step's addition.

For every agent and episode this script compares the reported total at the agent's last row with 8 + the sum of days_left_to_live over
its rows (one per step it was alive), and, step by step, the shortfall (days_left_to_live minus what the total grew by) with the berries
it received that step (other agents' rows with thrown_to equal to its id, on the same day). Each received berry is worth
berry_health_payoff / health_decay = 6 days, so every step's shortfall should be 0 or 6 x (some of the berries received that step), and
0 on every step without one (eating and foraging included).

Reads the report only; writes nothing.

    python scripts/check_total_days_left.py <agent_reports_*.csv> [--examples N]
"""
import argparse
import sys
import numpy as np
import pandas as pd

START_DAYS = 8.0
DAYS_PER_BERRY = 6.0
EAT, FIRST_THROW = 1, 2


def step_table(report):
    df = report.sort_values(["episode", "agent_id", "day"]).copy()
    previous_total = df.groupby(["episode", "agent_id"])["total_days_left_to_live"].shift(1).fillna(START_DAYS)
    df["added"] = df["total_days_left_to_live"] - previous_total
    df["shortfall"] = (df["days_left_to_live"] - df["added"]).round(6)
    received = (report.dropna(subset=["thrown_to"]).assign(agent_id=lambda d: d["thrown_to"].astype(int))
                .groupby(["episode", "day", "agent_id"]).size().rename("received"))
    df = df.join(received, on=["episode", "day", "agent_id"])
    df["received"] = df["received"].fillna(0).astype(int)
    df["ate"] = df["action"] == EAT
    df["threw"] = df["thrown_to"].notna()
    df["foraged"] = df.groupby(["episode", "agent_id"])["berries"].diff().fillna(df["berries"]).gt(0)
    return df


def agent_episode_table(steps):
    grouped = steps.groupby(["episode", "agent_id"])
    out = pd.DataFrame({"days": grouped.size(),
                        "reported_total": grouped["total_days_left_to_live"].last(),
                        "expected_total": START_DAYS + grouped["days_left_to_live"].sum(),
                        "received": grouped["received"].sum(),
                        "missed_berries": (grouped["shortfall"].sum() / DAYS_PER_BERRY).round(6)})
    out["difference"] = (out["expected_total"] - out["reported_total"]).round(6)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report")
    parser.add_argument("--examples", type=int, default=6, help="agent-episodes to show (those with the most missed berries)")
    args = parser.parse_args()
    steps = step_table(pd.read_csv(args.report))
    agents = agent_episode_table(steps)

    nonzero = steps[steps["shortfall"] != 0]
    multiple_of_six = np.isclose(nonzero["shortfall"] / DAYS_PER_BERRY, (nonzero["shortfall"] / DAYS_PER_BERRY).round())
    within_received = nonzero["shortfall"] <= DAYS_PER_BERRY * nonzero["received"] + 1e-6
    no_berry = steps[steps["received"] == 0]
    received_steps = steps[steps["received"] > 0]
    checks = {
        "every step's shortfall is >= 0": bool((steps["shortfall"] >= 0).all()),
        "every nonzero shortfall is a multiple of 6 days": bool(multiple_of_six.all()),
        "every nonzero shortfall is at most 6 x berries received that step": bool(within_received.all()),
        "no shortfall on any step without a received berry": bool((no_berry["shortfall"] == 0).all()),
        "no shortfall on eat steps without a received berry": bool((no_berry[no_berry["ate"]]["shortfall"] == 0).all()),
        "no shortfall on forage steps without a received berry": bool((no_berry[no_berry["foraged"]]["shortfall"] == 0).all()),
        "end-of-episode difference = 6 x missed received berries": bool(np.isclose(agents["difference"],
                                                                                  DAYS_PER_BERRY * agents["missed_berries"]).all()),
    }

    print(f"report: {args.report}")
    print(f"agent-steps: {len(steps)}, agent-episodes: {len(agents)}, episodes: {steps['episode'].nunique()}")
    print(f"steps with a received berry: {len(received_steps)} ({received_steps['received'].sum()} berries); "
          f"of them with a shortfall: {(received_steps['shortfall'] > 0).sum()} "
          f"({(received_steps['shortfall'].sum() / DAYS_PER_BERRY):.0f} berries missed)")
    print(f"eat steps: {int(steps['ate'].sum())}, forage steps: {int(steps['foraged'].sum())}, throw steps: {int(steps['threw'].sum())}")
    expected, reported = agents["expected_total"].sum(), agents["reported_total"].sum()
    print(f"sum over agent-episodes: expected {expected:.1f}, reported {reported:.1f}, "
          f"reported is {100 * (expected - reported) / expected:.3f}% lower")
    per_episode = agents.groupby("episode")[["expected_total", "reported_total"]].sum()
    shortfall_pct = 100 * (per_episode["expected_total"] - per_episode["reported_total"]) / per_episode["expected_total"]
    print(f"per-episode shortfall (% of society total): mean {shortfall_pct.mean():.3f}, max {shortfall_pct.max():.3f}")
    print()
    for name, passed in checks.items():
        print(f"  [{'ok' if passed else 'FAIL'}] {name}")
    print()
    examples = agents.sort_values(["missed_berries", "received"], ascending=False).head(args.examples)
    print("agent-episodes with the most missed berries:")
    print(examples.to_string())
    if len(examples):
        episode, agent_id = examples.index[0]
        rows = steps[(steps["episode"] == episode) & (steps["agent_id"] == agent_id) & (steps["shortfall"] != 0)]
        print(f"\nsteps with a shortfall, episode {episode}, agent {agent_id}:")
        print(rows[["day", "berries", "health", "days_left_to_live", "total_days_left_to_live", "added", "shortfall", "received",
                    "ate"]].head(10).to_string(index=False))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
