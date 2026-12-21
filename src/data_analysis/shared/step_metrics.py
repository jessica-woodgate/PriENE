"""
The metrics at each step of an episode, in both orders of averaging: each agent's mean over episodes first, then the metrics across the
agents (agent_step_metrics); or each episode's metrics first, then their mean over episodes and seeds (step_metric_means). The variables
and the metrics' own code are the environment's (src/data_analysis/environments/: STEP_VARIABLES, EXTRA_VARIABLES, STATISTICS,
variable_metrics, step_days), given as environment.
"""
import pandas as pd

from src.data_analysis.environments import LOWER_IS_BETTER
from src.data_analysis.shared.loading import CELL, RUN

#the two survival metrics' names, whichever the environment: how long an episode lasts, and whether every agent of an episode is alive on
#the last day a run can have (1 or 0; its mean is a share of episodes): its least days alive is every day. The day an agent dies on
#counts as alive
M5 = "M5_robustness"
M6 = "M6_all_survive"
LEAST_DAYS_ALIVE = "M2_minimum_days_alive"
#a step's value counts as well supported (drawn) if every run of the society has at least this many episodes still running
MIN_EPISODES = 50


def step_variables(environment):
    return environment.STEP_VARIABLES + list(environment.EXTRA_VARIABLES)


# ── each agent's mean first ─────────────────────────────────────

def step_sums(steps, environment):
    """One run's sums over episodes of each per-step variable, for each agent and day, and n, the episodes it was alive in that day"""
    by_agent = steps.groupby(["agent_id", "day"])
    return by_agent[step_variables(environment)].sum().assign(n=by_agent.size()).reset_index()


def agent_step_means(sums, keys, environment):
    """Each agent's mean of each per-step variable on each day, over every episode in which it was alive that day (those of the runs in
    each group of keys pooled), and n, how many those were. No row where an agent was alive in none"""
    variables = step_variables(environment)
    pooled = sums.groupby(keys + ["agent_id", "day"])[variables + ["n"]].sum().reset_index()
    for variable in variables:
        pooled[variable] = pooled[variable] / pooled["n"]
    return pooled


def metrics_of_means(means, keys, environment):
    """M1-M4 (the environment's variable_metrics) across the agents' means on each day: one row per group of keys, variable, metric and day,
    with agents (how many have a mean that day) and the fewest and the total agent-episodes behind it. No M1 with fewer than 2 agents"""
    by_day = means.groupby(keys + ["day"])
    counts = pd.DataFrame({"agents": by_day.size(), "n_min": by_day["n"].min(), "n_total": by_day["n"].sum()})
    rows = []
    for variable in step_variables(environment):
        for metric, series in environment.variable_metrics(by_day, variable).items():
            if metric.startswith("M1"):
                series = series.where(counts["agents"] >= 2)
            rows.append(counts.assign(value=series, variable=variable, metric=metric).reset_index())
    return pd.concat(rows, ignore_index=True)[keys + ["variable", "metric", "day", "value", "agents", "n_min", "n_total"]]


def agent_step_metrics(sums, num_agents, environment):
    """
    (The metric of every society on every day, the same for each seed on its own.) value: from the agents' means over all seeds' episodes.
    sd: the standard deviation across seeds of the metric made from each seed's episodes alone (seeds: how many). A seed in which some
    agent was alive in no episode that day is left out of the sd: its metric would be over fewer agents
    """
    table = metrics_of_means(agent_step_means(sums, CELL, environment), CELL, environment)
    by_seed = metrics_of_means(agent_step_means(sums, RUN, environment), RUN, environment)
    by_seed["every_agent"] = by_seed["agents"] == num_agents
    keys = CELL + ["variable", "metric", "day"]
    spread = by_seed[by_seed["every_agent"]].groupby(keys)["value"].agg(sd="std", seeds="count", mean_of_seeds="mean").reset_index()
    return table.merge(spread, on=keys, how="left"), by_seed


def living_agents(sums, episodes_per_run, days):
    """M5 per step: the mean number of agents alive on each day over every episode, those that have ended counting as 0 (value), and its sd
    across seeds. episodes_per_run: each run's number of episodes, indexed by RUN"""
    alive = sums.groupby(RUN + ["day"])["n"].sum().unstack("day").reindex(columns=range(1, days + 1)).fillna(0)
    per_run = alive.div(episodes_per_run.reindex(alive.index), axis=0)
    pooled = alive.groupby(level=CELL).sum().div(episodes_per_run.groupby(level=CELL).sum(), axis=0)
    long = lambda wide, name: wide.rename_axis(columns="day").stack().rename(name)
    table = pd.concat([long(pooled, "value"), long(per_run.groupby(level=CELL).std(), "sd")], axis=1).reset_index()
    return table, long(per_run, "value").reset_index()


def survivorship(means, m5, num_agents):
    """Per society and condition: the first day on which fewer than 90, 75 and 50% of agents were alive, the share alive on the last day,
    and the fewest episodes behind any agent's mean"""
    rows = []
    fewest = means.groupby(CELL)["n"].min()
    for key, group in m5.sort_values("day").groupby(CELL):
        share = group.set_index("day")["value"] / num_agents
        first = {f"first_day_below_{p}pct": share.index[share < p / 100].min() for p in (90, 75, 50)}
        rows.append({**dict(zip(CELL, key)), **first, "share_alive_last_day": share.iloc[-1], "fewest_episodes_behind_an_agent_mean": fewest[key]})
    return pd.DataFrame(rows)


# ── each episode's metrics first ────────────────────────────────

def trajectories(days):
    """
    The per-day step metrics across runs (days: every run's step_days): per society, condition, variable, metric and day, the mean
    (value) and sd across runs of each run's value (its mean over the episodes still running that day), with how many runs have the day, the
    fewest and the total episodes behind it, and the living agents behind it. drawn: every run of the society has at least MIN_EPISODES
    episodes that day
    """
    keys = ["test_condition", "society", "variable", "metric", "day"]
    table = days.groupby(keys).agg(value=("value", "mean"), sd=("value", "std"), runs=("value", "size"), episodes_min=("episodes", "min"),
                                   episodes_total=("episodes", "sum"), living_agents_total=("living_agents", "sum")).reset_index()
    table["living_agents_per_episode"] = table["living_agents_total"] / table["episodes_total"]
    runs_of = days.groupby(["test_condition", "society"])["run"].nunique().rename("society_runs").reset_index()
    table = table.merge(runs_of, on=["test_condition", "society"])
    table["drawn"] = (table["runs"] == table["society_runs"]) & (table["episodes_min"] >= MIN_EPISODES)
    return table


def share_reaching(episodes, days, column):
    """M5 and M6 per step: the share of each run's episodes whose number of days in column is that day or more (so a run's shares add up to
    the column's mean). M5: column is the episode's length, so the episodes still running; M6: its least days alive, so those with every
    agent alive. One row per run and day"""
    by_run = episodes.groupby(RUN)[column]
    shares = pd.concat({day: by_run.agg(lambda last: (last >= day).mean()) for day in range(1, days + 1)}, names=["day"])
    return shares.rename("value").reset_index()[RUN + ["day", "value"]]


def step_metric_means(run_days, per_episode, episodes, days):
    """
    (One row per society, condition, metric and day, the same for each seed.) M1-M4 are the environment's step_days' (each episode's metric
    at the step, averaged over the run's episodes still running; run_days has every run's) and their means over seeds (per_episode:
    trajectories'); M5 and M6 are share_reaching's, and their means over seeds. sd: across seeds
    """
    running = pd.concat([share_reaching(episodes, days, M5).assign(variable="last_day", metric=M5),
                         share_reaching(episodes, days, LEAST_DAYS_ALIVE).assign(variable="least_days_alive", metric=M6)], ignore_index=True)
    columns = ["variable", "metric", "day", "value"]
    by_seed = pd.concat([run_days[RUN + columns + ["episodes"]], running.merge(episodes.groupby(RUN).size().rename("episodes").reset_index(), on=RUN)],
                        ignore_index=True)
    shares = running.groupby(CELL + ["variable", "metric", "day"])["value"].agg(value="mean", sd="std", runs="size").reset_index()
    return pd.concat([per_episode[CELL + columns + ["sd", "runs"]], shares], ignore_index=True), by_seed


# ── the two orders next to each other ───────────────────────────

def compare_orders(agents_first, episodes_first):
    """The two orders of averaging next to each other, per condition and metric: each one's mean over days and societies, the mean over days
    of Spearman's rho between their societies' values, and the share of days on which they have the same best society. Only the days on
    which every society has both"""
    keys = CELL + ["variable", "metric", "day"]
    both = agents_first[keys + ["value"]].merge(episodes_first[episodes_first["drawn"]][keys + ["value"]], on=keys, suffixes=("_agents", "_episodes")).dropna()
    rows = []
    for (condition, variable, metric), group in both.groupby(["test_condition", "variable", "metric"], sort=False):
        wide = group.pivot(index="day", columns="society", values=["value_agents", "value_episodes"]).dropna()
        a, b = wide["value_agents"], wide["value_episodes"]
        best = (lambda t: t.idxmin(axis=1)) if metric in LOWER_IS_BETTER else (lambda t: t.idxmax(axis=1))
        #the first day is left out: every agent starts alike, so the societies are (nearly) tied
        later = a.index > 1
        rho = a[later].rank(axis=1).corrwith(b[later].rank(axis=1), axis=1)
        rows.append({"test_condition": condition, "variable": variable, "metric": metric, "mean_agents_first": a.to_numpy().mean(),
                     "mean_episodes_first": b.to_numpy().mean(), "rank_correlation": rho.mean(),
                     "same_best_society": (best(a[later]) == best(b[later])).mean(), "days": int(later.sum())})
    return pd.DataFrame(rows)


# ── checks ──────────────────────────────────────────────────────

def check_rows(rows):
    """The sanity checks, one row each (check, passed, detail)"""
    return pd.DataFrame(rows, columns=["check", "passed", "detail"]).astype({"passed": bool})


def step_metric_checks(folder, table, by_seed, episodes, days, environment):
    """The sanity checks of step_metric_means (folder: the name of the folder its tables are in)"""
    points = table[table["value"].notna()].groupby(CELL + ["metric"]).size()
    expected = table.groupby(CELL).ngroups * (len(step_variables(environment)) * len(environment.STATISTICS) + 2)
    shares = by_seed[by_seed["metric"] == M5].groupby(RUN)["value"].sum()
    difference = float((shares - episodes.groupby(RUN)[M5].mean()).abs().max())
    last = by_seed[(by_seed["metric"] == M6) & (by_seed["day"] == days)].set_index(RUN)["value"]
    m6_difference = float((last - episodes.groupby(RUN)[M6].mean()).abs().max())
    return check_rows([
        (f"{folder}/ has a value at every step for every metric, society and condition", len(points) == expected and (points == days).all(), f"{days} steps in {len(points)} series"),
        (f"{folder}/'s M5 adds up, over steps, to each run's mean episode length", difference < 1e-9, f"largest difference {difference:g}"),
        (f"{folder}/'s M6 at the last step is each run's M6", m6_difference < 1e-9, f"largest difference {m6_difference:g}")])
