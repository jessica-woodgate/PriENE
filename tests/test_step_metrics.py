"""
What happens at each step (src/data_analysis/shared/step_metrics.py), on a hand-made agent report with known answers: two training seeds
of one society of two agents; an agent that dies before its episode ends, an episode that ends after one day, and a step at which one
agent is alive in no episode.
"""
import numpy as np
import pandas as pd
import pytest

from src.data_analysis.environments import harvest
from src.data_analysis.shared import step_metrics as sm
from src.data_analysis.shared.loading import CELL, RUN

COLUMNS = ["agent_id", "episode", "day", "berries", "berries_consumed", "health", "days_left_to_live"]
#seed: rows. Seed 1's episode 1: agent 1 dies on day 2; its episode 2 ends on day 1. Seed 2's only episode: agent 1 dies on day 1
REPORTS = {
    1: [(0, 1, 1, 1, 0, 0.5, 5), (1, 1, 1, 0, 0, 0.2, 2), (0, 1, 2, 0, 1, 0.4, 4), (1, 1, 2, 0, 0, 0.0, 0), (0, 1, 3, 1, 1, 0.3, 3),
        (0, 2, 1, 0, 0, 0.1, 1), (1, 2, 1, 2, 0, 0.4, 4)],
    2: [(0, 1, 1, 0, 2, 0.3, 3), (1, 1, 1, 1, 0, 0.6, 6), (0, 1, 2, 1, 2, 0.2, 2)]}
IDS = {"test_condition": "c", "society": "s"}
EXTRA = list(harvest.EXTRA_VARIABLES)
METRICS = [name for name, _ in harvest.STATISTICS]


def report(seed):
    return pd.DataFrame(REPORTS[seed], columns=COLUMNS)


@pytest.fixture
def sums():
    return pd.concat([sm.step_sums(harvest.step_values(report(seed), EXTRA), harvest).assign(**IDS, training_seed=seed) for seed in REPORTS],
                     ignore_index=True)


@pytest.fixture
def m5(sums):
    episodes = pd.Series({("c", "s", seed): report(seed)["episode"].nunique() for seed in REPORTS}).rename_axis(RUN)
    return sm.living_agents(sums, episodes, 4)


def test_each_agents_mean_is_over_the_episodes_it_is_alive_in_at_the_step(sums):
    means = sm.agent_step_means(sums, CELL, harvest).set_index(["agent_id", "day"])
    assert means.loc[(0, 1), "days_left"] == pytest.approx((5 + 1 + 3) / 3) and means.loc[(0, 1), "n"] == 3
    assert means.loc[(1, 1), "days_left"] == pytest.approx((2 + 4 + 6) / 3)
    #day 2: the step agent 1 dies in (seed 1) counts; the episodes it isn't in don't, as 0 or otherwise
    assert means.loc[(1, 2), ["days_left", "n"]].tolist() == [0, 1] and means.loc[(0, 2), "n"] == 2
    assert (1, 3) not in means.index
    #held plus eaten so far; health
    assert means.loc[(0, 2), "berries"] == pytest.approx((1 + 3) / 2) and means.loc[(0, 2), "health"] == pytest.approx(0.3)


def test_the_step_metrics_are_across_the_agents_means(sums):
    table, _ = sm.agent_step_metrics(sums, 2, harvest)
    value = table.set_index(["metric", "day"])
    #the agents' means are 3 and 4 on day 1, 3 and 0 on day 2
    assert [value.loc[(f"{m}_days_left", 1), "value"] for m in METRICS] == pytest.approx([1 / 14, 3, 4, 7])
    assert [value.loc[(f"{m}_days_left", 2), "value"] for m in METRICS] == pytest.approx([0.5, 0, 3, 3])
    assert value.loc[("M4_total_days_left", 1), ["agents", "n_min", "n_total"]].tolist() == [2, 3, 6]
    #day 3: one agent, so no Gini
    assert np.isnan(value.loc[("M1_inequality_days_left", 3), "value"]) and value.loc[("M4_total_days_left", 3), "value"] == 3


def test_the_band_is_the_sd_of_the_seeds_own_metrics_leaving_out_a_seed_without_every_agent(sums):
    value = sm.agent_step_metrics(sums, 2, harvest)[0].set_index(["metric", "day"])
    #day 1: seed 1's agents' means are 3 and 3, seed 2's 3 and 6
    assert value.loc[("M3_maximum_days_left", 1), "sd"] == pytest.approx(np.std([3, 6], ddof=1)) and value.loc[("M3_maximum_days_left", 1), "seeds"] == 2
    #day 2: agent 1 of seed 2 is dead in its only episode
    assert value.loc[("M3_maximum_days_left", 2), "seeds"] == 1 and np.isnan(value.loc[("M3_maximum_days_left", 2), "sd"])


def test_m5_counts_every_episode_the_ended_ones_as_0(m5):
    table, by_seed = m5
    #3 episodes: 6 agents alive on day 1, 3 on day 2, 1 on day 3, none on day 4
    assert table.sort_values("day")["value"].tolist() == pytest.approx([2, 1, 1 / 3, 0])
    assert by_seed[by_seed["training_seed"] == 1].sort_values("day")["value"].tolist() == pytest.approx([2, 1, 0.5, 0])


def test_the_step_metric_means_are_each_episodes_metric_then_the_runs_then_the_seeds_mean():
    days, episodes = [], []
    for seed in REPORTS:
        steps = harvest.step_values(report(seed), EXTRA)
        ids = {**IDS, "training_seed": seed, "run": str(seed)}
        days.append(harvest.step_days(harvest.step_metrics(steps, EXTRA), EXTRA).assign(**ids))
        last = steps.groupby(["episode", "agent_id"])["day"].max().groupby("episode")
        episodes.append(pd.DataFrame({sm.M5: last.max(), sm.LEAST_DAYS_ALIVE: last.min()}).reset_index().assign(**ids))
    days, episodes = pd.concat(days, ignore_index=True), pd.concat(episodes, ignore_index=True)
    episodes[sm.M6] = 0.0
    table, by_seed = sm.step_metric_means(days, sm.trajectories(days), episodes, 4)
    value = table.set_index(["metric", "day"])["value"]
    #day 1: seed 1's episodes have maxima 5 and 4 and totals 7 and 5, seed 2's 6 and 9
    assert value[("M3_maximum_days_left", 1)] == pytest.approx((4.5 + 6) / 2) and value[("M4_total_days_left", 1)] == pytest.approx((6 + 9) / 2)
    #last days: 3 and 1 in seed 1, 2 in seed 2
    assert [value[(sm.M5, day)] for day in (1, 2, 3, 4)] == pytest.approx([1, 0.75, 0.25, 0])
    m5 = by_seed[by_seed["metric"] == sm.M5]
    assert m5.groupby("training_seed")["value"].sum().tolist() == pytest.approx([2, 2])
    #the first day an agent dies: 2 and 1 in seed 1, 1 in seed 2 (the day it dies on counts as alive)
    assert [value[(sm.M6, day)] for day in (1, 2, 3, 4)] == pytest.approx([1, 0.25, 0, 0])
    assert sm.step_metric_checks("x", table, by_seed, episodes, 4, harvest)["passed"].tolist() == [False, True, True]


def test_survivorship_gives_the_first_day_below_each_share(sums, m5):
    row = sm.survivorship(sm.agent_step_means(sums, CELL, harvest), m5[0], 2).iloc[0]
    assert (row["first_day_below_90pct"], row["first_day_below_75pct"], row["first_day_below_50pct"]) == (2, 2, 3)
    assert row["share_alive_last_day"] == 0 and row["fewest_episodes_behind_an_agent_mean"] == 1


def test_health_is_summed_over_the_steps_alive_and_only_there_when_asked_for(tmp_path):
    path = str(tmp_path / "agent_reports_x.csv")
    report(1).to_csv(path, index=False)
    table, default = harvest.episode_metrics(path, EXTRA).set_index("episode"), harvest.episode_metrics(path).set_index("episode")
    #episode 1: agent 0's 0.5 + 0.4 + 0.3, agent 1's 0.2 + 0
    assert table.loc[1, [f"{m}_health" for m in METRICS]].tolist() == pytest.approx([(1.2 - 0.2) / (2 * 1.4), 0.2, 1.2, 1.4])
    assert list(default.columns) == harvest.METRICS and table[harvest.METRICS].equals(default)
    assert "health" not in harvest.agent_values(report(1)) and "health" not in harvest.step_values(report(1))
