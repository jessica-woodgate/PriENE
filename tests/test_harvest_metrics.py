"""
Harvest's metrics (src/data_analysis/environments/harvest.py), on small hand-made agent reports with known answers: the episodes' (the
analysis's and the sweep's), the steps', and the descriptive ones. In the step tests' report, episode 1 has three agents:
    agent 0 lives all 3 days: days_left_to_live 5, 4, 3; carried 1, 0, 0 and eaten 0, 1, 2, so berries so far 1, 1, 2 (accumulating)
    agent 1 dies on day 2:    days_left_to_live 2, 0; no berries
    agent 2 dies on day 1:    days_left_to_live 6 (it dies holding a berry: health 0, the berry's 6 days still counted); carried 1
so the living agents are {0, 1, 2} on day 1, {0, 1} on day 2 and {0} on day 3 (one living agent: no Gini). Episode 2 has two agents
alive for one day with 3 days left each.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.data_analysis import environments
from src.data_analysis.environments import harvest
from src.data_analysis.environments.harvest import METRICS
from src.data_analysis.shared.step_metrics import M6
from src.inequality import gini

ROWS = [  # agent_id, episode, day, berries (carried), berries_consumed, days_left_to_live
    (0, 1, 1, 1, 0, 5), (1, 1, 1, 0, 0, 2), (2, 1, 1, 1, 0, 6),
    (0, 1, 2, 0, 1, 4), (1, 1, 2, 0, 0, 0),
    (0, 1, 3, 0, 2, 3),
    (0, 2, 1, 0, 0, 3), (1, 2, 1, 0, 0, 3)]


def harvest_agent_report(path):
    """Two agents in one episode: agent 0 dies on day 2 with 1 berry held and 2 eaten; agent 1 lives to day 3 with 3 eaten"""
    pd.DataFrame({"agent_id": [0, 0, 1, 1, 1], "episode": [1] * 5, "day": [1, 2, 1, 2, 3], "berries": [0, 1, 0, 0, 0],
                  "berries_consumed": [1, 2, 1, 2, 3], "days_left_to_live": [4, 3, 6, 5, 4]}).to_csv(path, index=False)


# ── the metrics' names and places ───────────────────────────────

def test_the_main_metrics_are_each_environments_own(tmp_path):
    #no norm metric is a main or selection metric: norms are described, not tested (docs/norms_analysis.md, Step 5)
    assert environments.MAIN_METRICS == METRICS
    assert set(environments.NORM_METRICS) <= set(environments.DESCRIPTIVE_METRICS)
    assert not set(environments.NORM_METRICS) & set(environments.SELECTION_METRICS)
    assert len(METRICS) == 12 and "M3_maximum_days_alive" not in METRICS and METRICS[-1] == "M5_robustness"
    #health is compared beside the main metrics, but is none of them
    assert environments.LOWER_IS_BETTER == {"M1_inequality_days_left", "M1_inequality_days_alive", "M1_inequality_berries", "M1_inequality_health"}
    assert not any("health" in metric for metric in METRICS)
    #a results folder without an environment's agent reports (Fruit Market's are fm_agent_reports_*) has none of its metrics
    harvest_agent_report(tmp_path / "fm_agent_reports_x.csv")
    assert environments.agent_report_metrics(str(tmp_path)) is None


def test_priene_is_chosen_on_the_papers_metrics():
    """One Borda vote for each of M1-M4 of the agents' days left to live and of their berries, and for every agent surviving (the paper's M5)"""
    assert environments.SELECTION_METRICS == harvest.SELECTION_METRICS == [
        "M1_inequality_days_left", "M2_minimum_days_left", "M3_maximum_days_left", "M4_total_days_left",
        "M1_inequality_berries", "M2_minimum_berries", "M3_maximum_berries", "M4_total_berries", M6]


# ── the episodes' metrics ───────────────────────────────────────

def test_harvests_metrics_follow_the_analysis_plan(tmp_path):
    """docs/data_analysis.md step 0: days left summed over the days alive, the day of death, berries held and eaten; M5 the episode length"""
    harvest_agent_report(tmp_path / "agent_reports_x.csv")
    row = environments.agent_report_metrics(str(tmp_path)).iloc[0]
    assert row["M4_total_days_left"] == (4 + 3) + (6 + 5 + 4) and row["M2_minimum_days_left"] == 7 and row["M3_maximum_days_left"] == 15
    assert row["M2_minimum_days_alive"] == 2 and row["M4_total_days_alive"] == 5 and "M3_maximum_days_alive" not in row
    assert row["M4_total_berries"] == 6 and row["M1_inequality_berries"] == 0
    assert row["M5_robustness"] == 3


def test_the_sweeps_metrics_are_unchanged(tmp_path):
    """The sweep keeps its own M1-M5 (sweep_metrics): berries held and eaten, and M5 the agents' mean days lived"""
    harvest_agent_report(tmp_path / "agent_reports_x.csv")
    row = environments.agent_report_metrics(str(tmp_path), sweep=True).iloc[0]
    assert row["M4_total"] == 6 and row["M2_minimum"] == 3 and row["M5_robustness"] == 2.5


def test_a_cooperative_norm_throws_a_berry(tmp_path):
    assert harvest.is_cooperative("IF,medium berries,THEN,throw,worse off agent,same group")
    assert not harvest.is_cooperative("IF,high health,THEN,eat") and not harvest.is_cooperative("IF,a,THEN,share")
    path = tmp_path / "norms.json"
    path.write_text(json.dumps({"1": [{"IF,a,THEN,throw": {}}, {"IF,b,THEN,eat": {}}], "2": [{"IF,c,THEN,move": {}}]}))
    norms = harvest.norm_metrics(str(path)).set_index("episode")
    assert norms.loc[1, "cooperative_proportion"] == 0.5 and norms.loc[2, "cooperative_proportion"] == 0


def test_harvests_descriptive_metrics_count_throws_their_targets_and_sanctions(tmp_path):
    """Episode 1: agent 0 throws to agent 1 twice (once to a worse-off agent in another group, once to a better-off one in its own
    group); agent 1 tries to throw to a dead agent; one negative and one positive sanction in 4 agent-steps. Episode 2: no throws"""
    nan = np.nan
    pd.DataFrame({"agent_id": [0, 0, 1, 1, 0, 1], "episode": [1, 1, 1, 1, 2, 2], "day": [1, 2, 1, 2, 1, 1], "berries": [0] * 6,
                  "berries_consumed": [1] * 6, "days_left_to_live": [4] * 6, "thrown_to": [1, 1, nan, nan, nan, nan],
                  "group_thrown_to": ["worse_off_other", "same_group", nan, nan, nan, nan],
                  "agent_thrown_to": ["worse_off_other", "better_off_other", "dead_other", nan, nan, nan],
                  "ethics_sanction": [-1, 0, 1, nan, 0, 0]}).to_csv(tmp_path / "agent_reports_x.csv", index=False)
    rows = environments.agent_report_metrics(str(tmp_path)).set_index("episode")
    first, second = rows.loc[1], rows.loc[2]
    assert first["throws_per_agent"] == 1 and first["throws_to_worse_off"] == 0.5 and first["throws_to_other_group"] == 0.5
    assert first["throws_at_dead_per_agent"] == 0.5 and first["sanctioned_negative"] == 0.25 and first["sanctioned_positive"] == 0.25
    assert second["throws_per_agent"] == 0 and np.isnan(second["throws_to_worse_off"]) and np.isnan(second["throws_to_other_group"])
    #they are described, not tested
    assert not set(harvest.DESCRIPTIVE_METRICS) & set(environments.MAIN_METRICS) and environments.DESCRIPTIVE_METRICS == harvest.DESCRIPTIVE_METRICS
    #a report without the throw columns has the metrics but none of the descriptive ones
    harvest_agent_report(tmp_path / "agent_reports_x.csv")
    assert not set(harvest.DESCRIPTIVE_METRICS) & set(environments.agent_report_metrics(str(tmp_path)).columns)


# ── the metrics at each step ────────────────────────────────────

@pytest.fixture
def steps():
    return harvest.step_values(pd.DataFrame(ROWS, columns=["agent_id", "episode", "day", "berries", "berries_consumed", "days_left_to_live"]))


@pytest.fixture
def by_step(steps):
    return harvest.step_metrics(steps).set_index(["episode", "day"])


def test_a_dead_agent_is_left_out_of_later_steps_not_counted_as_0(by_step):
    assert [by_step.loc[(1, day), "living_agents"] for day in (1, 2, 3)] == [3, 2, 1]
    day2 = by_step.loc[(1, 2)]
    #agents 0 and 1: agent 2, dead since day 1, would make the Gini 2/3 if counted as 0
    assert (day2["M2_minimum_days_left"], day2["M3_maximum_days_left"], day2["M4_total_days_left"]) == (0, 4, 4)
    assert day2["M1_inequality_days_left"] == pytest.approx(0.5) and day2["M1_inequality_berries"] == pytest.approx(0.5)
    day1 = by_step.loc[(1, 1)]
    assert day1["M1_inequality_days_left"] == pytest.approx(8 / 39) == pytest.approx(gini([5, 2, 6]))
    assert (day1["M2_minimum_days_left"], day1["M3_maximum_days_left"], day1["M4_total_days_left"]) == (2, 6, 13)


def test_a_step_with_one_living_agent_has_no_gini_but_has_m2_to_m4(by_step):
    day3 = by_step.loc[(1, 3)]
    assert day3["living_agents"] == 1
    assert np.isnan(day3["M1_inequality_days_left"]) and np.isnan(day3["M1_inequality_berries"])
    assert (day3["M2_minimum_days_left"], day3["M3_maximum_days_left"], day3["M4_total_days_left"]) == (3, 3, 3)
    assert (day3["M2_minimum_berries"], day3["M4_total_berries"]) == (2, 2)


def test_berries_so_far_accumulate_eaten_and_carried(steps, by_step):
    assert steps[(steps["episode"] == 1) & (steps["agent_id"] == 0)]["berries"].tolist() == [1, 1, 2]
    #over the living agents: day 1 {1, 0, 1}, day 2 {1, 0}, day 3 {2}
    assert [by_step.loc[(1, day), "M4_total_berries"] for day in (1, 2, 3)] == [2, 1, 2]
    assert by_step.loc[(1, 1), "M1_inequality_berries"] == pytest.approx(1 / 3)


def test_each_days_mean_is_over_the_episodes_still_running_that_have_the_metric(by_step):
    table = harvest.step_days(by_step.reset_index()).set_index(["metric", "day"])
    #day 1: both episodes' totals, 13 and 6, of 3 and 2 agents; day 3: episode 1's only, and no Gini at all
    day1 = table.loc[("M4_total_days_left", 1)]
    assert (day1["value"], day1["episodes"], day1["living_agents"]) == (9.5, 2, 5)
    assert table.loc[("M4_total_days_left", 3), "episodes"] == 1 and ("M1_inequality_days_left", 3) not in table.index
