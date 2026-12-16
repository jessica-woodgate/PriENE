"""
The ways of computing the metrics (docs/data_analysis.md, "Ways of computing the metrics"; harvest.CALCULATIONS and
calculation_tables, and how src/data_analysis/multiseed_analysis.py analyses each). First, on a small hand-made agent report with known
answers. Episode 1 has three agents:
    agent 0 lives all 3 days: days_left_to_live 5, 4, 3; carried 1, 0, 0 and eaten 0, 1, 2, so berries so far 1, 1, 2 (accumulating)
    agent 1 dies on day 2:    days_left_to_live 2, 0; no berries
    agent 2 dies on day 1:    days_left_to_live 6 (it dies holding a berry: health 0, the berry's 6 days still counted); carried 1
so the living agents are {0, 1, 2} on day 1, {0, 1} on day 2 and {0} on day 3 (one living agent: no Gini). Episode 2 has two agents
alive for one day with 3 days left each. Then, the whole analysis on the synthetic experiment of test_multiseed_analysis.py
"""
import os

import numpy as np
import pandas as pd
import pytest

from src.data_analysis import multiseed_analysis as msa
from src.data_analysis.environments import harvest
from src.inequality import gini
from tests.test_multiseed_analysis import AGGREGATIONS, aggregation_experiment  # noqa: F401 (a fixture)

ROWS = [  # agent_id, episode, day, berries (carried), berries_consumed, days_left_to_live
    (0, 1, 1, 1, 0, 5), (1, 1, 1, 0, 0, 2), (2, 1, 1, 1, 0, 6),
    (0, 1, 2, 0, 1, 4), (1, 1, 2, 0, 0, 0),
    (0, 1, 3, 0, 2, 3),
    (0, 2, 1, 0, 0, 3), (1, 2, 1, 0, 0, 3)]


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "agent_reports_test.csv"
    pd.DataFrame(ROWS, columns=["agent_id", "episode", "day", "berries", "berries_consumed", "days_left_to_live"]).to_csv(path, index=False)
    return str(path)


@pytest.fixture
def tables(report):
    tables = harvest.calculation_tables(report)
    steps = harvest.step_values(harvest.read_agent_report(report))
    tables["step_table"] = harvest.step_metrics(steps)
    tables["by"] = {name: table.set_index("episode") for name, table in tables["episodes"].items()}
    return tables


def step(tables, episode, day):
    table = tables["step_table"]
    return table[(table["episode"] == episode) & (table["day"] == day)].iloc[0]


def test_a_dead_agent_is_left_out_of_later_steps_not_counted_as_0(tables):
    assert [step(tables, 1, day)["living_agents"] for day in (1, 2, 3)] == [3, 2, 1]
    day2 = step(tables, 1, 2)
    #agents 0 and 1: agent 2, dead since day 1, would make the Gini 2/3 if counted as 0
    assert (day2["M2_minimum_days_left"], day2["M3_maximum_days_left"], day2["M4_total_days_left"]) == (0, 4, 4)
    assert day2["M1_inequality_days_left"] == pytest.approx(0.5) and day2["M1_inequality_berries"] == pytest.approx(0.5)
    day1 = step(tables, 1, 1)
    assert day1["M1_inequality_days_left"] == pytest.approx(8 / 39) == pytest.approx(gini([5, 2, 6]))
    assert (day1["M2_minimum_days_left"], day1["M3_maximum_days_left"], day1["M4_total_days_left"]) == (2, 6, 13)


def test_a_step_with_one_living_agent_has_no_gini_but_has_m2_to_m4(tables):
    day3 = step(tables, 1, 3)
    assert day3["living_agents"] == 1
    assert np.isnan(day3["M1_inequality_days_left"]) and np.isnan(day3["M1_inequality_berries"])
    assert (day3["M2_minimum_days_left"], day3["M3_maximum_days_left"], day3["M4_total_days_left"]) == (3, 3, 3)
    assert (day3["M2_minimum_berries"], day3["M4_total_berries"]) == (2, 2)
    #step_mean's and step_total's M1 are over the two steps that have one
    assert tables["by"]["step_mean"].loc[1, "M1_inequality_days_left"] == pytest.approx((8 / 39 + 0.5) / 2)
    assert tables["by"]["step_total"].loc[1, "M1_inequality_days_left"] == pytest.approx(8 / 39 + 0.5)


def test_berries_so_far_accumulate_eaten_and_carried(report, tables):
    steps = harvest.step_values(harvest.read_agent_report(report))
    assert steps[(steps["episode"] == 1) & (steps["agent_id"] == 0)]["berries"].tolist() == [1, 1, 2]
    #per step over the living agents: day 1 {1, 0, 1}, day 2 {1, 0}, day 3 {2}
    assert [step(tables, 1, day)["M4_total_berries"] for day in (1, 2, 3)] == [2, 1, 2]
    assert step(tables, 1, 1)["M1_inequality_berries"] == pytest.approx(1 / 3)
    assert tables["by"]["step_mean"].loc[1, "M3_maximum_berries"] == pytest.approx(4 / 3)
    assert tables["by"]["step_total"].loc[1, "M4_total_berries"] == 5


def test_step_mean_and_step_total_average_and_total_over_the_episodes_steps(tables):
    mean, total = tables["by"]["step_mean"], tables["by"]["step_total"]
    assert total.loc[1, "M4_total_days_left"] == 20 and mean.loc[1, "M4_total_days_left"] == pytest.approx(20 / 3)
    assert mean.loc[1, "M2_minimum_days_left"] == pytest.approx(5 / 3) and total.loc[1, "M2_minimum_days_left"] == 5
    assert mean.loc[2, "M1_inequality_days_left"] == 0 and total.loc[2, "M4_total_days_left"] == 6
    #every calculation's metrics under the main metrics' names
    assert list(mean.columns) == harvest.PER_STEP_METRICS


def test_agent_mean_is_the_metrics_of_each_agents_average_over_its_living_steps(tables):
    agent_mean = tables["by"]["agent_mean"]
    #averages: days left 4, 1, 6; berries so far 4/3, 0, 1
    assert (agent_mean.loc[1, "M2_minimum_days_left"], agent_mean.loc[1, "M3_maximum_days_left"],
            agent_mean.loc[1, "M4_total_days_left"]) == (1, 6, 11)
    assert agent_mean.loc[1, "M1_inequality_days_left"] == pytest.approx(gini([4, 1, 6]))
    assert agent_mean.loc[1, "M4_total_berries"] == pytest.approx(7 / 3)


def test_the_original_and_shared_metrics_are_episode_metrics_and_the_checks_pass(report, tables):
    main = harvest.episode_metrics(report).set_index("episode")
    rebuilt = tables["by"]["agent_totals"].join(tables["shared"].set_index("episode"))
    for metric in harvest.METRICS:
        assert rebuilt[metric].tolist() == pytest.approx(main[metric].tolist()), metric
    assert set(tables["shared"].columns) - {"episode"} == {"M1_inequality_days_alive", "M2_minimum_days_alive", "M4_total_days_alive",
                                                          "M5_robustness"}
    assert max(tables["checks"].values()) == 0 and len(tables["checks"]) == 10


def test_a_check_that_fails_stops_the_analysis(report):
    agents = harvest.read_agent_report(report)
    values = harvest.agent_values(agents)
    steps = harvest.step_values(agents)
    per_step = harvest.step_metrics(steps).groupby("episode")
    step_total = pd.DataFrame({m: per_step[m].sum(min_count=1) for m in harvest.PER_STEP_METRICS})
    per_agent = harvest.agent_averages(steps)
    original = harvest._variables_table(values.groupby("episode"))
    assert max(harvest.check_calculations(original, step_total, per_agent, values).values()) == 0
    wrong = original.copy()
    wrong.loc[1, "M4_total_days_left"] += 1
    with pytest.raises(AssertionError, match="step_total M4_total_days_left"):
        harvest.check_calculations(wrong, step_total, per_agent, values)
    wrong = original.copy()
    wrong.loc[2, "M2_minimum_berries"] = 5
    with pytest.raises(AssertionError, match="M2_minimum_berries"):
        harvest.check_calculations(wrong, step_total, per_agent, values)


def test_the_10th_percentile_calculations_give_each_agent_episodes_value(tables):
    p10 = tables["agents"]["agent_p10"].set_index(["episode", "agent_id"])
    #days left totals: 12, 2, 6 (episode 1) and 3, 3 (episode 2); days alive 3, 2, 1 and 1, 1
    assert p10["M2_minimum_days_left"].tolist() == [12, 2, 6, 3, 3] and p10["M2_minimum_days_alive"].tolist() == [3, 2, 1, 1, 1]
    averages = tables["agents"]["agent_mean_p10"].set_index(["episode", "agent_id"])
    assert averages["M2_minimum_days_left"].tolist() == pytest.approx([4, 1, 6, 3, 3])
    long = msa.location_long(tables["agents"]["agent_p10"].assign(society="s", training_seed=1, test_condition="c"),
                             harvest.CALCULATIONS["agent_p10"]["metrics"])
    run = msa.agent_seed_means(long, harvest.percentile_10).set_index("metric")
    assert run.loc["M2_minimum_days_left", "mean"] == pytest.approx(np.percentile([12, 2, 6, 3, 3], 10))
    assert run.loc["M2_minimum_days_left", "sd"] == pytest.approx(np.std([12, 2, 6, 3, 3], ddof=1))
    assert run.loc["M2_minimum_days_left", "agent_episodes"] == 5 and run.loc["M2_minimum_days_left", "episodes"] == 2


def test_each_calculation_takes_the_metrics_it_doesnt_compute_from_its_base_or_the_shared_ones():
    specs = msa.calculation_specs()
    assert list(specs) == ["agent_totals", "step_mean", "step_total", "agent_mean", "agent_p10", "agent_mean_p10"]
    totals = msa.metric_sources(specs, "agent_totals")
    assert totals["M1_inequality_days_left"] == "agent_totals" and totals["M5_robustness"] == msa.SHARED
    #the norms are no main metric (they are described, not tested), so no calculation takes them
    assert totals["M2_minimum_days_alive"] == msa.SHARED and "emerged_norms" not in totals
    p10 = msa.metric_sources(specs, "agent_p10")
    assert p10["M2_minimum_days_left"] == p10["M2_minimum_days_alive"] == "agent_p10"
    assert p10["M1_inequality_days_left"] == "agent_totals" and p10["M5_robustness"] == msa.SHARED
    mean_p10 = msa.metric_sources(specs, "agent_mean_p10")
    assert mean_p10["M2_minimum_berries"] == "agent_mean_p10" and mean_p10["M3_maximum_berries"] == "agent_mean"
    assert mean_p10["M2_minimum_days_alive"] == msa.SHARED
    #naming a calculation brings its bases and the original with it
    assert list(msa.calculation_specs(["agent_mean_p10"])) == ["agent_totals", "agent_mean", "agent_mean_p10"]
    with pytest.raises(ValueError, match="unknown"):
        msa.calculation_specs(["nonsense"])


def test_every_calculation_is_analysed_in_its_own_folder_and_compared_with_the_original(aggregation_experiment):
    _, results = aggregation_experiment
    out, locations = results["out"], results["locations"]
    assert set(locations) == {msa.SHARED} | set(harvest.CALCULATIONS)
    #each calculation chooses PriENE on its own metrics and those it takes from elsewhere: veto, 3 more berries, in every one
    table = results["priene_by_calculation"]
    assert set(table["calculation"]) == set(harvest.CALCULATIONS) and set(table["priene"]) == {"veto"}
    for name in harvest.CALCULATIONS:
        assert os.path.exists(os.path.join(out, f"analysis_{name}", "selection.csv"))
        assert set(locations[name]["seed_means"]["metric"]) == set(harvest.CALCULATIONS[name]["metrics"])
        #the shared metrics' results for this calculation's PriENE, from the same tests
        view = os.path.join(out, "analysis_shared", f"priene_{name}", "priene_contrasts.csv")
        assert os.path.exists(view)
    #the shared metrics are in one place only; a 10th-percentile calculation's view leaves out the M2 it computes itself
    assert "M5_robustness" not in set(locations["agent_totals"]["seed_means"]["metric"])
    p10_view = pd.read_csv(os.path.join(out, "analysis_shared", "priene_agent_p10", "priene_contrasts.csv"))
    totals_view = pd.read_csv(os.path.join(out, "analysis_shared", "priene_agent_totals", "priene_contrasts.csv"))
    assert "M2_minimum_days_alive" not in set(p10_view["metric"]) and "M2_minimum_days_alive" in set(totals_view["metric"])
    #an agent-level calculation's run value is the 10th percentile of its agent-episodes, with their sd
    p10 = locations["agent_p10"]["per_seed"]
    assert (p10["agent_episodes"] == 4 * 10).all()
    comparison = results["comparison"]
    assert set(comparison["view"]) == {"chosen", "original_priene"} and "agent_totals" not in set(comparison["calculation"])
    #the same metric computed the same way gives the same verdict
    same = comparison[~comparison["metric_changed"] & ~comparison["priene_changed"]]
    assert len(same) and same["same_verdict"].all()
    with open(os.path.join(out, "summary.md")) as file:
        summary = file.read()
    assert "## PriENE in each calculation" in summary and "Warning" in summary
    assert os.path.exists(os.path.join(out, "checks.csv")) and len(results["checks"]) == 2 * 4 * 5


def test_the_second_analysis_reads_the_original_metrics_from_the_shared_and_original_folders(aggregation_experiment):
    from src.data_analysis import descriptive_analysis
    _, results = aggregation_experiment
    current, inputs = descriptive_analysis.read_original(results["out"])
    assert set(harvest.METRICS) <= set(current["episodes"].columns) and len(current["episodes"]) == 2 * 4 * 5 * 10
    assert set(current["per_seed"]["metric"]) == set(msa.MAIN_METRICS)
    #PriENE's contrasts on every original metric: agent_totals' own and the shared ones for its PriENE
    assert set(current["priene_contrasts"]["metric"]) == set(msa.MAIN_METRICS)
    assert all(path.startswith(results["out"]) for path in inputs.values())
