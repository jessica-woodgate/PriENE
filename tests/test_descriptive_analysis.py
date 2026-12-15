"""
The second analysis (src/data_analysis/descriptive_analysis.py). First, on a hand-made agent report with known answers: two training seeds
of one society of two agents; an agent that dies before its episode ends, an episode that ends after one day, and a step at which one
agent is alive in no episode. Then, the comparison tables on known contrasts, and the whole analysis on a small synthetic experiment.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.data_analysis import descriptive_analysis as da, multiseed_analysis as msa
from src.data_analysis.environments import harvest
from tests.test_multiseed_analysis import write_run

COLUMNS = ["agent_id", "episode", "day", "berries", "berries_consumed", "health", "days_left_to_live"]
#seed: rows. Seed 1's episode 1: agent 1 dies on day 2; its episode 2 ends on day 1. Seed 2's only episode: agent 1 dies on day 1
REPORTS = {
    1: [(0, 1, 1, 1, 0, 0.5, 5), (1, 1, 1, 0, 0, 0.2, 2), (0, 1, 2, 0, 1, 0.4, 4), (1, 1, 2, 0, 0, 0.0, 0), (0, 1, 3, 1, 1, 0.3, 3),
        (0, 2, 1, 0, 0, 0.1, 1), (1, 2, 1, 2, 0, 0.4, 4)],
    2: [(0, 1, 1, 0, 2, 0.3, 3), (1, 1, 1, 1, 0, 0.6, 6), (0, 1, 2, 1, 2, 0.2, 2)]}
IDS = {"test_condition": "c", "society": "s"}


def report(seed):
    return pd.DataFrame(REPORTS[seed], columns=COLUMNS)


@pytest.fixture
def sums():
    return pd.concat([da.step_sums(harvest.step_values(report(seed), da.HEALTH)).assign(**IDS, training_seed=seed) for seed in REPORTS],
                     ignore_index=True)


@pytest.fixture
def m5(sums):
    episodes = pd.Series({("c", "s", seed): report(seed)["episode"].nunique() for seed in REPORTS}).rename_axis(da.RUN)
    return da.living_agents(sums, episodes, 4)


def test_each_agents_mean_is_over_the_episodes_it_is_alive_in_at_the_step(sums):
    means = da.agent_step_means(sums, da.CELL).set_index(["agent_id", "day"])
    assert means.loc[(0, 1), "days_left"] == pytest.approx((5 + 1 + 3) / 3) and means.loc[(0, 1), "n"] == 3
    assert means.loc[(1, 1), "days_left"] == pytest.approx((2 + 4 + 6) / 3)
    #day 2: the step agent 1 dies in (seed 1) counts; the episodes it isn't in don't, as 0 or otherwise
    assert means.loc[(1, 2), ["days_left", "n"]].tolist() == [0, 1] and means.loc[(0, 2), "n"] == 2
    assert (1, 3) not in means.index
    #held plus eaten so far; health
    assert means.loc[(0, 2), "berries"] == pytest.approx((1 + 3) / 2) and means.loc[(0, 2), "health"] == pytest.approx(0.3)


def test_the_step_metrics_are_across_the_agents_means(sums):
    table, by_seed = da.agent_step_metrics(sums, 2)
    value = table.set_index(["metric", "day"])
    #the agents' means are 3 and 4 on day 1, 3 and 0 on day 2
    assert [value.loc[(f"{m}_days_left", 1), "value"] for m in da.STATISTICS] == pytest.approx([1 / 14, 3, 4, 7])
    assert [value.loc[(f"{m}_days_left", 2), "value"] for m in da.STATISTICS] == pytest.approx([0.5, 0, 3, 3])
    assert value.loc[("M4_total_days_left", 1), ["agents", "n_min", "n_total"]].tolist() == [2, 3, 6]
    #day 3: one agent, so no Gini
    assert np.isnan(value.loc[("M1_inequality_days_left", 3), "value"]) and value.loc[("M4_total_days_left", 3), "value"] == 3


def test_the_band_is_the_sd_of_the_seeds_own_metrics_leaving_out_a_seed_without_every_agent(sums):
    table, by_seed = da.agent_step_metrics(sums, 2)
    value = table.set_index(["metric", "day"])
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
        steps = harvest.step_values(report(seed), da.HEALTH)
        ids = {**IDS, "training_seed": seed, "run": str(seed)}
        days.append(harvest.step_days(harvest.step_metrics(steps, da.HEALTH), da.HEALTH).assign(**ids))
        last = steps.groupby(["episode", "agent_id"])["day"].max().groupby("episode")
        episodes.append(pd.DataFrame({da.M5: last.max(), da.LEAST_DAYS_ALIVE: last.min()}).reset_index().assign(**ids))
    days, episodes = pd.concat(days, ignore_index=True), pd.concat(episodes, ignore_index=True)
    episodes[da.M6] = 0.0
    table, by_seed = da.step_metric_means(days, msa.trajectories(days).rename(columns={"mean": "value"}), episodes, 4)
    value = table.set_index(["metric", "day"])["value"]
    #day 1: seed 1's episodes have maxima 5 and 4 and totals 7 and 5, seed 2's 6 and 9
    assert value[("M3_maximum_days_left", 1)] == pytest.approx((4.5 + 6) / 2) and value[("M4_total_days_left", 1)] == pytest.approx((6 + 9) / 2)
    #last days: 3 and 1 in seed 1, 2 in seed 2
    assert [value[(da.M5, day)] for day in (1, 2, 3, 4)] == pytest.approx([1, 0.75, 0.25, 0])
    m5 = by_seed[by_seed["metric"] == da.M5]
    assert m5.groupby("training_seed")["value"].sum().tolist() == pytest.approx([2, 2])
    #the first day an agent dies: 2 and 1 in seed 1, 1 in seed 2 (the day it dies on counts as alive)
    assert [value[(da.M6, day)] for day in (1, 2, 3, 4)] == pytest.approx([1, 0.25, 0, 0])
    assert da.step_metric_checks(table, by_seed, episodes, 4)["passed"].tolist() == [False, True, True]


def test_survivorship_gives_the_first_day_below_each_share(sums, m5):
    row = da.survivorship(da.agent_step_means(sums, da.CELL), m5[0], 2).iloc[0]
    assert (row["first_day_below_90pct"], row["first_day_below_75pct"], row["first_day_below_50pct"]) == (2, 2, 3)
    assert row["share_alive_last_day"] == 0 and row["fewest_episodes_behind_an_agent_mean"] == 1


def test_health_is_summed_over_the_steps_alive_and_only_there_when_asked_for(tmp_path):
    path = str(tmp_path / "agent_reports_x.csv")
    report(1).to_csv(path, index=False)
    table, default = harvest.episode_metrics(path, da.HEALTH).set_index("episode"), harvest.episode_metrics(path).set_index("episode")
    #episode 1: agent 0's 0.5 + 0.4 + 0.3, agent 1's 0.2 + 0
    assert table.loc[1, [f"{m}_health" for m in da.STATISTICS]].tolist() == pytest.approx([(1.2 - 0.2) / (2 * 1.4), 0.2, 1.2, 1.4])
    assert list(default.columns) == harvest.METRICS and table[harvest.METRICS].equals(default)
    assert "health" not in harvest.agent_values(report(1)) and "health" not in harvest.step_values(report(1))


def test_the_comparison_table_is_signed_marked_and_leaves_prienes_own_cell_blank(monkeypatch):
    monkeypatch.setattr(da, "TABLE_METRICS", ["M1_inequality_berries", "M2_minimum_berries"])
    values = {"average": (0.1, 5), "veto": (0.3, 4)}
    long = pd.DataFrame([{"test_condition": "c", "metric": m, "society": s, "value": v + d} for s, pair in values.items()
                         for m, v in zip(da.TABLE_METRICS, pair) for d in (0, 0, 0.03)])
    #average minus veto; PriENE is veto, the second of the pair, so the effects are turned round
    contrasts = pd.DataFrame([{"test_condition": "c", "metric": m, "society_a": "average", "society_b": "veto", "d_episode": d, "p_holm": p}
                              for m, d, p in [("M1_inequality_berries", -0.5, 0.01), ("M2_minimum_berries", 0.4, 0.2)]])
    table = da.comparison(long, contrasts, ["average", "veto"], {"c": "veto"}).set_index(["metric", "column"])
    m1, m2 = table.loc[("M1_inequality_berries", "average")], table.loc[("M2_minimum_berries", "average")]
    assert (m1["effect"], m1["significant"], m1["better_than_priene"], m1["best"]) == (0.5, True, True, True)
    assert (m2["effect"], m2["significant"], m2["better_than_priene"], m2["best"]) == (-0.4, False, False, True)
    assert m1["mean"] == pytest.approx(0.11) and m1["median"] == pytest.approx(0.1)
    assert np.isnan(table.loc[("M1_inequality_berries", "veto"), "effect"]) and not table.loc[("M1_inequality_berries", "veto"), "significant"]
    page = da.table_html(table.reset_index(), "A", "note")
    assert "class='f better'" in page and "+0.50*" in page and "-0.40*" not in page


def test_each_society_is_marked_against_the_best_in_the_metrics_direction():
    #b is clearly different from the others; a and c aren't from each other
    values = {"a": [1.0, 1.2, 1.1], "b": [5.0, 5.1, 5.2], "c": [1.1, 1.1, 1.2]}
    means = pd.DataFrame([{"test_condition": "c", "metric": m, "society": s, "training_seed": i, "mean": v} for m in ["M1_inequality_berries", "M2_minimum_berries"]
                          for s, runs in values.items() for i, v in enumerate(runs)])
    table = da.best_societies(means).set_index(["metric", "society"])
    assert table.loc["M1_inequality_berries", "status"].to_dict() == {"a": da.BEST, "b": da.DIFFERENT, "c": da.NOT_DIFFERENT}
    assert table.loc["M2_minimum_berries", "status"].to_dict() == {"a": da.DIFFERENT, "b": da.BEST, "c": da.DIFFERENT}
    assert table.loc[("M2_minimum_berries", "a"), "difference_from_best"] == pytest.approx(-4) and np.isnan(table.loc[("M2_minimum_berries", "b"), "p_holm"])


SOCIETIES = {s: i for i, s in enumerate(da.PRINCIPLES + da.AGGREGATIONS)}


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """8 societies x 3 seeds x 1 condition, 6 episodes of 4 agents and 5 days (agent 3 dies on day 3 of the odd episodes)"""
    root = tmp_path_factory.mktemp("second") / "exp"
    rng = np.random.default_rng(0)
    for society, effect in SOCIETIES.items():
        for seed in (1, 2, 3):
            rows = [{"agent_id": a, "episode": e, "day": d, "berries": int(rng.integers(0, 3)), "berries_consumed": d + effect, "health": h,
                     "days_left_to_live": round(10 * h)}
                    for e in range(1, 7) for a in range(4) for d in range(1, 6) if not (a == 3 and e % 2 and d > 3)
                    for h in [0.0 if a == 3 and e % 2 and d == 3 else round(0.1 * rng.integers(1, 9) + 0.1 * effect, 1)]]
            run = str(root / "test" / "basic_noseasons" / society / f"train_seed_{seed}")
            write_run(run, "test", society, seed, "basic", rows, [{"episode": e, "mean_reward": 0.0} for e in range(1, 7)])
            with open(os.path.join(run, "run.json")) as file:
                record = json.load(file)
            record["configuration"].update(num_agents=4, max_episodes=6, max_days=5)
            with open(os.path.join(run, "run.json"), "w") as file:
                json.dump(record, file)
    os.makedirs(root / "analysis" / msa.FIRST_ANALYSIS)
    first = msa.analyse(str(root), bootstrap_reps=50, plots=False, aggregations=da.AGGREGATIONS, log=lambda message: None)
    before = {path: msa.file_sha256(path) for path in files(first["out"])}
    return root, first, before, da.analyse(str(root), workers=2, log=lambda message: None)


def files(folder):
    return [os.path.join(root, name) for root, _, names in os.walk(folder) for name in names]


def test_the_first_analysis_is_in_its_own_folder_and_unchanged(whole):
    root, first, before, second = whole
    assert first["out"] == str(root / "analysis" / "analysis_1") and second["out"] == str(root / "analysis" / "analysis_2")
    assert before == {path: msa.file_sha256(path) for path in files(first["out"])}
    assert sorted(os.listdir(root / "analysis")) == ["analysis_1", "analysis_2"]
    with pytest.raises(ValueError, match="never into it"):
        da.analyse(str(root), out=os.path.join(first["out"], "x"), log=lambda message: None)


def test_without_an_analysis_1_folder_the_first_analysis_is_in_analysis(tmp_path):
    assert msa.analysis_folder(str(tmp_path)) == str(tmp_path / "analysis")


def test_the_checks_pass_and_every_output_is_written(whole):
    root, first, _, second = whole
    assert second["checks"]["passed"].all()
    step, episode = os.path.join(second["out"], da.STEP_FOLDER), os.path.join(second["out"], da.EPISODE_FOLDER)
    #one figure per metric: 3 variables x 4, M5 and M6 at every step; those, days alive's 3 more, for the episodes
    assert len(os.listdir(os.path.join(step, "lines"))) == 14
    assert len(os.listdir(os.path.join(episode, "boxplots"))) == 17 == len(da.TABLE_METRICS)
    #agent 3 dies in the odd episodes, so every agent survives in half of them, in every run
    assert (second["m6"]["per_seed"]["mean"] == 0.5).all()
    for folder in [step, episode]:
        assert sorted(os.listdir(os.path.join(folder, "sheets"))) == ["basic_noseasons.pdf", "basic_noseasons.png"]
    #the third folder has both kinds of figure, of the same metrics, and 5 steps' values of each
    metrics = os.path.join(second["out"], da.STEP_METRIC_FOLDER)
    assert len(os.listdir(os.path.join(metrics, "lines"))) == len(os.listdir(os.path.join(metrics, "boxplots"))) == 14
    assert sorted(os.listdir(os.path.join(metrics, "sheets"))) == [f"basic_noseasons_{kind}.{e}" for kind in ("boxplots", "lines") for e in ("pdf", "png")]
    assert len(pd.read_csv(os.path.join(metrics, "step_metrics.csv"))) == 8 * 14 * 5
    with open(os.path.join(second["out"], "provenance.json")) as file:
        record = json.load(file)
    assert "analysis/analysis_1/analysis_agent_totals/selection.csv" in record["analysis_inputs"] and len(record["inputs"]) == 48
    with open(os.path.join(second["out"], "README.md")) as file:
        assert "24 test runs" in file.read()


def test_the_tables_effects_are_the_first_analysiss_and_healths_by_the_same_test(whole):
    _, first, _, second = whole
    totals = first["locations"]["agent_totals"]
    priene = totals["chosen"]["basic_noseasons"][0]
    table = second["comparisons"]["table_b_priene_vs_principles"].set_index(["metric", "society"])
    row = totals["priene"].query("test_condition == 'basic_noseasons' and metric == 'M4_total_berries' and society_b == 'maximin'").iloc[0]
    cell = table.loc[("M4_total_berries", "maximin")]
    assert (cell["effect"], cell["p_holm"]) == pytest.approx((row["d_episode"], row["p_holm"]))
    expected = msa.run_level_contrasts(second["health"]["per_seed"], focal=da.AGGREGATIONS)
    row = expected[(expected["metric"] == "M4_total_health") & (expected["society_a"] == priene) & (expected["society_b"] == "maximin")].iloc[0]
    cell = table.loc[("M4_total_health", "maximin")]
    assert (cell["effect"], cell["p_holm"]) == pytest.approx((row["d_episode"], row["p_holm"]))
