"""
The multi-seed analysis (src/data_analysis/multiseed_analysis.py) on a synthetic experiment with a known difference: society "kind" gives
every agent 2 more berries than "baseline" in every episode, on top of a training-seed effect and a test-episode effect shared by both
(as when both are tested on the same test episodes). The aggregation levels, the mixed model, the paired tests, consistency, norms,
learning curves and the report of incomplete runs and mixed machines are checked.
"""
import json
import os
import numpy as np
import pandas as pd
import pytest
from src.data_analysis import environments, multiseed_analysis as msa
from src.data_analysis.environments import harvest
from src.data_analysis.environments.harvest import METRICS
from src.run_record import write_status

SEEDS = [1, 2, 3, 4, 5]
EPISODES = 20
CONDITION = "colours_4agents_10days"
EFFECT = 2
#the society's total berries (M4 of berries), which "kind" raises by 4 x EFFECT
BERRIES = "M4_total_berries"


def write_run(folder, mode, society, seed, condition, agent_rows=None, episode_rows=None, norms=None, train_rewards=None,
              status="complete", architecture="arm64"):
    os.makedirs(os.path.join(folder, "data", "results", "current_run"), exist_ok=True)
    with open(os.path.join(folder, "run.json"), "w") as file:
        json.dump({"configuration": {"mode": mode, "society": society, "seed": seed, "condition": condition},
                   "machine": {"architecture": architecture, "gpus": []}}, file)
    write_status(folder, status, **({"pid": 999999} if status == "running" else {}))
    results = os.path.join(folder, "data", "results", "current_run")
    if agent_rows is not None:
        pd.DataFrame(agent_rows).to_csv(os.path.join(results, f"agent_reports_colours_{society}.csv"), index=False)
        pd.DataFrame(episode_rows).to_csv(os.path.join(results, f"model_episode_reports_colours_{society}.csv"), index=False)
    if norms is not None:
        with open(os.path.join(results, f"colours_{society}_emerged_norms.json"), "w") as file:
            json.dump(norms, file)
    if train_rewards is not None:
        pd.DataFrame({"episode": range(1, len(train_rewards) + 1), "mean_reward": train_rewards}).to_csv(
            os.path.join(results, f"model_episode_reports_train_basic_{society}.csv"), index=False)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("analysis") / "exp"
    rng = np.random.default_rng(0)
    seed_effect = {s: rng.normal(0, 1.5) for s in SEEDS}
    episode_effect = {e: rng.normal(0, 1.0) for e in range(1, EPISODES + 1)}
    for society, extra in [("baseline", 0), ("kind", EFFECT)]:
        for seed in SEEDS:
            agent_rows, episode_rows = [], []
            for episode in range(1, EPISODES + 1):
                for agent in range(4):
                    berries = max(0, round(3 + agent + extra + seed_effect[seed] + episode_effect[episode] + rng.normal(0, 0.5)))
                    agent_rows += [{"agent_id": agent, "episode": episode, "day": day, "berries": 0, "berries_consumed": berries if day == 10 else 0,
                                    "days_left_to_live": 5} for day in range(1, 11)]
                episode_rows.append({"episode": episode, "num_emerged_norms": 3 + extra, "seed": 1000, "epsilon": 0, "mean_reward": 1.0 + extra})
            norms = {"1": [{"IF,a,THEN,eat": {}}, {f"IF,b,THEN,{society}": {}}]}
            if seed == 1:
                norms["2"] = [{"IF,rare,THEN,move": {}}]
            write_run(str(root / "test" / CONDITION / society / f"train_seed_{seed}"), "test", society, seed, CONDITION, agent_rows, episode_rows, norms)
            write_run(str(root / "train" / "basic_4agents_10days" / society / f"seed_{seed}"), "train", society, seed, "basic_4agents_10days",
                      train_rewards=[float(e + extra + seed) for e in range(5)])
    # one test run stopped partway, and one training seed's test produced on another machine, are reported
    write_run(str(root / "test" / CONDITION / "kind" / "train_seed_9"), "test", "kind", 9, CONDITION, status="running")
    with open(root / "test" / CONDITION / "baseline" / "train_seed_5" / "run.json") as file:
        record = json.load(file)
    record["machine"]["architecture"] = "x86_64"
    with open(root / "test" / CONDITION / "baseline" / "train_seed_5" / "run.json", "w") as file:
        json.dump(record, file)
    messages = []
    results = msa.analyse(str(root), bootstrap_reps=500, log=messages.append)
    return root, results, messages


def original(results, key):
    """The original metrics' results (the shared metrics' and agent_totals', which together are the original analysis): their test
    episodes (key "episodes"), or one of their tables"""
    shared, totals = results["locations"][msa.SHARED], results["locations"]["agent_totals"]
    if key == "episodes":
        return shared["table"].merge(totals["table"], on=msa.ID_COLUMNS + ["run"])
    return pd.concat([t[key] for t in (shared, totals) if key in t and t[key] is not None], ignore_index=True)


def test_every_complete_runs_episodes_are_collected_into_one_long_table(experiment):
    _, results, _ = experiment
    episodes = original(results, "episodes")
    assert len(episodes) == 2 * len(SEEDS) * EPISODES
    assert {"society", "training_seed", "test_condition", "episode", "emerged_norms", "cooperative_proportion"} | set(METRICS) <= set(episodes.columns)
    assert set(episodes["training_seed"]) == set(SEEDS)
    # robustness: every agent lived all 10 days, each with 5 days left to live at the end of each
    assert (episodes["M5_robustness"] == 10).all() and (episodes["M4_total_days_left"] == 4 * 10 * 5).all()


def test_level_one_is_each_seeds_mean_and_median_over_its_episodes(experiment):
    _, results, _ = experiment
    per_seed = original(results, "per_seed")
    episodes = original(results, "episodes")
    row = per_seed[(per_seed["society"] == "kind") & (per_seed["training_seed"] == 3) & (per_seed["metric"] == BERRIES)].iloc[0]
    values = episodes[(episodes["society"] == "kind") & (episodes["training_seed"] == 3)][BERRIES]
    assert row["mean"] == pytest.approx(values.mean()) and row["median"] == pytest.approx(values.median()) and row["episodes"] == EPISODES


def test_level_two_summarises_the_per_seed_means(experiment):
    _, results, _ = experiment
    levels, per_seed = original(results, "across_seeds"), original(results, "per_seed")
    row = levels[(levels["society"] == "kind") & (levels["metric"] == BERRIES)].iloc[0]
    means = per_seed[(per_seed["society"] == "kind") & (per_seed["metric"] == BERRIES)]["mean"]
    assert row["seeds"] == len(SEEDS) and row["mean"] == pytest.approx(means.mean()) and row["sd"] == pytest.approx(means.std(ddof=1))
    assert row["t_ci_low"] < row["mean"] < row["t_ci_high"] and row["bootstrap_ci_low"] <= row["mean"] <= row["bootstrap_ci_high"]


def test_the_mixed_model_recovers_the_societies_difference(experiment):
    _, results, _ = experiment
    long = msa.to_long(original(results, "episodes"))
    data = long[(long["metric"] == BERRIES)]
    fit, reference, effects, societies = msa.mixed_model(data)
    assert reference == "baseline"
    # 4 agents x 2 more berries each
    assert effects["kind"] == pytest.approx(4 * EFFECT, abs=1.0)
    contrasts = msa.society_contrasts(fit, reference, societies)
    assert contrasts.iloc[0]["p_holm"] < 0.001
    # the seed effect is a variance component of its own
    assert fit.vcomp[0] > 0


def test_the_mixed_models_seed_variance_is_the_training_seeds():
    """mixed_model.csv's seed and episode variances, by name: here seeds vary by sd 5 and episodes hardly at all"""
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(5):
        seed_effect = rng.normal(0, 5)
        for society in ["baseline", "utilitarian"]:
            for episode in range(20):
                rows.append({"test_condition": "basic", "metric": "m", "society": society, "training_seed": seed, "episode": episode,
                             "value": seed_effect + rng.normal(0, 0.3) + (1.0 if society == "utilitarian" else 0.0)})
    table = msa.mixed_models(pd.DataFrame(rows), metrics=None)
    assert (table["seed_variance"] > 10 * table["episode_variance"]).all()


def test_paired_tests_consistency_and_effect_sizes(experiment):
    _, results, _ = experiment
    paired = original(results, "paired")
    row = paired[(paired["metric"] == BERRIES)].iloc[0]
    assert (row["society_a"], row["society_b"]) == ("baseline", "kind")
    assert row["p_holm"] < 0.01 and row["cohens_d"] < -1 and row["seeds"] == len(SEEDS)
    consistent = original(results, "consistency")
    kind_beats = consistent[(consistent["metric"] == BERRIES) & (consistent["society_a"] == "kind")].iloc[0]
    assert kind_beats["a_beats_b"] == len(SEEDS) and kind_beats["seeds"] == len(SEEDS)


def test_norms_are_counted_by_the_seeds_they_emerged_in(experiment):
    _, results, _ = experiment
    norms = results["norms"]
    kind = norms[norms["society"] == "kind"].set_index("norm")["seeds"]
    assert kind["IF,a,THEN,eat"] == len(SEEDS) and kind["IF,rare,THEN,move"] == 1
    #the same order every run (norms are collected in sets): by condition, society, seeds (most first), then the norm
    assert norms.equals(norms.sort_values(["test_condition", "society", "seeds", "norm"], ascending=[True, True, False, True],
                                          ignore_index=True))


def test_a_test_runs_episode_report_is_never_a_training_report(tmp_path):
    """A results folder holding a training report too (model_episode_reports_train_*, sorted first) still gives the test episodes"""
    run = tmp_path / "test" / CONDITION / "baseline" / "train_seed_1"
    agent_rows = [{"agent_id": 0, "episode": e, "day": 1, "berries": 1, "berries_consumed": 0, "days_left_to_live": 5} for e in (1, 2)]
    write_run(str(run), "test", "baseline", 1, CONDITION, agent_rows, [{"episode": e, "mean_reward": 7.0} for e in (1, 2)],
              train_rewards=[0.0] * 9)
    table = msa.episode_metrics(str(run))
    assert list(table["episode"]) == [1, 2] and list(table["episode_mean_reward"]) == [7.0, 7.0]


def test_norms_and_learning_curves_are_read_from_a_run_folders_reports(tmp_path):
    """Every run writes into its run folder's reports/ (docs/data_layout.md)"""
    test = tmp_path / "test" / "basic" / "baseline" / "train_seed_1"
    train = tmp_path / "train" / "basic" / "baseline" / "seed_1"
    for folder, mode in [(test, "test"), (train, "train")]:
        (folder / "reports").mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({"configuration": {"mode": mode, "society": "baseline", "seed": 1, "condition": "basic"}}))
        write_status(str(folder), "complete")
    (test / "reports" / "basic_baseline_emerged_norms.json").write_text(json.dumps({"1": [{"IF,a,THEN,eat": {}}]}))
    pd.DataFrame({"episode": [1, 2], "mean_reward": [0.5, 1.0]}).to_csv(train / "reports" / "model_episode_reports_train_basic_baseline.csv",
                                                                       index=False)
    assert list(msa.norms_by_seed(str(tmp_path))["norm"]) == ["IF,a,THEN,eat"]
    assert list(msa.learning_curves(str(tmp_path))["mean"]) == [0.5, 1.0]


def test_the_final_experiments_runs_are_found_and_planned_from_its_file(tmp_path):
    """Its training runs are train/<society>/seed_<s>/, and its file plans its test runs (src/final_runs.plan)"""
    from tests.test_final_runs import experiment_file
    path = experiment_file(tmp_path)
    folder = msa.experiment_folder(path)
    assert folder == os.path.join(str(tmp_path / "runs"), "harvest", "harvest_final_test")
    train = os.path.join(folder, "train", "baseline", "seed_1")
    write_run(train, "train", "baseline", 1, "basic_training", train_rewards=[1.0, 2.0])
    assert msa.run_folders(folder, "train") == [train]
    assert list(msa.learning_curves(folder)["mean"]) == [1.0, 2.0]
    expected = msa.expected_test_runs(path, folder)
    assert len(expected) == 2 * 8 * 5 and os.path.join(folder, "test", "colours_noseasons", "baseline", "train_seed_1") in expected
    tested = expected[0]
    write_run(tested, "test", "baseline", 1, "colours_noseasons")
    _, report = msa.collect(folder, expected)
    assert len(report["missing"]) == len(expected) - 1 and os.path.relpath(tested, folder) not in report["missing"]


def test_learning_curves_are_mean_and_sd_across_seeds(experiment):
    _, results, _ = experiment
    curves = results["learning_curves"]
    first = curves[(curves["society"] == "kind") & (curves["episode"] == 1)].iloc[0]
    assert first["seeds"] == len(SEEDS) and first["mean"] == pytest.approx(np.mean([0 + EFFECT + s for s in SEEDS]))


def test_incomplete_runs_and_mixed_machines_are_reported_and_outputs_written(experiment):
    root, results, messages = experiment
    assert any("train_seed_9" in message and "incomplete" in message for message in messages)
    assert any("different architectures" in message for message in messages)
    out = results["out"]
    shared, totals = os.path.join(out, "analysis_shared"), os.path.join(out, "analysis_agent_totals")
    #each result in one place: the shared metrics (days alive, M5, norms) once, each calculation's own metrics in its own folder
    every_location = ["episodes.csv", "per_seed.csv", "per_seed.tex", "across_seeds.csv", "contrasts.csv", "paired_tests.csv",
                      "consistency.csv", "summary.md"]
    for name in (every_location + ["norms.csv", "learning_curves.csv", "learning_curves_basic_4agents_10days.png",
                                   f"boxplots/{CONDITION}_M5_robustness.png", f"table_{CONDITION}_days_alive.tex",
                                   f"table_{CONDITION}_robustness.tex"]):
        assert os.path.exists(os.path.join(shared, name)), name
    for name in every_location + [f"boxplots/{CONDITION}_{BERRIES}.png", f"table_{CONDITION}_berries.tex", f"table_{CONDITION}_days_left.tex"]:
        assert os.path.exists(os.path.join(totals, name)), name
    assert not os.path.exists(os.path.join(shared, f"table_{CONDITION}_berries.tex"))
    assert not os.path.exists(os.path.join(totals, f"boxplots/{CONDITION}_M5_robustness.png"))
    for name in ["summary.md", "provenance.json", "checks.csv"]:
        assert os.path.exists(os.path.join(out, name)), name
    for calculation in harvest.CALCULATIONS:
        assert os.path.exists(os.path.join(out, f"analysis_{calculation}", "per_seed.csv")), calculation
    assert os.path.exists(os.path.join(out, "analysis_step_mean", "trajectories.csv"))
    #the mixed model is a sensitivity check, fitted only with --mixed-model
    assert not os.path.exists(os.path.join(totals, "mixed_model.csv"))
    with open(os.path.join(totals, "summary.md")) as file:
        summary = file.read()
    assert "Best across seeds: **kind**" in summary and "different machines" in summary and "train_seed_9" in summary
    with open(os.path.join(totals, f"table_{CONDITION}_berries.tex")) as file:
        assert "d=" in file.read()


def test_the_main_metrics_are_each_environments_own(tmp_path):
    #harvest's (the paper's M1-M5 of each variable) come from its analysis module, not the shared analysis; no norm metric is a main or
    #selection metric: norms are described, not tested (docs/norms_analysis.md, Step 5)
    assert msa.MAIN_METRICS == METRICS
    assert set(msa.NORM_METRICS) <= set(msa.DESCRIPTIVE_METRICS) and not set(msa.NORM_METRICS) & set(msa.SELECTION_METRICS)
    assert len(METRICS) == 12 and "M3_maximum_days_alive" not in METRICS and METRICS[-1] == "M5_robustness"
    #health's is only in the second analysis (descriptive_analysis.py): its direction is known here, but it is no metric of this one
    assert msa.LOWER_IS_BETTER == {"M1_inequality_days_left", "M1_inequality_days_alive", "M1_inequality_berries", "M1_inequality_health"}
    assert not any("health" in metric for metric in METRICS)
    assert msa.SELECTION_METRICS == METRICS
    with open(msa.__file__) as file:
        assert "M2_minimum" not in file.read()
    #a results folder without an environment's agent reports (Fruit Market's are fm_agent_reports_*) has none of its metrics
    pd.DataFrame({"agent_id": [0], "episode": [1], "day": [1], "berries": [1], "berries_consumed": [1], "days_left_to_live": [1]}).to_csv(
        tmp_path / "fm_agent_reports_x.csv", index=False)
    assert environments.agent_report_metrics(str(tmp_path)) is None


#an experiment with aggregations (docs/data_analysis.md steps 1-4): veto gives every agent 3 more berries, average 1 more, in both conditions
AGGREGATION_EFFECTS = {"baseline": 0, "utilitarian": 0, "average": 1, "veto": 3}
AGGREGATIONS = ["average", "veto"]
CONDITIONS = ["colours_noseasons", "allotment_noseasons_2groups"]


@pytest.fixture(scope="module")
def aggregation_experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("aggregations") / "exp"
    rng = np.random.default_rng(1)
    seed_effect = {s: rng.normal(0, 1.0) for s in SEEDS}
    for condition in CONDITIONS:
        for society, extra in AGGREGATION_EFFECTS.items():
            for seed in SEEDS:
                agent_rows, episode_rows = [], []
                for episode in range(1, 11):
                    for agent in range(4):
                        berries = max(0, round(4 + extra + seed_effect[seed] + rng.normal(0, 0.5)))
                        agent_rows += [{"agent_id": agent, "episode": episode, "day": day, "berries": 0,
                                        "berries_consumed": berries if day == 10 else 0, "days_left_to_live": 5} for day in range(1, 11)]
                    episode_rows.append({"episode": episode, "num_emerged_norms": 2, "seed": 4000, "epsilon": 0, "mean_reward": 1.0})
                #one run in which no norm emerged has no cooperative proportion
                norms = {} if (condition, society, seed) == (CONDITIONS[1], "veto", 1) else {
                    str(e): [{"IF,a,THEN,throw": {}}, {"IF,b,THEN,eat": {}}] for e in range(1, 11)}
                write_run(str(root / "test" / condition / society / f"train_seed_{seed}"), "test", society, seed, condition, agent_rows,
                          episode_rows, norms)
    results = msa.analyse(str(root), bootstrap_reps=200, plots=False, aggregations=AGGREGATIONS, log=lambda message: None)
    return root, results


def test_priene_is_the_aggregation_that_does_best_and_is_tested_against_every_other_society(aggregation_experiment):
    _, results = aggregation_experiment
    totals = results["locations"]["agent_totals"]
    chosen = totals["selection"]
    assert set(chosen[chosen["selected"]]["aggregation"]) == {"veto"}
    assert set(chosen["test_condition"]) == set(CONDITIONS) | {msa.ALL_CONDITIONS}
    #step 2: every aggregation against every society that isn't one (2 x 2 per family), PriENE's rows picked out
    family = totals["all_contrasts"]
    family = family[(family["test_condition"] == CONDITIONS[0]) & (family["metric"] == BERRIES)]
    assert len(family) == 4 and family["priene"].sum() == 2
    priene = totals["priene"]
    row = priene[(priene["test_condition"] == CONDITIONS[0]) & (priene["metric"] == BERRIES) & (priene["society_b"] == "baseline")].iloc[0]
    assert row["society_a"] == "veto" and row["conclusion"] == "different" and row["difference"] == pytest.approx(12, abs=1.5)
    assert row["df"] == 4 * 5 - 4 - 4


def test_the_aggregation_contrasts_are_drawn_as_a_figure(aggregation_experiment, tmp_path):
    _, results = aggregation_experiment
    table = results["locations"]["agent_totals"]["aggregation_contrasts"]
    msa.aggregation_contrast_plot(table, str(tmp_path))
    assert os.path.getsize(tmp_path / "aggregation_contrasts.png") > 0
    #veto (3 more berries) is better than average (1 more): the figure colours its cells veto's
    assert set(table[(table["metric"] == BERRIES) & (table["conclusion"] == "different")]["better"]) == {"veto"}
    #nothing to draw without aggregations
    msa.aggregation_contrast_plot(pd.DataFrame(columns=table.columns), str(tmp_path / "none"))
    assert not os.path.exists(tmp_path / "none" / "aggregation_contrasts.png")


def test_the_combined_box_plots_have_a_figure_per_metric_with_a_row_per_scenario(aggregation_experiment, tmp_path):
    assert msa.scenario_and_seasons("allotment_noseasons_2groups") == ("allotment", False)
    assert msa.scenario_and_seasons("basic_seasons25") == ("basic", True)
    _, results = aggregation_experiment
    long = msa.to_long(original(results, "episodes"))
    long = long[long["metric"].isin([BERRIES, "M5_robustness"])]
    msa.combined_box_plots(long, msa.per_seed(long), str(tmp_path), priene={condition: "veto" for condition in CONDITIONS})
    assert sorted(os.listdir(tmp_path / "boxplots_combined")) == ["M4_total_berries.png", "M5_robustness.png"]


def test_the_box_plots_order_the_societies_non_aggregations_first():
    assert msa.ordered_societies(["veto", "average", "kind", "baseline", "maximin"]) == ["baseline", "maximin", "average", "veto", "kind"]
    assert msa.ordered_societies(msa.SOCIETY_ORDER[::-1]) == ["baseline", "utilitarian", "maximin", "egalitarian", "average", "optimist",
                                                             "majoritarian", "veto"]


def test_step_3_tests_the_main_metrics_and_no_norm_metric(aggregation_experiment):
    """The norms are described, not tested: step 3 has the main metrics' effects and no norm metric's. A run with no emerged norms
    (veto, seed 1, in the second condition) has no cooperative proportion, which per_seed.csv leaves out rather than counting as 0"""
    _, results = aggregation_experiment
    anova = original(results, "across_conditions")
    berries = anova[anova["metric"] == BERRIES]
    assert set(berries["effect"]) == {"society", "condition", "society:condition", "aggregation:condition"}
    assert not set(anova["metric"]) & set(msa.NORM_METRICS)
    shared = results["locations"][msa.SHARED]["per_seed"]
    proportion = shared[(shared["metric"] == "cooperative_proportion") & (shared["test_condition"] == CONDITIONS[1])
                        & (shared["society"] == "veto")]
    assert sorted(proportion["training_seed"]) == [2, 3, 4, 5] and set(proportion["mean"]) == {0.5}


def test_the_paired_tests_use_the_main_tests_pairs(aggregation_experiment):
    """The sensitivity check is corrected over the same family as the main test, so their disagreements aren't the families'"""
    _, results = aggregation_experiment
    paired = original(results, "paired")
    paired = paired[(paired["test_condition"] == CONDITIONS[0]) & (paired["metric"] == BERRIES)]
    assert set(zip(paired["society_a"], paired["society_b"])) == {(a, b) for a in AGGREGATIONS for b in ["baseline", "utilitarian"]}


def test_a_test_run_is_labelled_by_its_experiments_name_for_the_condition(tmp_path):
    """The folder under test/ (the experiment's short name, e.g. allotment_seasons25_2groups), not the long condition its run recorded"""
    run = tmp_path / "test" / "colours_noseasons" / "baseline" / "train_seed_1"
    agent_rows = [{"agent_id": 0, "episode": 1, "day": 1, "berries": 0, "berries_consumed": 1, "days_left_to_live": 3}]
    write_run(str(run), "test", "baseline", 1, "colours_4agents_200days_training_config", agent_rows, [{"episode": 1, "num_emerged_norms": 0}],
              norms={"1": [{"IF,a,THEN,eat": {}}]})
    tables, _ = msa.collect(str(tmp_path))
    assert set(tables["shared"]["test_condition"]) == {"colours_noseasons"}
    assert set(tables["episodes"]["agent_totals"]["test_condition"]) == {"colours_noseasons"}
    assert set(msa.norms_by_seed(str(tmp_path))["test_condition"]) == {"colours_noseasons"}


def harvest_agent_report(path):
    """Two agents in one episode: agent 0 dies on day 2 with 1 berry held and 2 eaten; agent 1 lives to day 3 with 3 eaten"""
    pd.DataFrame({"agent_id": [0, 0, 1, 1, 1], "episode": [1] * 5, "day": [1, 2, 1, 2, 3], "berries": [0, 1, 0, 0, 0],
                  "berries_consumed": [1, 2, 1, 2, 3], "days_left_to_live": [4, 3, 6, 5, 4]}).to_csv(path, index=False)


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
    assert not set(harvest.DESCRIPTIVE_METRICS) & set(msa.MAIN_METRICS) and msa.DESCRIPTIVE_METRICS == harvest.DESCRIPTIVE_METRICS
    #a report without the throw columns has the metrics but none of the descriptive ones
    harvest_agent_report(tmp_path / "agent_reports_x.csv")
    assert not set(harvest.DESCRIPTIVE_METRICS) & set(environments.agent_report_metrics(str(tmp_path)).columns)


def seed_means_of(values, metric):
    """A seed-means table for one condition and metric: values maps each society to its five run means"""
    return pd.DataFrame([{"test_condition": "c", "metric": metric, "society": society, "training_seed": seed, "mean": mean, "sd": 1.0}
                         for society, means in values.items() for seed, mean in enumerate(means, start=1)])


def test_the_best_society_and_those_not_significantly_different_from_it_are_marked():
    noise = [0.1, -0.1, 0.05, -0.05, 0.0]
    values = {"a": [10 + n for n in noise], "b": [9.95 - n for n in noise], "c": [0 + n for n in noise]}
    means, best, ties, worse = msa.best_and_ties(seed_means_of(values, "M4_total_berries"))[("c", "M4_total_berries")]
    assert best == "a" and ties == {"b"} and worse == {"c"} and means["a"] == pytest.approx(10)
    #lower is better for inequality
    _, best, ties, worse = msa.best_and_ties(seed_means_of(values, "M1_inequality_berries"))[("c", "M1_inequality_berries")]
    assert best == "c" and ties == set() and worse == {"a", "b"}
    #a society with no test against the best (one seed: no residual df) is neither a tie nor worse
    one_seed = {"a": [5.0], "b": [4.0]}
    _, _, ties, worse = msa.best_and_ties(seed_means_of(one_seed, "M4_total_berries"))[("c", "M4_total_berries")]
    assert ties == set() and worse == set()


def test_the_descriptive_metrics_are_summarised_in_a_section_of_their_own():
    values = {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [0.0] * 5}
    levels = msa.across_seeds(seed_means_of(values, "throws_per_agent"), reps=10)
    lines = msa.descriptive_summary(levels)
    assert "## Descriptive results (not tested)" in lines and "| a | 3.000 (1.581) |" in lines
    #not in the per-metric sections, which say which society is best
    report = {"incomplete": [], "missing": [], "machines": {}}
    text = msa.summary(levels, pd.DataFrame(), pd.DataFrame(columns=["test_condition", "metric", "society_a", "society_b"]), report,
                       pd.DataFrame())
    assert "Best across seeds" not in text and "Descriptive results" in text
