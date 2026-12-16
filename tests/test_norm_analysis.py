"""
The norm analysis (src/data_analysis/norm_analysis.py, with shared/norms.py and norm_plots.py; docs/norms_analysis.md, Steps 4-7):
the run-level cooperative proportion (Step 4's worked example), Kaplan-Meier emergence curves on hand-made episodes, the need-based
classification and norm content, Spearman's rho and the within-run episode comparison, and two small experiments, Harvest's and Fruit
Market's, analysed end to end: no norm metric is tested, and summary.md never says "significant".
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data_analysis import environments, norm_analysis
from src.data_analysis.environments import fruit_market, harvest
from src.data_analysis.shared import norms as na
from src.data_analysis.shared.statistics import long_table, per_seed
from tests.test_loading import write_run

RUN = {"test_condition": "c", "society": "s", "training_seed": 1}


def write_norms(folder, name, episodes, timing=None):
    """An emerged norms file (and, with timing, its per-episode norms file: {episode: (first_norm_step, first_cooperative_step,
    norm_window_end)}) in folder; returns the norms file's path"""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}{na.EMERGED_NORMS_SUFFIX}")
    with open(path, "w") as file:
        json.dump(episodes, file)
    if timing is not None:
        rows = [{"episode": int(e), "norm_window_end": end, "min_agents_for_norm": 2, "first_norm_step": first, "first_cooperative_step": coop}
                for e, (first, coop, end) in timing.items()]
        pd.DataFrame(rows).to_csv(na.norm_episodes_path(path), index=False)
    return path


def norm(name, reward=1.0, numerosity=1, adoption=2, fitness=1.0):
    return {name: {"reward": reward, "numerosity": numerosity, "adoption": adoption, "fitness": fitness}}


# ── Step 4 ────────────────────────────────────────────────────────

def test_step_4s_worked_example_gives_the_ratio_of_sums_and_the_run_means(tmp_path):
    """The plan's example: four episodes with 0, 10 (2 cooperative), 5 (none cooperative) and 1 (cooperative) norms. The run's
    cooperative proportion is 3/16 = 18.75%, not the mean of the episodes' proportions; any_cooperative's run mean is 0.5 and
    cooperative_norms' 0.75"""
    episodes = {"1": [],
                "2": [norm("IF,a,THEN,throw"), norm("IF,b,THEN,throw")] + [norm(f"IF,c{i},THEN,eat") for i in range(8)],
                "3": [norm(f"IF,d{i},THEN,eat") for i in range(5)],
                "4": [norm("IF,e,THEN,throw to neediest")]}
    table = harvest.norm_metrics(write_norms(str(tmp_path), "run", episodes)).assign(**RUN)
    assert list(table["emerged_norms"]) == [0, 10, 5, 1] and list(table["cooperative_norms"]) == [0, 2, 0, 1]
    #an episode with no norm has no proportion; the others' mean would be (0.2 + 0 + 1) / 3 = 0.4
    assert np.isnan(table["cooperative_proportion"].iloc[0]) and table["cooperative_proportion"].mean() == pytest.approx(0.4)
    run = na.run_cooperative_proportion(table).iloc[0]
    assert run["metric"] == "cooperative_proportion" and run["mean"] == pytest.approx(0.1875) and run["episodes"] == 3
    means = per_seed(long_table(table, ["any_cooperative", "cooperative_norms"])).set_index("metric")["mean"]
    assert means["any_cooperative"] == pytest.approx(0.5) and means["cooperative_norms"] == pytest.approx(0.75)


def test_a_run_in_which_no_norm_emerged_has_no_cooperative_proportion(tmp_path):
    table = harvest.norm_metrics(write_norms(str(tmp_path), "run", {"1": [], "2": []})).assign(**RUN)
    assert na.run_cooperative_proportion(table).empty


def test_the_cooperative_labels_are_each_environments_and_matched_exactly(tmp_path):
    names = ["IF,x,THEN,throw", "IF,x,THEN,throw at dead agent", "IF,x,THEN,throw,worse off agent", "IF,x,THEN,throw,dead agent",
             "IF,x,THEN,offer generous", "IF,x,THEN,offer fair", "IF,x,THEN,offer greedy"]
    assert [na.is_cooperative(n, harvest.COOPERATIVE_NORM_LABELS) for n in names] == [True, False, True, False, False, False, False]
    assert [na.is_cooperative(n, fruit_market.COOPERATIVE_NORM_LABELS) for n in names] == [False] * 4 + [True, True, False]


def test_the_timing_columns_come_from_the_per_episode_norms_file_or_are_missing(tmp_path):
    with_timing = write_norms(str(tmp_path / "a"), "run", {"1": [norm("IF,a,THEN,throw")], "2": []}, {1: (4, 4, 10), 2: (None, None, 10)})
    table = harvest.norm_metrics(with_timing)
    assert list(table["first_norm_step"].fillna(-1)) == [4, -1] and list(table["norm_window_end"]) == [10, 10]
    without = harvest.norm_metrics(write_norms(str(tmp_path / "b"), "run", {"1": []}))
    assert without[na.TIMING_COLUMNS].isna().all().all()


# ── Step 5 ────────────────────────────────────────────────────────

def test_the_emergence_curve_matches_a_hand_calculation_with_censoring():
    """Five episodes: norms first at steps 3, 3 and 5; one whose window closed at step 4 with none, and one at step 10. By hand:
    steps 1-2, nothing (0); step 3, 2 of 5 at risk (share 1 - 3/5 = 0.4); step 4, 3 at risk (the one censored at 4 still is), none;
    step 5, 2 at risk, 1 emerged (survival 0.6 x 1/2 = 0.3, share 0.7); step 6, 1 at risk, none"""
    table = pd.DataFrame({**{k: [v] * 5 for k, v in RUN.items()}, "episode": range(1, 6),
                          "first_norm_step": [3, 3, 5, np.nan, np.nan], "first_cooperative_step": [np.nan] * 5,
                          "norm_window_end": [10, 10, 10, 4, 10]})
    curves = na.emergence_curves(table, horizon=6)
    any_norm = curves[curves["kind"] == "any norm"]
    assert list(any_norm["share"]) == pytest.approx([0, 0, 0, 0.4, 0.4, 0.7, 0.7])
    assert list(any_norm["at_risk"]) == [5, 5, 5, 5, 3, 2, 1]
    #counting the censored episode as having no norm would give 3/5 = 0.6 by step 5, not 0.7
    medians = na.emergence_medians(curves).set_index("kind")
    assert medians.loc["any norm", "median_step"] == 5 and medians.loc["any norm", "reached"]
    #no cooperative norm: the median isn't reached, and the share by the horizon is 0
    assert not medians.loc["cooperative norm", "reached"] and np.isnan(medians.loc["cooperative norm", "median_step"])
    assert medians.loc["cooperative norm", "share_by_horizon"] == 0
    #the horizon defaults to the longest window
    assert na.emergence_curves(table)["step"].max() == 10


def test_the_curves_are_averaged_over_training_seeds_with_their_range():
    rows = []
    for seed, first in [(1, [1, 1]), (2, [2, np.nan])]:
        rows += [{"test_condition": "c", "society": "s", "training_seed": seed, "episode": e, "first_norm_step": f,
                  "first_cooperative_step": f, "norm_window_end": 3} for e, f in enumerate(first)]
    across = na.emergence_across_seeds(na.emergence_curves(pd.DataFrame(rows)))
    step = across[(across["kind"] == "any norm") & (across["step"] == 2)].iloc[0]
    #seed 1: both by step 1 (1.0); seed 2: one of two by step 2 (0.5)
    assert step["mean"] == pytest.approx(0.75) and step["min"] == 0.5 and step["max"] == 1 and step["seeds"] == 2


def test_consistency_counts_say_higher_not_better():
    seed_means = pd.DataFrame({"test_condition": "c", "metric": "emerged_norms", "society": ["a"] * 3 + ["b"] * 3,
                               "training_seed": [1, 2, 3] * 2, "mean": [3, 2, 1, 1, 2, 3]})
    table = na.norm_consistency(seed_means).set_index(["society_a", "society_b"])
    assert table.loc[("a", "b"), "a_higher"] == 1 and table.loc[("a", "b"), "ties"] == 1 and table.loc[("b", "a"), "a_higher"] == 1


# ── Step 6 ────────────────────────────────────────────────────────

def feature(name, labels, kind="bucket"):
    return {"name": name, "kind": kind, "display": name, "labels": labels, "vocabulary": sorted(labels)}


ARTEFACT = {"environment": "harvest",
            "features": [feature("own_well_being", ["own low", "own high"]), feature("min_other_well_being", ["min low", "min high"]),
                         feature("berries", ["no berries", "few, some berries"])]}
NEED = "IF,own high,min low,few, some berries,THEN,throw"
NEED_COSTLY = "IF,own low,min low,few, some berries,THEN,throw"
NOT_NEED = "IF,own high,min high,no berries,THEN,throw"


def test_the_classifier_reads_the_antecedents_labels_and_says_whether_a_norm_is_need_based():
    classifier = na.NeedClassifier(ARTEFACT, harvest.NEED_FEATURES)
    assert classifier.need_feature == "min_other_well_being"
    #a label with a comma in it still parses
    assert classifier.labels(NEED) == ["own high", "min low", "few, some berries"]
    assert classifier.classify(NEED) == "need-based" and classifier.classify(NEED_COSTLY) == "need-based, self-costly"
    assert classifier.classify(NOT_NEED) == "not need-based"
    #another antecedent's norm (e.g. the legacy one) isn't this antecedent's
    assert classifier.classify("IF,no berries,THEN,throw") == "unclassified"


def test_the_need_feature_falls_back_in_order():
    count = {**feature("others_low_well_being", []), "kind": "count_low", "labels": ["others_low_well_being 0", "others_low_well_being 1"],
             "vocabulary": ["others_low_well_being 0", "others_low_well_being 1"]}
    classifier = na.NeedClassifier({"features": [count]}, harvest.NEED_FEATURES)
    assert classifier.need_feature == "others_low_well_being"
    assert classifier.classify("IF,others_low_well_being 1,THEN,throw") == "need-based"
    assert classifier.classify("IF,others_low_well_being 0,THEN,throw") == "not need-based"
    hungry = feature("hungry_players_nearby", ["none hungry", "some hungry", "many hungry"])
    market = na.NeedClassifier({"features": [hungry]}, fruit_market.NEED_FEATURES)
    assert market.classify("IF,some hungry,THEN,offer fair") == "need-based"
    assert market.classify("IF,none hungry,THEN,offer fair") == "not need-based"
    #no need feature: nothing is classified
    assert na.NeedClassifier({"features": [feature("berries", ["a", "b"])]}, harvest.NEED_FEATURES).need is None


COMPARED = {"name": "own_vs_min_other_well_being", "kind": "comparison", "comparison_labels": ["own below", "own same", "own above"],
            "empty_label": "no others", "vocabulary": ["no others", "own above", "own below", "own same"]}


def test_better_off_than_the_neediest_is_need_based():
    classifier = na.NeedClassifier({"features": [feature("berries", ["low", "high, or more"]), COMPARED]}, harvest.NEED_FEATURES)
    assert classifier.need_feature == "own_vs_min_other_well_being"
    classes = {label: classifier.classify(f"IF,low,{label},THEN,throw") for label in COMPARED["vocabulary"]}
    assert classes == {"own above": "need-based", "own same": "not need-based", "own below": "not need-based", "no others": "not need-based"}
    #the norms file's labels are read as they are, and another antecedent's are unclassified
    assert classifier.classify("the name is not read", ["high, or more", "own above"]) == "need-based"
    assert classifier.classify("IF,low,own above,THEN,throw", ["low", "own above", "another"]) == "unclassified"
    #the minimum's lowest bucket is the first choice when the antecedent has both
    both = {"features": [COMPARED, feature("min_other_well_being", ["min low", "min high"])]}
    assert na.NeedClassifier(both, harvest.NEED_FEATURES).need_feature == "min_other_well_being"
    levels = pd.DataFrame(columns=["test_condition", "metric", "society", "mean", "t_ci_low", "t_ci_high"])
    lines = na.summary_lines(levels, pd.DataFrame(), pd.DataFrame(), need_feature=classifier.need_feature)
    assert any("better off than the neediest" in line for line in lines) and not any("not conditioned" in line for line in lines)


def test_active_holding_and_the_norms_fields_reach_the_tables(tmp_path):
    def held(name, days_held, days_active, steps_held, adoption, **fields):
        (value,) = norm(name, adoption=adoption).values()
        return {name: {**value, "days_held": days_held, "first_day_held": 6, "last_day_held": 9, "days_active": days_active,
                       "steps_held": steps_held, **fields}}
    fields = {"consequent": "throw", "antecedent_labels": ["own high", "min low", "few, some berries"]}
    path = write_norms(str(tmp_path), "run", {"1": [held(NEED, 10, 5, 8, 4, **fields), held("IF,x,THEN,eat", 4, 4, 12, 3)],
                                              "2": [held(NEED, 10, 10, 16, 4, **fields)], "3": []})
    episodes = harvest.norm_metrics(path).set_index("episode")
    assert episodes["mean_active_share"].tolist()[:2] == [0.75, 1.0] and episodes["mean_steps_held_per_holder"].tolist()[:2] == [3.0, 4.0]
    assert np.isnan(episodes.loc[3, "mean_active_share"])
    content = na.norm_content([{**RUN, "path": path, "cooperative_labels": harvest.COOPERATIVE_NORM_LABELS}],
                              na.NeedClassifier(ARTEFACT, harvest.NEED_FEATURES))
    assert content["by_run"].set_index("norm").loc[NEED, "mean_steps_held_per_holder"] == 3.0
    norms = na.norms_across_seeds(content).set_index("norm")
    assert norms.loc[NEED, "active_share"] == 0.75 and norms.loc[NEED, "need_class"] == "need-based"
    #a run from before they were recorded has neither
    old = harvest.norm_metrics(write_norms(str(tmp_path / "old"), "run", {"1": [norm(NEED)]}))
    assert old[["mean_active_share", "mean_steps_held_per_holder"]].isna().all(axis=None) and old.loc[0, "cooperative_norms"] == 1


def test_norm_content_merges_each_runs_norms_and_counts_absent_runs_as_zero(tmp_path):
    first = write_norms(str(tmp_path / "1"), "run", {"1": [norm(NEED)], "2": [norm(NOT_NEED)], "3": [norm("IF,x,THEN,eat")], "4": [norm(NEED)]})
    second = write_norms(str(tmp_path / "2"), "run", {"1": [norm(NOT_NEED)], "2": []})
    runs = [{"test_condition": "c", "society": "s", "training_seed": seed, "path": path, "environment": harvest,
             "cooperative_labels": harvest.COOPERATIVE_NORM_LABELS} for seed, path in [(2, second), (1, first)]]
    content = na.norm_content(runs, na.NeedClassifier(ARTEFACT, harvest.NEED_FEATURES))
    norms = na.norms_across_seeds(content).set_index("norm")
    #NEED: 2 of 4 episodes in seed 1, never in seed 2 (0): median 0.25; NOT_NEED: 1/4 and 1/2: median 0.375
    assert norms.loc[NEED, "seeds"] == 1 and norms.loc[NEED, "median_share"] == pytest.approx(0.25)
    assert norms.loc[NOT_NEED, "seeds"] == 2 and norms.loc[NOT_NEED, "median_share"] == pytest.approx(0.375)
    assert norms.loc[NEED, "need_class"] == "need-based" and norms.loc["IF,x,THEN,eat", "need_class"] == ""
    assert not norms.loc["IF,x,THEN,eat", "cooperative"] and norms.loc[NEED, "consequent"] == "throw"
    flags = content["episodes"]
    assert list(flags[flags["training_seed"] == 1]["need_based_emerged"]) == [1, 0, 0, 1]
    classes = na.norm_classes(content)
    every = classes["classes"].set_index("consequent").loc[na.ALL_COOPERATIVE]
    assert every["norms"] == 2 and every["need_based"] == 1 and every["not_need_based"] == 1 and every["need_based_share"] == 0.5
    by_seed = classes["by_seed"].set_index(["training_seed", "consequent"])
    assert by_seed.loc[(1, na.ALL_COOPERATIVE), "need_based_share"] == 0.5 and by_seed.loc[(2, na.ALL_COOPERATIVE), "need_based_share"] == 0
    assert every["run_share_mean"] == pytest.approx(0.25)


# ── Step 7 ────────────────────────────────────────────────────────

def test_spearman_is_scipys_with_ties_and_missing_with_too_few_runs():
    x, y = [1, 2, 3, 4, 5], [10, 20, 30, 25, 25]
    assert na.spearman(x, y) == pytest.approx(stats.spearmanr(x, y).statistic)
    assert np.isnan(na.spearman([1, 2], [3, 4])) and np.isnan(na.spearman([1, 1, 1], [1, 2, 3]))


def test_the_correlations_are_over_all_runs_and_within_each_society():
    wide = pd.DataFrame({"test_condition": "c", "society": ["a"] * 3 + ["b"] * 3, "training_seed": [1, 2, 3] * 2,
                         "any_cooperative": [0.1, 0.2, 0.3, 0.6, 0.7, 0.8], "M2_minimum_days_left": [1, 2, 3, 6, 5, 4]})
    table = na.norm_outcome_correlations(wide, harvest.NORM_OUTCOMES)
    rows = table[(table["norm_metric"] == "any_cooperative") & (table["outcome"] == "M2_minimum_days_left")].set_index("scope")
    assert rows.loc["a", "spearman_rho"] == pytest.approx(1) and rows.loc["b", "spearman_rho"] == pytest.approx(-1)
    assert rows.loc["all runs", "direction"] == "positive" and rows.loc["all runs", "runs"] == 6
    assert not {"p", "p_value", "p_holm"} & set(table.columns)


def test_the_episode_comparison_gives_both_groups_means_and_episode_lengths():
    episodes = pd.DataFrame({**{k: [v] * 4 for k, v in RUN.items()}, "episode": range(1, 5), "need_based_emerged": [1, 1, 0, 0],
                             "M1_inequality_days_left": [0.2, 0.4, 0.6, 0.8], "M5_robustness": [10, 20, 30, 40]})
    by_run, by_society = na.episode_comparison(episodes, "need_based_emerged", ["M1_inequality_days_left"], harvest.EPISODE_LENGTH)
    row = by_run.iloc[0]
    assert row["mean_with"] == pytest.approx(0.3) and row["mean_without"] == pytest.approx(0.7) and row["difference"] == pytest.approx(-0.4)
    assert row["length_with"] == 15 and row["length_without"] == 35 and row["episodes_with"] == 2
    assert by_society.iloc[0]["difference_mean"] == pytest.approx(-0.4)


def test_the_summary_says_when_sharing_isnt_conditioned_on_the_neediest():
    levels = pd.DataFrame(columns=["test_condition", "metric", "society", "mean", "t_ci_low", "t_ci_high"])
    lines = na.summary_lines(levels, pd.DataFrame(), pd.DataFrame(), need_feature="others_low_well_being")
    assert any("not conditioned on the neediest" in line for line in lines)
    assert any("not classified" in line for line in na.summary_lines(levels, pd.DataFrame(), pd.DataFrame()))


# ── end to end ────────────────────────────────────────────────────

SOCIETIES = {"baseline": 0, "veto": 1}
HARVEST_CONDITION = "colours_4agents_10days"


@pytest.fixture(scope="module")
def harvest_experiment(tmp_path_factory):
    """Two societies x three seeds of four 10-day episodes: veto has the need-based throw in one more episode than baseline"""
    root = tmp_path_factory.mktemp("norms") / "exp"
    artefact = root / "antecedent.json"
    os.makedirs(root)
    artefact.write_text(json.dumps(ARTEFACT))
    for society, extra in SOCIETIES.items():
        for seed in [1, 2, 3]:
            agent_rows, episode_rows = [], []
            for episode in range(1, 5):
                for agent in range(4):
                    berries = 3 + agent + extra + seed + episode
                    agent_rows += [{"agent_id": agent, "episode": episode, "day": day, "berries": 0, "berries_consumed": berries if day == 10 else 0,
                                    "days_left_to_live": 5 + seed + extra + (agent if episode == 1 else 0)} for day in range(1, 11)]
                episode_rows.append({"episode": episode, "num_emerged_norms": 1, "seed": 1000, "epsilon": 0, "mean_reward": 1.0})
            episodes = {"1": [norm(NEED)], "2": [norm(NOT_NEED)], "3": [norm(NEED) if extra else norm("IF,x,THEN,eat")], "4": []}
            timing = {1: (2 + seed, 2 + seed, 10), 2: (5, 5, 10), 3: (3, 3 if extra else None, 10), 4: (None, None, 10)}
            folder = root / "test" / HARVEST_CONDITION / society / f"train_seed_{seed}"
            write_run(str(folder), "test", society, seed, HARVEST_CONDITION, agent_rows, episode_rows)
            write_norms(str(folder / "data" / "results" / "current_run"), f"colours_{society}", episodes, timing)
    results = norm_analysis.analyse(str(root), bootstrap_reps=200, log=lambda message: None, antecedent=str(artefact))
    return root, results


def output(root, name):
    return os.path.join(root, "analysis", norm_analysis.FOLDER, name)


def test_the_norms_are_described_in_their_own_files(harvest_experiment):
    root, results = harvest_experiment
    for name in ["norm_consistency.csv", "emergence_curves.csv", "emergence_curves_across_seeds.csv", "emergence_medians.csv",
                 "emergence_summary.csv", "norms.csv", "norms_by_run.csv", "norm_classes.csv", "norm_classes_by_seed.csv",
                 "norm_outcomes.csv", "norm_outcome_episodes.csv", "norm_outcome_episodes_by_society.csv",
                 f"emergence/{HARVEST_CONDITION}.png", f"boxplots/{HARVEST_CONDITION}_any_cooperative.png"]:
        assert os.path.exists(output(root, name)), name
    classes = pd.read_csv(output(root, "norm_classes.csv")).set_index(["society", "consequent"])
    assert classes.loc[("veto", na.ALL_COOPERATIVE), "need_based"] == 1
    comparison = pd.read_csv(output(root, "norm_outcome_episodes.csv"))
    assert set(comparison["group_metric"]) == {"need_based_emerged"}
    veto = comparison[(comparison["society"] == "veto") & (comparison["outcome"] == "M1_inequality_days_left")]
    assert set(veto["episodes_with"]) == {2} and set(veto["length_with"]) == {10}
    #norms_per_100_steps: one norm in a 10-day episode
    episodes = results["episodes"]
    assert episodes.loc[episodes["episode"] == 1, "norms_per_100_steps"].eq(10).all()
    runs = results["per_seed"]
    veto_proportion = runs[(runs["metric"] == "cooperative_proportion") & (runs["society"] == "veto")]["mean"]
    assert set(veto_proportion) == {1.0}
    #the same order every run (norms are collected in sets): by condition, society, seeds (most first), then the norm
    norms = pd.read_csv(output(root, "norms.csv"))
    assert norms["norm"].tolist() == norms.sort_values(["test_condition", "society", "seeds", "norm"], ascending=[True, True, False, True])["norm"].tolist()
    with open(output(root, "provenance.json")) as file:
        record = json.load(file)
    assert record["arguments"]["antecedent"].endswith("antecedent.json") and len(record["arguments"]["antecedent_sha256"]) == 64


def test_no_norm_metric_is_tested_and_the_summary_never_says_significant(harvest_experiment):
    root, _ = harvest_experiment
    #no norm metric is a main or selection metric, so none reaches the main analysis's tests or PriENE's choice; and nothing here has a p
    assert not set(na.NORM_METRICS) & (set(environments.MAIN_METRICS) | set(environments.SELECTION_METRICS))
    tables = [name for name in os.listdir(output(root, "")) if name.endswith(".csv")]
    assert len(tables) == 15 and not any({"p", "p_holm"} & set(pd.read_csv(output(root, name), nrows=1).columns) for name in tables)
    with open(output(root, "summary.md")) as file:
        text = file.read()
    section = text[text.index("## Norms (described, not tested)"):]
    assert "significan" not in section.lower()
    #differences are described with consistency counts
    assert "its run mean was higher than: " in section
    assert "need-based" in section and "Emergence" in section


def test_a_fruit_market_experiment_has_its_norms_described_and_nothing_tested(tmp_path):
    """Fruit Market's runs have no agent-report metrics and no main metric: before, its norm metrics crashed the analysis"""
    root = tmp_path / "exp"
    for society, extra in SOCIETIES.items():
        for seed in [1, 2, 3]:
            folder = root / "test" / "fruit_market_default" / society / f"train_seed_{seed}"
            write_run(str(folder), "test", society, seed, "fruit_market_default")
            results = folder / "data" / "results" / "current_run"
            pd.DataFrame({"episode": [1, 2], "end_step": [100, 50], "num_emerged_norms": [1, 0], "gini_well_being": [0.1 + seed / 10, 0.3],
                          "min_well_being": [0.5 - extra / 10, 0.2], "mean_well_being": [0.6, 0.4]}).to_csv(
                results / f"fm_model_episode_reports_{society}.csv", index=False)
            write_norms(str(results), f"fm_{society}", {"1": [norm("IF,a,THEN,offer generous")], "2": []},
                        {1: (seed * 10, seed * 10, 100), 2: (None, None, 50)})
    assert environments.norm_environment(str(results)) is fruit_market
    out = norm_analysis.analyse(str(root), bootstrap_reps=200, plots=False, log=lambda message: None)
    episodes = pd.read_csv(output(root, "episodes.csv"))
    assert list(episodes.loc[episodes["episode"] == 1, "norms_per_100_steps"].unique()) == [1.0]
    assert list(episodes["cooperative_norms"][:2]) == [1, 0]
    correlations = out["correlations"]
    assert set(correlations["outcome"]) <= set(fruit_market.NORM_OUTCOMES.values()) and len(correlations)
    with open(output(root, "summary.md")) as file:
        text = file.read()
    assert "## Norms (described, not tested)" in text and "significan" not in text.lower()


def test_a_folder_is_known_by_its_test_episode_reports(tmp_path):
    (tmp_path / "model_episode_reports_train_basic_x.csv").write_text("episode\n1\n")
    assert environments.norm_environment(str(tmp_path)) is None
    (tmp_path / "model_episode_reports_x.csv").write_text("episode\n1\n")
    assert environments.norm_environment(str(tmp_path)) is harvest
    assert environments.by_name("fruit_market") is fruit_market and environments.by_name("other") is None
