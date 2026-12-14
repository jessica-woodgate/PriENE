"""The shared norm processing (src/data_analysis/norm_processing.py), with harvest's rules for which norms are cooperative and ignored"""
import json
import math

import pandas as pd
import pytest

from src.data_analysis.norm_processing import EPISODE_COLUMNS, MERGED_FIELDS, NormProcessing
from src.data_analysis.environments.harvest import HARVEST_NORMS, DataAnalysis


def harvest_norm_processing():
    return NormProcessing(**HARVEST_NORMS)

NORM = "IF,low health,THEN,eat"
EAT = "IF,low health,THEN,eat"
THROW = "IF,high health,THEN,throw"
MOVE = "IF,medium health,THEN,move"


def norm_entry(numerosity, **held):
    return {NORM: {"reward": 1, "numerosity": numerosity, "fitness": 1, "adoption": 4, **held}}


def statistics(reward, numerosity, fitness, adoption, **held):
    return {"reward": reward, "numerosity": numerosity, "fitness": fitness, "adoption": adoption, **held}


#a hand-made norms file of four episodes, the second with no norm; the expected values below are worked by hand
HAND_MADE = {"1": [{EAT: statistics(6, 4, 3, 3, first_day_held=6, last_day_held=20, days_held=15)},
                   {THROW: statistics(1, 2, 2, 4, first_day_held=10, last_day_held=12, days_held=3)}],
             "2": [],
             "3": [{EAT: statistics(2, 4, 1, 4, first_day_held=8, last_day_held=9, days_held=2)}],
             "4": [{MOVE: statistics(9, 3, 6, 3)}]}


def test_an_episode_with_no_norms_has_no_proportion(tmp_path):
    """Not 0%: an episode in which nothing emerged has no share of cooperative norms (docs/norms_analysis.md, Step 4)"""
    counts = harvest_norm_processing()._count_norms({"1": [], "2": [{THROW: statistics(1, 1, 1, 3)}]}, str(tmp_path / "out"))
    empty = counts.iloc[0]
    assert empty["total_norms"] == 0 and empty["cooperative_norms"] == 0
    assert all(math.isnan(empty[column]) for column in ["cooperative_proportion", "mean_reward_per_use", "mean_adoption",
                                                        "mean_fitness_per_holder"])
    assert counts.iloc[1]["cooperative_proportion"] == 1.0
    written = pd.read_csv(str(tmp_path / "out") + "_emerged_norms_data.csv")
    assert list(written.columns) == EPISODE_COLUMNS
    assert math.isnan(written.loc[0, "cooperative_proportion"])


def test_episode_means_match_a_hand_calculation(tmp_path):
    counts = harvest_norm_processing()._count_norms(HAND_MADE, str(tmp_path / "out")).set_index("episode")
    assert list(counts.index) == ["1", "2", "3", "4"]
    assert list(counts["total_norms"]) == [2, 0, 1, 1]
    assert list(counts["cooperative_norms"]) == [1, 0, 0, 0]
    #a fraction, not a percentage
    assert counts.loc["1", "cooperative_proportion"] == 0.5 and counts.loc["3", "cooperative_proportion"] == 0.0
    #reward per use is a ratio of sums: (6 + 1) / (4 + 2), not the mean of 6/4 and 1/2
    assert counts.loc["1", "mean_reward_per_use"] == pytest.approx(7 / 6)
    assert counts.loc["3", "mean_reward_per_use"] == pytest.approx(0.5)
    assert counts.loc["4", "mean_reward_per_use"] == pytest.approx(3.0)
    assert list(counts["mean_adoption"].fillna(-1)) == [3.5, -1, 4, 3]
    #fitness per holder is each norm's fitness / adoption, averaged over the episode's norms: (3/3 + 2/4) / 2
    assert counts.loc["1", "mean_fitness_per_holder"] == pytest.approx(0.75)
    assert counts.loc["3", "mean_fitness_per_holder"] == pytest.approx(0.25)
    assert counts.loc["4", "mean_fitness_per_holder"] == pytest.approx(2.0)


def test_merged_means_match_a_hand_calculation(tmp_path):
    merged = harvest_norm_processing()._merge_norms(HAND_MADE, str(tmp_path / "out"))
    eat, throw, move = merged[EAT], merged[THROW], merged[MOVE]
    #the share counts every episode of the run, including the one with no norm
    assert (eat["episodes_emerged"], eat["episodes_emerged_share"]) == (2, 0.5)
    assert (throw["episodes_emerged"], throw["episodes_emerged_share"]) == (1, 0.25)
    #(6 + 2) / (4 + 4): each use counts once, whichever episode it was in
    assert eat["mean_reward_per_use"] == pytest.approx(1.0)
    assert eat["mean_adoption"] == pytest.approx(3.5)
    #(3/3 + 1/4) / 2
    assert eat["mean_fitness_per_holder"] == pytest.approx(0.625)
    assert (eat["total_days_held"], eat["mean_days_held"], eat["mean_first_day_held"], eat["mean_last_day_held"]) == (17, 8.5, 7, 14.5)
    assert (throw["mean_reward_per_use"], throw["mean_adoption"], throw["mean_fitness_per_holder"]) == (0.5, 4, 0.5)
    #a norm from a file without held days has none of their fields
    assert move == {"episodes_emerged": 1, "episodes_emerged_share": 0.25, "mean_reward_per_use": 3.0, "mean_adoption": 3.0,
                    "mean_fitness_per_holder": 2.0}
    #no sums are reported
    assert not {"reward", "numerosity", "fitness", "adoption", "num_instances_across_episodes", "instances_held"} & eat.keys()


def test_merged_norms_are_sorted_by_episodes_then_reward_per_use(tmp_path):
    out = str(tmp_path / "out")
    merged = harvest_norm_processing()._merge_norms(HAND_MADE, out)
    #EAT emerged in 2 episodes; MOVE and THROW in 1, MOVE with the higher reward per use (3.0 against 0.5)
    assert list(merged) == [EAT, MOVE, THROW]
    with open(out + "_merged.json") as file:
        assert list(json.load(file)) == [EAT, MOVE, THROW]
    with open(out + "_merged_keys.txt") as file:
        assert file.read().split("\n") == [EAT, MOVE, THROW]
    with open(out + "_merged_cooperative_keys.txt") as file:
        assert file.read() == THROW + "\n"


def test_merged_order_breaks_ties_by_name_whatever_the_file_order(tmp_path):
    first, second = "IF,a,THEN,move", "IF,b,THEN,move"
    for episode in [[{second: statistics(1, 1, 1, 3)}, {first: statistics(1, 1, 1, 3)}],
                    [{first: statistics(1, 1, 1, 3)}, {second: statistics(1, 1, 1, 3)}]]:
        assert list(harvest_norm_processing()._merge_norms({"1": episode}, str(tmp_path / "out"))) == [first, second]


def test_ignored_norms_are_counted_but_not_merged(tmp_path):
    """Harvest leaves out eating or throwing with no berries when merging; the episode counts still include them, as before"""
    ignored = "IF,no berries,THEN,eat"
    data = {"1": [{ignored: statistics(1, 1, 1, 3)}, {MOVE: statistics(1, 1, 1, 3)}], "2": []}
    processing = harvest_norm_processing()
    assert list(processing._merge_norms(data, str(tmp_path / "out"))) == [MOVE]
    assert processing._merge_norms(data, str(tmp_path / "out"))[MOVE]["episodes_emerged_share"] == 0.5
    assert processing._count_norms(data, str(tmp_path / "out"))["total_norms"].tolist() == [2, 0]


def test_cooperative_norms_table(tmp_path):
    processing = harvest_norm_processing()
    cooperative = processing._get_cooperative_norms(processing._merge_norms(HAND_MADE, str(tmp_path / "out")), str(tmp_path / "out"))
    assert list(cooperative.columns) == ["norm"] + MERGED_FIELDS + ["total_days_held", "mean_days_held", "mean_first_day_held",
                                                                     "mean_last_day_held"]
    assert cooperative["norm"].tolist() == [THROW]
    assert cooperative.loc[0, "mean_days_held"] == 3
    none = processing._get_cooperative_norms({}, str(tmp_path / "none"))
    assert list(none.columns) == ["norm"] + MERGED_FIELDS and none.empty


def test_merge_norms_summarises_days_held_across_episodes(tmp_path):
    data = {"1": [norm_entry(2, first_day_held=10, last_day_held=50, days_held=40)],
            "2": [norm_entry(3, first_day_held=20, last_day_held=200, days_held=150)]}
    merged = harvest_norm_processing()._merge_norms(data, str(tmp_path / "out"))[NORM]
    assert merged["episodes_emerged"] == 2
    assert merged["total_days_held"] == 190
    assert merged["mean_days_held"] == 95
    assert merged["mean_first_day_held"] == 15
    assert merged["mean_last_day_held"] == 125
    assert not {"instances_held", "sum_first_day_held", "sum_last_day_held"} & merged.keys()
    cooperative = harvest_norm_processing()._get_cooperative_norms({"IF,high health,THEN,throw": merged}, str(tmp_path / "out"))
    assert cooperative.loc[0, "mean_days_held"] == 95


def test_merge_norms_without_days_held_fields(tmp_path):
    """Emerged norms files from runs before held days were tracked"""
    merged = harvest_norm_processing()._merge_norms({"1": [norm_entry(2)], "2": [norm_entry(3)]}, str(tmp_path / "out"))[NORM]
    assert merged == {"episodes_emerged": 2, "episodes_emerged_share": 1.0, "mean_reward_per_use": 2 / 5, "mean_adoption": 4.0,
                      "mean_fitness_per_holder": 0.25}


def test_merged_norms_stay_one_json_document_when_written_again(tmp_path):
    """Analysing again into the same folder replaces the merged norms (code review B8)"""
    out = str(tmp_path / "out")
    harvest_norm_processing()._merge_norms({"1": [norm_entry(2)]}, out)
    harvest_norm_processing()._merge_norms({"1": [norm_entry(3)], "2": []}, out)
    with open(out + "_merged.json") as file:
        assert json.load(file)[NORM]["episodes_emerged_share"] == 0.5


def test_process_norms_gives_tables_and_no_central_tendencies(tmp_path):
    norms_folder = tmp_path / "norms"
    norms_folder.mkdir()
    for label in ["utilitarian", "maximin"]:
        (norms_folder / f"{label}_emerged_norms.json").write_text(json.dumps(HAND_MADE))
    result = harvest_norm_processing().process_norms(["utilitarian", "maximin"], "colours", str(norms_folder) + "/", str(tmp_path) + "/")
    episode_dfs, cooperative_dfs = result
    assert [len(df) for df in episode_dfs] == [4, 4] and [df["norm"].tolist() for df in cooperative_dfs] == [[THROW], [THROW]]
    assert not hasattr(NormProcessing, "_calculate_norms_central_tendency")


def test_data_analysis_describes_norms_without_testing_them(tmp_path, monkeypatch):
    """run.py graphs: the norms are plotted, but no significance test sees them, and no norms_tendencies.csv is written"""
    labels = ["utilitarian", "maximin", "average"]
    norms_folder = tmp_path / "norms"
    norms_folder.mkdir()
    for label in labels:
        (norms_folder / f"{label}_emerged_norms.json").write_text(json.dumps(HAND_MADE))
    analysis = DataAnalysis(num_agents=4, filepath=str(tmp_path) + "/")
    frame = pd.DataFrame({"episode": [1], "num_norms": [3], "day": [5]})
    monkeypatch.setattr(analysis, "_process_agent_dfs", lambda dfs, df_labels, write: ([frame] * 3, [frame] * 3, "average"))
    monkeypatch.setattr(analysis, "_display_graphs", lambda *args: None)
    tested, plotted = [], []
    monkeypatch.setattr(analysis, "_test_all_variables_significance",
                        lambda dfs, df_labels, df_type, agent_types, exclude_list: tested.append((df_type, exclude_list)))
    monkeypatch.setattr(analysis, "_display_swarmplot", lambda dfs, df_labels, column, filename: plotted.append((column, dfs)))
    monkeypatch.setattr(analysis, "_display_norm_data", lambda dfs, df_labels, filename: plotted.append(("scatter", dfs)))
    analysis.proccess_and_display_data([None] * 3, labels[:2], labels[2:], "colours", str(norms_folder) + "/")
    assert {df_type for df_type, _ in tested} == {"agent_end", "end_episode"}
    assert all("num_norms" in exclude_list for _, exclude_list in tested)
    assert [column for column, _ in plotted] == ["episodes_emerged_share", "mean_adoption", "mean_reward_per_use",
                                                 "mean_fitness_per_holder", "cooperative_proportion", "total_norms",
                                                 "cooperative_norms", "scatter"]
    assert all(column in dfs[0] for column, dfs in plotted if column != "scatter")
    assert not (tmp_path / "norms_tendencies.csv").exists()
    assert (tmp_path / "colours_maximin_norms_emerged_norms_data.csv").exists()
