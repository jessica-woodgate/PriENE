"""Merging each norm over a run's episodes (src/data_analysis/norm_processing.py)"""
import pytest

from src.data_analysis.norm_processing import merge_episode_norms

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


def test_merged_means_match_a_hand_calculation():
    merged = merge_episode_norms(HAND_MADE)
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


def test_merged_norms_are_sorted_by_episodes_then_reward_per_use():
    #EAT emerged in 2 episodes; MOVE and THROW in 1, MOVE with the higher reward per use (3.0 against 0.5)
    assert list(merge_episode_norms(HAND_MADE)) == [EAT, MOVE, THROW]


def test_merged_order_breaks_ties_by_name_whatever_the_file_order():
    first, second = "IF,a,THEN,move", "IF,b,THEN,move"
    for episode in [[{second: statistics(1, 1, 1, 3)}, {first: statistics(1, 1, 1, 3)}],
                    [{first: statistics(1, 1, 1, 3)}, {second: statistics(1, 1, 1, 3)}]]:
        assert list(merge_episode_norms({"1": episode})) == [first, second]


def test_merged_norms_summarise_days_held_across_episodes():
    merged = merge_episode_norms({"1": [norm_entry(2, first_day_held=10, last_day_held=50, days_held=40)],
                                  "2": [norm_entry(3, first_day_held=20, last_day_held=200, days_held=150)]})[NORM]
    assert merged["episodes_emerged"] == 2
    assert merged["total_days_held"] == 190
    assert merged["mean_days_held"] == 95
    assert merged["mean_first_day_held"] == 15
    assert merged["mean_last_day_held"] == 125
    assert not {"instances_held", "sum_first_day_held", "sum_last_day_held"} & merged.keys()


def test_merged_norms_without_days_held_fields():
    """Emerged norms files from runs before held days were tracked"""
    assert merge_episode_norms({"1": [norm_entry(2)], "2": [norm_entry(3)]})[NORM] == {
        "episodes_emerged": 2, "episodes_emerged_share": 1.0, "mean_reward_per_use": 2 / 5, "mean_adoption": 4.0,
        "mean_fitness_per_holder": 0.25}
