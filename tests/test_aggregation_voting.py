"""
Choosing among the aggregations by voting (src/data_analysis/aggregation_voting.py): the ballots (direction, ties, missing values), the
Borda count, and Condorcet with Schulze's ranking and the Copeland score, on examples checked by hand; and the whole analysis on a small
experiment's results, next to the current rule.
"""
import logging
import os

import numpy as np
import pandas as pd
import pytest

from src.data_analysis import aggregation_voting as av
from src.data_analysis import multiseed_analysis as msa

HIGHER, LOWER = "M4_total_berries", "M1_inequality_berries"


def ballots(*orders):
    """Ballots from (count, "best > ... > worst") pairs"""
    rows = [{name: float(i) for i, name in enumerate(order.split(" > "), start=1)} for count, order in orders for _ in range(count)]
    return pd.DataFrame(rows)


def run_means(values, condition="basic_noseasons"):
    """per_seed.csv's rows from {metric: {candidate: [its value at seed 1, 2, ...]}}"""
    return pd.DataFrame([{"test_condition": condition, "metric": metric, "society": name, "training_seed": seed, "mean": value,
                          "median": value, "sd": 1.0, "episodes": 10}
                         for metric, by_name in values.items() for name, by_seed in by_name.items()
                         for seed, value in enumerate(by_seed, start=1)])


# --- Wikipedia's example: Tennessee's capital ---

TENNESSEE = ballots((42, "Memphis > Nashville > Chattanooga > Knoxville"), (26, "Nashville > Chattanooga > Knoxville > Memphis"),
                    (15, "Chattanooga > Knoxville > Nashville > Memphis"), (17, "Knoxville > Chattanooga > Nashville > Memphis"))


def test_nashville_wins_tennessee_under_borda():
    table = av.borda(TENNESSEE)
    assert table["borda_total"].to_dict() == {"Memphis": 126, "Nashville": 194, "Chattanooga": 173, "Knoxville": 107}
    assert table["borda_rank"].to_dict() == {"Nashville": 1, "Chattanooga": 2, "Memphis": 3, "Knoxville": 4}
    assert table.at["Nashville", "borda_mean"] == pytest.approx(1.94)


def test_nashville_wins_tennessee_under_condorcet():
    result = av.vote(TENNESSEE)
    d = result["pairwise"]
    assert d.at["Nashville", "Memphis"] == 58 and d.at["Memphis", "Nashville"] == 42
    assert d.at["Nashville", "Chattanooga"] == 68 and d.at["Nashville", "Knoxville"] == 68 and d.at["Chattanooga", "Knoxville"] == 83
    assert result["condorcet_winner"] == "Nashville" and result["cycles"] == []
    assert result["ranking"]["schulze_rank"].to_dict() == {"Nashville": 1, "Chattanooga": 2, "Knoxville": 3, "Memphis": 4}
    assert result["ranking"]["copeland_score"].to_dict() == {"Nashville": 3, "Chattanooga": 1, "Knoxville": -1, "Memphis": -3}


# --- cycles ---

def test_an_even_cycle_has_no_condorcet_winner_and_schulze_ties_everyone():
    result = av.vote(ballots((1, "rock > scissors > paper"), (1, "scissors > paper > rock"), (1, "paper > rock > scissors")))
    assert result["condorcet_winner"] is None
    assert result["cycles"] == [["rock", "scissors", "paper"]]
    assert set(result["ranking"]["schulze_rank"]) == {1} and set(result["ranking"]["copeland_score"]) == {0}


def test_schulze_ranks_an_uneven_cycle_by_its_strongest_paths():
    #rock beats scissors 7-2, scissors beats paper 6-3, paper beats rock 5-4: the weakest win (paper over rock) gives way
    result = av.vote(ballots((4, "rock > scissors > paper"), (2, "scissors > paper > rock"), (3, "paper > rock > scissors")))
    d = result["pairwise"]
    assert (d.at["rock", "scissors"], d.at["scissors", "paper"], d.at["paper", "rock"]) == (7, 6, 5)
    assert result["condorcet_winner"] is None and len(result["cycles"]) == 1
    paths = av.strongest_paths(d)
    assert paths.at["rock", "paper"] == 6 and paths.at["paper", "rock"] == 5 and paths.at["scissors", "rock"] == 5
    assert result["ranking"]["schulze_rank"].to_dict() == {"rock": 1, "scissors": 2, "paper": 3}


def test_schulze_gives_wikipedias_ranking_of_five_candidates():
    #https://en.wikipedia.org/wiki/Schulze_method: 45 voters, E > A > C > B > D, with no Condorcet winner
    orders = [(5, "ACBED"), (5, "ADECB"), (8, "BEDAC"), (3, "CABED"), (7, "CAEBD"), (2, "CBADE"), (7, "DCEBA"), (8, "EBADC")]
    result = av.vote(ballots(*[(count, " > ".join(order)) for count, order in orders])[list("ABCDE")])
    assert result["condorcet_winner"] is None and result["cycles"]
    assert result["ranking"]["schulze_rank"].to_dict() == {"E": 1, "A": 2, "C": 3, "B": 4, "D": 5}


# --- ballots from run means ---

def test_ties_share_points_and_count_for_neither_side():
    table, dropped = av.build_ballots(run_means({HIGHER: {"a": [9], "b": [9], "c": [5], "d": [1]}}), list("abcd"), [HIGHER], set())
    assert table.iloc[0].to_dict() == {"a": 1.5, "b": 1.5, "c": 3, "d": 4} and dropped == []
    #the two first share 3 and 2 points
    assert av.borda(table)["borda_total"].to_dict() == {"a": 2.5, "b": 2.5, "c": 1, "d": 0}
    assert av.borda(table)["borda_rank"].to_dict() == {"a": 1, "b": 1, "c": 3, "d": 4}
    result = av.vote(table)
    assert result["pairwise"].at["a", "b"] == result["pairwise"].at["b", "a"] == 0
    assert result["condorcet_winner"] is None and result["cycles"] == []
    assert result["ranking"]["schulze_rank"].to_dict() == {"a": 1, "b": 1, "c": 3, "d": 4}


def test_the_tolerance_decides_what_is_tied():
    values = pd.Series({"a": 100.0, "b": 99.95, "c": 99.0})
    assert av.rank_values(values).to_dict() == {"a": 1, "b": 2, "c": 3}
    assert av.rank_values(values, atol=0.1).to_dict() == {"a": 1.5, "b": 1.5, "c": 3}
    assert av.rank_values(values, rtol=0.001).to_dict() == {"a": 1.5, "b": 1.5, "c": 3}
    #ties chain: a-b and b-c are within 1, so all three are tied though a-c isn't
    assert av.rank_values(pd.Series({"a": 3.0, "b": 2.2, "c": 1.4}), atol=1).to_dict() == {"a": 2, "b": 2, "c": 2}


def test_a_lower_is_better_metric_is_ranked_the_other_way():
    values = {name: {"a": [0.1], "b": [0.5], "c": [0.9]} for name in [HIGHER, LOWER]}
    table, _ = av.build_ballots(run_means(values), list("abc"), [HIGHER, LOWER], {LOWER})
    assert table.loc[(LOWER, 1)].to_dict() == {"a": 1, "b": 2, "c": 3}
    assert table.loc[(HIGHER, 1)].to_dict() == {"a": 3, "b": 2, "c": 1}


def test_each_metric_and_seed_is_one_ballot():
    values = {HIGHER: {"a": [3, 1], "b": [2, 2]}, LOWER: {"a": [0.3, 0.1], "b": [0.2, 0.2]}}
    table, _ = av.build_ballots(run_means(values), ["a", "b"], [HIGHER, LOWER], {LOWER})
    assert list(table.index) == [(HIGHER, 1), (HIGHER, 2), (LOWER, 1), (LOWER, 2)]
    assert list(table["a"]) == [1, 2, 2, 1]


def test_a_missing_value_drops_its_ballot_with_a_warning_unless_asked_otherwise(caplog):
    means = run_means({HIGHER: {"a": [3, 3], "b": [2, np.nan], "c": [1, 4]}})
    with caplog.at_level(logging.WARNING):
        table, dropped = av.build_ballots(means, list("abc"), [HIGHER], set())
    assert dropped == [(HIGHER, 2)] and list(table.index) == [(HIGHER, 1)]
    assert "seed 2: no value for b; dropped" in caplog.text
    #an absent row is missing just as a NaN is
    assert av.build_ballots(means.dropna(), list("abc"), [HIGHER], set())[1] == [(HIGHER, 2)]
    worst, dropped = av.build_ballots(means, list("abc"), [HIGHER], set(), missing="worst")
    assert dropped == [] and worst.loc[(HIGHER, 2)].to_dict() == {"c": 1, "a": 2, "b": 3}
    with pytest.raises(ValueError, match="no value for b"):
        av.build_ballots(means, list("abc"), [HIGHER], set(), missing="error")


def test_two_missing_values_share_the_last_positions():
    table, _ = av.build_ballots(run_means({HIGHER: {"a": [np.nan, 1], "b": [np.nan, 2], "c": [4, 3]}}), list("abc"), [HIGHER], set(),
                                missing="worst")
    assert table.loc[(HIGHER, 1)].to_dict() == {"c": 1, "a": 2.5, "b": 2.5}


def test_data_that_does_not_fit_is_refused():
    means = run_means({HIGHER: {"a": [3], "b": [2]}})
    with pytest.raises(ValueError, match="candidates with no results"):
        av.build_ballots(means, ["a", "b", "c"], [HIGHER], set())
    with pytest.raises(ValueError, match="metrics with no results"):
        av.build_ballots(means, ["a", "b"], [HIGHER, LOWER], set())
    with pytest.raises(ValueError, match="repeated"):
        av.build_ballots(pd.concat([means, means]), ["a", "b"], [HIGHER], set())


# --- next to the current rule ---

def test_the_current_rules_rank_puts_its_choice_first_after_a_tie_break():
    chosen = pd.DataFrame({"aggregation": list("abc"), "selected": [False, True, False], "mean_rank": [1.5, 1.5, 3.0]})
    assert av.current_ranks(chosen).to_dict() == {"b": 1, "a": 2, "c": 3}


@pytest.fixture
def analysis(tmp_path):
    """An experiment's analysis folder in which a is slightly ahead in two seeds of three and far behind in the third"""
    everything = pd.concat([run_means({HIGHER: {"a": [11, 11, 1], "b": [10, 10, 10]}, LOWER: {"a": [0.1, 0.1, 0.9], "b": [0.2, 0.2, 0.2]}}, c)
                            for c in ["basic_noseasons", "colours_noseasons"]])
    original = msa.environments.ORIGINAL_CALCULATION
    #the metrics split over the two folders, as the real ones are
    for location, metric in [(msa.SHARED, HIGHER), (original, LOWER)]:
        os.makedirs(msa.location_folder(str(tmp_path / "analysis"), location))
        everything[everything["metric"] == metric].to_csv(os.path.join(msa.location_folder(str(tmp_path / "analysis"), location), "per_seed.csv"), index=False)
    metrics = [HIGHER, LOWER]
    pd.concat([msa.selection(everything, ["a", "b"], metrics), msa.selection(msa.averaged_over_conditions(everything), ["a", "b"], metrics)]
              ).to_csv(os.path.join(msa.location_folder(str(tmp_path / "analysis"), original), "selection.csv"), index=False)
    return tmp_path


def test_the_whole_vote_next_to_the_current_rule(analysis):
    result = av.analyse(str(analysis), log=lambda message: None, seeds=av.SEPARATE, metrics=[HIGHER, LOWER])
    assert set(result["condorcet"]["test_condition"]) == {"basic_noseasons", "colours_noseasons", msa.ALL_CONDITIONS}
    #the seeds' means favour b, the ballots a (4 of 6)
    assert set(result["condorcet"]["current_winner"]) == {"b"}
    assert set(result["condorcet"]["borda_winner"]) == set(result["condorcet"]["schulze_winner"]) == {"a"}
    assert set(result["condorcet"]["ballots"]) == {6} and not result["condorcet"]["all_agree"].any()
    for name in ["ranking.csv", "condorcet.csv", "ballots.csv", "pairwise.png", "summary.md", "provenance.json", "pairwise/all_conditions.csv"]:
        assert os.path.getsize(os.path.join(result["out"], name)) > 0
    with open(os.path.join(result["out"], "summary.md")) as file:
        assert "a against b: 4–2 on ballots (seed 1 2–0, seed 2 2–0, seed 3 0–2); on the metrics' means over the seeds, 0–2" in file.read()


def test_the_vote_is_never_written_into_the_results_it_reads(analysis):
    own = msa.location_folder(str(analysis / "analysis"), msa.environments.ORIGINAL_CALCULATION)
    with pytest.raises(ValueError, match="never into them"):
        av.analyse(str(analysis), out=own, metrics=[HIGHER, LOWER])


# --- one ballot per metric, from the means over seeds ---

def test_m6_votes_and_m5_does_not():
    assert "M6_all_survive" in av.VOTING_METRICS and "M6_all_survive" not in msa.LOWER_IS_BETTER
    assert set(msa.SELECTION_METRICS) - set(av.VOTING_METRICS) == {"M5_robustness"}


def test_averaging_the_seeds_gives_one_ballot_per_metric():
    #a is ahead in two seeds of three, but its mean (7) is below b's (8)
    table, _ = av.build_ballots(av.averaged_over_seeds(run_means({HIGHER: {"a": [10, 10, 1], "b": [8, 8, 8]}})), ["a", "b"], [HIGHER], set())
    assert list(table.index) == [(HIGHER, av.SEEDS_MEAN)] and table.iloc[0].to_dict() == {"a": 2, "b": 1}


def test_a_society_without_every_seed_has_no_mean():
    means = run_means({HIGHER: {"a": [3, 3], "b": [2, np.nan]}})
    for rows in [means, means.dropna()]:
        averaged = av.averaged_over_seeds(rows).set_index("society")["mean"]
        assert averaged["a"] == 3 and np.isnan(averaged["b"])
    with pytest.raises(ValueError, match="repeated"):
        av.averaged_over_seeds(pd.concat([means, means]))


def test_the_averaged_vote_reads_m6_from_the_second_analysis(analysis):
    with pytest.raises(FileNotFoundError, match="m6_per_seed.csv"):
        av.analyse(str(analysis), metrics=[HIGHER, LOWER, av.second.M6])
    folder = analysis / "analysis" / av.second.FOLDER / av.second.EPISODE_FOLDER
    os.makedirs(folder)
    pd.concat([run_means({av.second.M6: {"a": [1, 1, 0.8], "b": [0.5, 0.5, 0.5]}}, c) for c in ["basic_noseasons", "colours_noseasons"]]
              ).to_csv(folder / "m6_per_seed.csv", index=False)
    result = av.analyse(str(analysis), log=lambda message: None, plots=False, metrics=[HIGHER, LOWER, av.second.M6])
    assert result["out"] == str(analysis / "analysis" / av.second.FOLDER / av.FOLDER)
    assert set(result["condorcet"]["ballots"]) == {3}
    #the means favour b on the two metrics and a on M6
    assert set(result["condorcet"]["borda_winner"]) == set(result["condorcet"]["schulze_winner"]) == {"b"}
    with open(os.path.join(result["out"], "summary.md")) as file:
        text = file.read()
    assert "over the 3 training seeds: 3 ballots per condition" in text and "added M6_all_survive" in text
