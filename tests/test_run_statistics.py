"""Run means, intervals and tests (src/data_analysis/shared/statistics.py), on tables with known answers"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data_analysis.shared import statistics as st
from src.data_analysis.shared.societies import SOCIETY_ORDER, ordered_societies

METRIC = "M4_total_berries"
NOISE = [0.1, -0.1, 0.05, -0.05, 0.0]


def seed_means_of(values, metric=METRIC, condition="c"):
    """Run means for one condition and metric: values maps each society to its run means, one per seed"""
    return pd.DataFrame([{"test_condition": condition, "metric": metric, "society": society, "training_seed": seed, "mean": float(mean),
                          "median": float(mean), "sd": 1.0, "episodes": 10}
                         for society, means in values.items() for seed, mean in enumerate(means, start=1)])


def test_a_runs_value_is_the_mean_of_its_episodes():
    table = pd.DataFrame({"society": "a", "training_seed": [1, 1, 1, 2], "test_condition": "c", "episode": [1, 2, 3, 1], METRIC: [1, 2, 6, 4]})
    means = st.per_seed(st.long_table(table, [METRIC, "not there"])).set_index("training_seed")
    assert means.loc[1, ["mean", "median", "episodes"]].tolist() == [3, 2, 3] and means.loc[1, "sd"] == pytest.approx(np.sqrt(7))
    assert means.loc[2, "mean"] == 4 and np.isnan(means.loc[2, "sd"])


def test_a_societys_interval_is_over_its_runs():
    row = st.across_seeds(seed_means_of({"a": [1, 2, 3, 4, 5]}), reps=500).iloc[0]
    half = stats.t.ppf(0.975, 4) * np.sqrt(2.5) / np.sqrt(5)
    assert (row["seeds"], row["mean"]) == (5, 3) and (row["t_ci_low"], row["t_ci_high"]) == pytest.approx((3 - half, 3 + half))
    assert 1 <= row["bootstrap_ci_low"] < 3 < row["bootstrap_ci_high"] <= 5


def test_holm_multiplies_by_the_tests_left_and_never_falls():
    assert st.holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])


def test_with_two_societies_the_main_test_is_the_paired_t_test():
    """The seed is a block: mean ~ society + seed on two societies is the paired t-test of their run means"""
    a, b = [1.0, 2.5, 3.0, 4.2], [0.5, 2.0, 3.1, 3.0]
    row = st.run_level_contrasts(seed_means_of({"a": a, "b": b})).iloc[0]
    expected = stats.ttest_rel(a, b)
    assert (row["t"], row["p"], row["df"]) == pytest.approx((expected.statistic, expected.pvalue, 3))
    assert row["d_episode"] == pytest.approx(np.mean(a) - np.mean(b)) and row["better"] == "a"


def test_a_difference_of_only_floating_point_noise_is_a_tie():
    a = [1.0, 2.5, 3.0, 4.2]
    noise, real = ([x + step for x in a[::-1]] for step in (1e-15, 1e-6))
    assert st.run_level_contrasts(seed_means_of({"a": a, "b": noise})).iloc[0]["better"] == "tie"
    assert st.run_level_contrasts(seed_means_of({"a": a, "b": real})).iloc[0]["better"] == "b"


def test_the_aggregations_are_tested_against_the_others_and_against_each_other_in_families_of_their_own():
    values = {"baseline": NOISE, "maximin": [n + 1 for n in NOISE[::-1]], "average": [n + 2 for n in NOISE], "veto": [5, 5.1, 5.2, 5.1, 5]}
    means = pd.concat([seed_means_of(values, condition=c) for c in ("c", "d")], ignore_index=True)
    tests = st.society_tests(means, ["average", "veto"])
    contrasts = tests["contrasts"]
    assert set(contrasts["test_condition"]) == {"c", "d", st.ALL_CONDITIONS}
    family = contrasts[contrasts["test_condition"] == "c"]
    assert set(zip(family["society_a"], family["society_b"])) == {(a, b) for a in ("average", "veto") for b in ("baseline", "maximin")}
    assert family["p_holm"].tolist() == pytest.approx(st.holm(family["p"]))
    among = tests["aggregation_contrasts"]
    assert len(among) == 3 and (among["p_holm"] == among["p"]).all()
    assert set(tests["across_conditions"]["effect"]) == {"society", "condition", "society:condition", "aggregation:condition"}


def test_a_missing_run_is_not_tested_across_the_conditions_and_said_so():
    means = pd.concat([seed_means_of({"a": [1, 2, 3], "b": [2, 3, 5]}, condition=c) for c in ("c", "d")], ignore_index=True)
    table = st.across_conditions(means.iloc[:-1])
    assert table["effect"].tolist() == ["not tested"] and "1 run means missing" in table["note"].iloc[0]


def test_the_best_society_and_those_not_significantly_different_from_it():
    values = {"a": [10 + n for n in NOISE], "b": [9.95 - n for n in NOISE], "c": NOISE}
    means, best, ties, worse = st.best_and_ties(seed_means_of(values))[("c", METRIC)]
    assert best == "a" and ties == {"b"} and worse == {"c"} and means["a"] == pytest.approx(10)
    #lower is better for inequality
    _, best, ties, worse = st.best_and_ties(seed_means_of(values, "M1_inequality_berries"))[("c", "M1_inequality_berries")]
    assert best == "c" and ties == set() and worse == {"a", "b"}
    #a society with no test against the best (one seed: no residual df) is neither a tie nor worse
    _, _, ties, worse = st.best_and_ties(seed_means_of({"a": [5.0], "b": [4.0]}))[("c", METRIC)]
    assert ties == set() and worse == set()


def test_the_societies_are_ordered_non_aggregations_first():
    assert ordered_societies(["veto", "average", "kind", "baseline", "maximin"]) == ["baseline", "maximin", "average", "veto", "kind"]
    assert ordered_societies(SOCIETY_ORDER[::-1]) == SOCIETY_ORDER
