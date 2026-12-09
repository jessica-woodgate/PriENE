"""
The earlier paper's procedure, run for comparison (src/data_analysis/legacy_analysis.py): its ANOVA, Tukey's HSD and Cohen's d (the
paper's own code, SocietyAnalysis) on toy data with known answers, its verdicts and best-society groups, and all_conditions at episode level.
"""
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data_analysis import legacy_analysis as legacy

TOY = {"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "c": [7.0, 8.0, 9.0]}


def test_the_anova_has_the_known_answer_and_matches_scipy():
    #group means 2, 5, 8 around 5: between-groups SS 54 on 2 df, within 6 on 6 df, so F = 27
    anova, _ = legacy.anova_tukey(TOY)
    assert anova["F"] == pytest.approx(27.0)
    assert (anova["df_between"], anova["df_within"]) == (2, 6)
    assert anova["p_anova"] == pytest.approx(stats.f.sf(27.0, 2, 6))
    assert anova["p_anova"] == pytest.approx(stats.f_oneway(*TOY.values()).pvalue)


def test_tukey_matches_scipy_and_gives_each_pair_as_a_minus_b():
    _, tukey = legacy.anova_tukey(TOY)
    reference = stats.tukey_hsd(*TOY.values())
    names = list(TOY)
    assert len(tukey) == 3
    for row in tukey.itertuples():
        i, j = names.index(row.society_a), names.index(row.society_b)
        assert row.difference == pytest.approx(np.mean(TOY[row.society_a]) - np.mean(TOY[row.society_b]))
        assert row.p_tukey == pytest.approx(reference.pvalue[i, j], rel=1e-3, abs=1e-4)
        assert row.tukey_ci_low < row.difference < row.tukey_ci_high


def test_cohens_d_and_its_labels():
    #means 2 and 5, each sd 1: d = -3
    assert legacy.cohens_d(TOY["a"], TOY["b"]) == pytest.approx(-3.0)
    assert legacy.cohens_d([1, 2, 3, 4], [1, 2, 3, 4]) == 0.0
    labels = [legacy.effect_label(d) for d in [0.0, 0.19, 0.2, -0.49, 0.5, 0.79, 0.8, -3.0, np.nan]]
    assert labels == ["negligible", "negligible", "small", "small", "medium", "medium", "large", "large", "n/a"]


def test_a_pair_is_significant_only_after_a_significant_anova_and_in_the_metrics_direction():
    assert legacy.verdict(0.01, 0.01, 5.0, 2.0, "M4_total_berries") == legacy.BETTER
    #lower is better on inequality
    assert legacy.verdict(0.01, 0.01, 5.0, 2.0, "M1_inequality_berries") == legacy.WORSE
    assert legacy.verdict(0.2, 0.01, 5.0, 2.0, "M4_total_berries") == legacy.NOT_SIGNIFICANT
    assert legacy.verdict(0.01, 0.3, 5.0, 2.0, "M4_total_berries") == legacy.NOT_SIGNIFICANT
    assert legacy.verdict(np.nan, np.nan, 5.0, 5.0, "M4_total_berries") == legacy.NOT_TESTABLE


def test_the_best_society_and_those_tied_with_it():
    values = {"a": [1.0, 2.0, 3.0], "b": [7.1, 8.1, 9.1], "c": [7.0, 8.0, 9.0]}
    anova, tukey = legacy.anova_tukey(values)
    means = {s: np.mean(v) for s, v in values.items()}
    groups, best = legacy.best_groups(means, tukey, anova["p_anova"], "M4_total_berries")
    assert best == "b" and groups == {"a": legacy.WORSE_THAN_BEST, "b": legacy.BEST, "c": legacy.JOINT_BEST}
    #lower is better: a is best, and the others are worse
    groups, best = legacy.best_groups(means, tukey, anova["p_anova"], "M1_inequality_berries")
    assert best == "a" and groups["b"] == groups["c"] == legacy.WORSE_THAN_BEST
    #no significant ANOVA: every society is joint best
    groups, _ = legacy.best_groups(means, tukey, 0.5, "M4_total_berries")
    assert groups["a"] == legacy.JOINT_BEST


def test_all_conditions_averages_each_run_and_episode_over_the_conditions():
    episodes = pd.DataFrame([{"society": "a", "training_seed": 1, "test_condition": c, "episode": e, "M4_total_berries": v}
                             for c, values in [("x", [1.0, 3.0]), ("y", [3.0, 7.0])] for e, v in enumerate(values, start=1)]
                            #an episode only one condition has isn't averaged
                            + [{"society": "a", "training_seed": 1, "test_condition": "x", "episode": 3, "M4_total_berries": 9.0}])
    data = legacy.episode_data(episodes, metrics=["M4_total_berries"])
    averaged = data[data["test_condition"] == legacy.msa.ALL_CONDITIONS].set_index("episode")["M4_total_berries"]
    assert averaged.to_dict() == {1: 2.0, 2: 5.0}
