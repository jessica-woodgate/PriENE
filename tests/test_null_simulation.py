"""The null simulation (src/data_analysis/analysis_null_simulation.py): with no true difference, the main test holds its 5% level and the
episode-level ANOVA doesn't"""
import numpy as np
from src.data_analysis import analysis_null_simulation as null


def test_the_main_test_holds_its_level_and_the_episode_level_anova_doesnt():
    rates = null.false_positive_rates(reps=300, mixed=False)
    assert 0.02 <= rates["main test (run means, seed as block)"] <= 0.09
    assert 0.02 <= rates["paired t on run means"] <= 0.09
    assert rates["episode-level ANOVA (the original paper's)"] > 0.3


def test_with_more_societies_each_is_compared_with_the_first():
    rates = null.false_positive_rates(reps=100, societies=4, mixed=False)
    assert 0.01 <= rates["main test (run means, seed as block)"] <= 0.1


def test_every_test_gives_a_p_value_for_each_comparison():
    data = null.simulate(np.random.default_rng(0), societies=3, episodes=30)
    p = null.p_values(data, mixed=True)
    assert {"mixed model with a run term, t", "mixed model without a run term, z"} <= set(p)
    assert all(len(values) == 2 and all(0 <= value <= 1 for value in values) for values in p.values())
