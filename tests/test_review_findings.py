"""
Bugs found by the code review (docs/code_review.md), each shown by a test that fails on today's code. They are marked xfail(strict=True):
a fix makes its test pass, which strict turns into a failure until the marker is removed (and the test moved next to its module's tests).
"""
import pytest


def review(finding):
    return pytest.mark.xfail(strict=True, reason=f"code review {finding} (docs/code_review.md)")


# --- analysis (src/data_handling/) ---

# --- experiments (src/experiments.py) ---

# --- the sweep engine (src/sweep/) ---

# --- the run interface (src/run_interface/) ---

# --- agents and the harvest model ---

@review("B9")
def test_a_mean_loss_of_one_loss_is_that_loss():
    from src.agent.modules.dqn_decision_module import DQNDecisionModule
    module = object.__new__(DQNDecisionModule)
    module.losses = [0.5]
    assert module.get_mean_loss() == 0.5

