"""
Bugs found by the code review (docs/code_review.md), each shown by a test that fails on today's code. They are marked xfail(strict=True):
a fix makes its test pass, which strict turns into a failure until the marker is removed (and the test moved next to its module's tests).
"""
import os
import types

import numpy as np
import pandas as pd
import pytest

from src.run_record import write_status


def review(finding):
    return pytest.mark.xfail(strict=True, reason=f"code review {finding} (docs/code_review.md)")


# --- analysis (src/data_handling/) ---

# --- experiments (src/experiments.py) ---

# --- the sweep engine (src/sweep/) ---

@review("B6")
def test_a_validation_already_running_isnt_launched_again(tmp_path):
    from src.sweep.engine import runs

    def popen(*args, **kwargs):
        raise AssertionError("launched a validation that is running")
    environment = types.SimpleNamespace(name="harvest", validation_episodes=10, validate_flags=lambda: [], report_prefix="")
    spec = {"folder": str(tmp_path), "environment": environment, "name": "x", "validation_base_seed": 3000}
    run = runs.Run(spec, "A1", "c00", {}, 201)
    os.makedirs(run.validate_folder)
    write_status(run.validate_folder, "running")
    runs.validate(run, log=lambda message: None, popen=popen)


# --- the run interface (src/run_interface/) ---

# --- agents and the harvest model ---

@review("B9")
def test_a_mean_loss_of_one_loss_is_that_loss():
    from src.agent.modules.dqn_decision_module import DQNDecisionModule
    module = object.__new__(DQNDecisionModule)
    module.losses = [0.5]
    assert module.get_mean_loss() == 0.5

